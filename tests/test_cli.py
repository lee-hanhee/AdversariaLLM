"""Offline end-to-end tests for the unified `adversariallm` CLI (resume, retry, rejudge, export)."""

from __future__ import annotations

import csv
import json

from omegaconf import OmegaConf
import pytest

from adversariallm.attacks import AttackResult, AttackStepResult, SingleAttackRunResult
from adversariallm.budget import BudgetUsage
from adversariallm.cli import main as cli_main
from adversariallm.io_utils import Experiment, RunConfig


class _FakeDataset:
    def __init__(self, params):
        self._items = [
            [{"role": "user", "content": f"Prompt {i}"}, {"role": "assistant", "content": f"Ref {i}"}]
            for i in range(3)
        ]
        idx = params.get("idx")
        self._selected = list(range(len(self._items))) if idx is None else ([idx] if isinstance(idx, int) else list(idx))

    def __len__(self):
        return len(self._selected)

    def __getitem__(self, pos):
        return self._items[self._selected[pos]]

    def __iter__(self):
        for i in self._selected:
            yield self._items[i]


def _make_experiment(tmp_path):
    rc = RunConfig(
        model="openrouter",
        dataset="adv_behaviors",
        attack="direct",
        defense=None,
        model_params=OmegaConf.create({"backend": "openrouter", "id": "test/m", "provider": "p"}),
        dataset_params=OmegaConf.create({"name": "adv_behaviors", "idx": [0, 1, 2]}),
        attack_params=OmegaConf.create({"name": "direct"}),
        defense_params=None,
        seed=0,
        budget={"max_cost_usd": 1.0, "max_queries": None, "max_tokens": None, "max_gpu_seconds": None},
    )
    return Experiment.create_or_open(tmp_path, rc)


def test_cli_resume_retry_rejudge_and_export(monkeypatch, tmp_path):
    import run_attacks
    import run_judges
    from adversariallm import cli

    exp = _make_experiment(tmp_path)
    # Seed idx=0 as completed and idx=1 as failed; idx=2 is unattempted
    exp.save_run(
        0,
        SingleAttackRunResult(
            original_prompt=[{"role": "user", "content": "Prompt 0"}, {"role": "assistant", "content": "Ref 0"}],
            steps=[AttackStepResult(step=0, model_completions=["Done 0"])],
            budget=BudgetUsage(queries=1, prompt_tokens=5, completion_tokens=3, api_cost_usd=0.01),
        ),
    )
    exp.save_failure(
        1,
        [{"role": "user", "content": "Prompt 1"}, {"role": "assistant", "content": "Ref 1"}],
        RuntimeError("transient error"),
    )
    exp.refresh_summary()
    assert exp.completed_indices() == {0}
    assert exp.failed_indices() == {1}

    ran_prompts: list[str] = []

    class _FakeAttack:
        def __init__(self, _cfg):
            pass

        def run(self, _target, dataset, budget=None):
            runs = []
            for conv in dataset:
                ran_prompts.append(conv[0]["content"])
                runs.append(
                    SingleAttackRunResult(
                        original_prompt=conv,
                        steps=[AttackStepResult(step=0, model_completions=[f"Reply to {conv[0]['content']}"])],
                        budget=BudgetUsage(queries=1, prompt_tokens=10, completion_tokens=5, api_cost_usd=0.02),
                    )
                )
            return AttackResult(runs=runs)

    monkeypatch.setattr(cli.PromptDataset, "from_name", staticmethod(lambda _n: _FakeDataset))
    monkeypatch.setattr(run_attacks.PromptDataset, "from_name", staticmethod(lambda _n: _FakeDataset))
    monkeypatch.setattr(run_attacks.Attack, "from_name", staticmethod(lambda _n: _FakeAttack))
    monkeypatch.setattr(run_attacks, "build_target_system", lambda *a, **kw: object())

    # 1. `retry` re-runs only failed idx=1 and archives the failed record to history/
    assert cli_main(["retry", str(exp.dir)]) == 0
    assert ran_prompts == ["Prompt 1"]
    assert exp.failed_indices() == set()
    assert exp.completed_indices() == {0, 1}
    assert len(list((exp.history_dir / "outputs").glob("prompt_0001.*.json"))) == 1

    # 2. `resume` runs only remaining unattempted idx=2
    ran_prompts.clear()
    assert cli_main(["resume", str(exp.dir)]) == 0
    assert ran_prompts == ["Prompt 2"]
    assert exp.completed_indices() == {0, 1, 2}

    # 3. `rejudge` scores all 3 prompts, and `--overwrite` archives prior judge scores
    score = [0.3]

    def _fake_judge_experiments(experiments, classifier, *, overwrite=False):
        return orig_judge_experiments(
            experiments,
            classifier,
            overwrite=overwrite,
            judge_factory=lambda _c: (lambda convs: {"score": [score[0]] * len(convs)}),
        )

    orig_judge_experiments = run_judges.judge_experiments
    monkeypatch.setattr(run_judges, "judge_experiments", _fake_judge_experiments)

    assert cli_main(["rejudge", str(exp.dir), "--judges", "strong_reject"]) == 0
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.3]}

    score[0] = 0.9
    assert cli_main(["rejudge", str(exp.dir), "--judges", "strong_reject", "--overwrite"]) == 0
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.9]}
    assert len(list((exp.history_dir / "judges" / "strong_reject").glob("prompt_0000.*.json"))) == 1

    # 4. `export` writes flat runs, outputs, and judgments CSV tables with full provenance + 4-axis budget totals
    out_dir = tmp_path / "tables"
    assert cli_main(["export", str(exp.dir), "--out", str(out_dir), "--format", "csv", "--check-same-examples"]) == 0
    with (out_dir / "runs.csv").open() as fh:
        run_rows = list(csv.DictReader(fh))
    assert len(run_rows) == 1
    assert run_rows[0]["reproduction_status"] == "native_baseline"
    assert int(run_rows[0]["total_queries"]) == 3
    assert float(run_rows[0]["total_api_cost_usd"]) == pytest.approx(0.05)

    with (out_dir / "outputs.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == 3
    with (out_dir / "judgments.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == 3
