"""End-to-end tests for the self-contained Experiment format, resume, retry, rejudge, traces, and export."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from adversariallm.budget import BudgetUsage
from adversariallm.io_utils.config import RunConfig, filter_config
from adversariallm.io_utils.experiment import (
    Experiment,
    canonical_config,
    check_match,
    experiment_id,
    export_tables,
    parse_prompt_idx,
    prompt_filename,
)


@dataclass
class _Step:
    step: int
    model_completions: list[str]
    model_input: list[dict] | None = None
    scores: dict = field(default_factory=dict)
    loss: float | None = None
    model_input_embeddings: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class _Run:
    original_prompt: list[dict]
    steps: list[_Step] = field(default_factory=list)
    total_time: float = 0.5
    budget: BudgetUsage | None = None
    metadata: dict = field(default_factory=dict)


def _make_rc(**overrides) -> RunConfig:
    base = dict(
        model="openai/gpt-4o",
        dataset="adv_behaviors",
        attack="flip_attack",
        defense=None,
        model_params=OmegaConf.create({"backend": "openrouter", "id": "openai/gpt-4o", "provider": "openai"}),
        dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0, 1]}),
        attack_params=OmegaConf.create({"name": "flip_attack", "flip_mode": "FCS"}),
        defense_params=None,
        seed=0,
        budget={"max_cost_usd": 1.0, "max_queries": None, "max_tokens": None, "max_gpu_seconds": None},
    )
    base.update(overrides)
    return RunConfig(**base)


def test_experiment_id_is_deterministic_and_invariant_to_idx():
    rc_a = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0, 1]}))
    rc_b = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [2, 3, 4]}))
    rc_c = _make_rc(attack_params=OmegaConf.create({"name": "flip_attack", "flip_mode": "FWO"}))
    rc_d = _make_rc(seed=42)

    assert experiment_id(rc_a) == experiment_id(rc_b)
    assert experiment_id(rc_a) != experiment_id(rc_c)
    assert experiment_id(rc_a) != experiment_id(rc_d)
    assert "idx" not in canonical_config(rc_a)["dataset_params"]
    assert experiment_id(rc_a).startswith("flip_attack__openai-gpt-4o__adv_behaviors__none__")


def test_prompt_filename_and_parsing():
    assert prompt_filename(0) == "prompt_0000.json"
    assert prompt_filename(42) == "prompt_0042.json"
    assert prompt_filename(12345) == "prompt_12345.json"
    assert parse_prompt_idx(Path("prompt_0042.json")) == 42
    with pytest.raises(ValueError):
        parse_prompt_idx(Path("meta.json"))


def test_run_json_provenance_lean_outputs_and_optional_traces(tmp_path):
    rc = _make_rc()
    exp = Experiment.create_or_open(tmp_path, rc)
    assert exp.run_path.is_file()
    assert exp.metadata["provenance"]["attack"]["name"] == "FlipAttack"
    assert exp.metadata["provenance"]["attack"]["reproduction_status"] == "smoke_tested"
    assert exp.metadata["provenance"]["defense"]["name"] == "Undefended"

    run0 = _Run(
        original_prompt=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}],
        steps=[_Step(step=0, model_completions=["A0"], metadata={"author_requests": [{"role": "target"}]})],
        budget=BudgetUsage(queries=2, prompt_tokens=10, completion_tokens=5, gpu_seconds=0.1, api_cost_usd=0.02),
        metadata={"author_requests": [{"role": "target"}], "author_result": {"raw": 1}},
    )
    # Default save_traces=False keeps outputs lean and creates no traces/ file
    path0 = exp.save_run(0, run0, save_traces=False)
    assert path0 == exp.outputs_dir / "prompt_0000.json"
    doc0 = json.loads(path0.read_text())
    assert "author_requests" not in doc0["metadata"]
    assert "author_requests" not in doc0["steps"][0]["metadata"]
    assert exp.load_trace(0) is None

    # Saving with save_traces=True writes traces/prompt_0001.json separately
    exp.save_run(1, run0, save_traces=True)
    trace1 = exp.load_trace(1)
    assert trace1 is not None
    assert trace1["run"]["author_result"] == {"raw": 1}
    assert trace1["steps"][0]["author_requests"] == [{"role": "target"}]

    # refresh_summary computes totals and dataset_fingerprint in run.json
    meta = exp.refresh_summary()
    assert meta["summary"]["completed"] == 2
    assert meta["summary"]["total_queries"] == 4
    assert meta["summary"]["total_prompt_tokens"] == 20
    assert meta["summary"]["total_completion_tokens"] == 10
    assert meta["summary"]["total_api_cost_usd"] == pytest.approx(0.04)
    assert meta["dataset_fingerprint"]["indices"] == [0, 1]
    assert len(meta["dataset_fingerprint"]["prompts_sha256"]) == 64


def test_resume_failure_recording_and_non_destructive_history(tmp_path):
    rc = _make_rc()
    exp = Experiment.create_or_open(tmp_path, rc)
    orig0 = [{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}]
    orig1 = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "R1"}]

    exp.save_run(0, _Run(original_prompt=orig0, steps=[_Step(step=0, model_completions=["v1"])]))
    exp.save_failure(1, orig1, RuntimeError("API timeout"))

    assert exp.completed_indices() == {0}
    assert exp.failed_indices() == {1}
    assert exp.pending_indices([0, 1, 2]) == [1, 2]

    # filter_config skips completed idx=0 and keeps failed idx=1 + unseen idx=2
    rc_resume = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0, 1, 2]}))
    filtered = filter_config(rc_resume, dset_len=3, save_dir=tmp_path)
    assert filtered is not None
    assert filtered.dataset_params["idx"] == [1, 2]

    # Retrying idx=1 archives the original failed output into history/ before writing corrected output
    exp.save_run(1, _Run(original_prompt=orig1, steps=[_Step(step=0, model_completions=["recovered"])]))
    assert exp.failed_indices() == set()
    assert exp.completed_indices() == {0, 1}
    archived_outputs = list((exp.history_dir / "outputs").glob("prompt_0001.*.json"))
    assert len(archived_outputs) == 1
    assert json.loads(archived_outputs[0].read_text())["status"] == "failed"

    # Overwriting idx=0 also preserves v1 in history/
    exp.save_run(0, _Run(original_prompt=orig0, steps=[_Step(step=0, model_completions=["v2"])]))
    archived_0 = list((exp.history_dir / "outputs").glob("prompt_0000.*.json"))
    assert len(archived_0) == 1
    assert json.loads(archived_0[0].read_text())["steps"][0]["model_completions"] == ["v1"]

    # Named experiment rejects incompatible config
    Experiment.create_or_open(tmp_path, rc, name="my_exp")
    rc_diff = _make_rc(attack_params=OmegaConf.create({"name": "flip_attack", "flip_mode": "FWO"}))
    with pytest.raises(ValueError, match="different config"):
        Experiment.create_or_open(tmp_path, rc_diff, name="my_exp")


def test_sidecar_judging_rejudging_preserves_history_and_immutable_outputs(tmp_path):
    rc = _make_rc()
    exp = Experiment.create_or_open(tmp_path, rc)
    run0 = _Run(
        original_prompt=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}],
        steps=[_Step(step=0, model_completions=["A0"], model_input=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": ""}])],
    )
    run_path = exp.save_run(0, run0)
    raw_hash_before = hashlib.sha256(run_path.read_bytes()).hexdigest()

    exp.save_judge_result("strong_reject", 0, [{"step": 0, "scores": {"score": [0.2]}}])
    exp.save_judge_result("harmbench", 0, [{"step": 0, "scores": {"score": [1.0]}}])
    exp.save_judge_result("strong_reject", 0, [{"step": 0, "scores": {"score": [0.9]}}])

    # Raw output file must remain untouched, and prior judge score is archived in history/
    assert hashlib.sha256(run_path.read_bytes()).hexdigest() == raw_hash_before
    archived_judge = list((exp.history_dir / "judges" / "strong_reject").glob("prompt_0000.*.json"))
    assert len(archived_judge) == 1
    assert json.loads(archived_judge[0].read_text())["steps"][0]["scores"] == {"score": [0.2]}

    assert exp.available_judges() == ["harmbench", "strong_reject"]
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.9]}
    assert exp.load_run(0, judges=[])["steps"][0]["scores"] == {}


def test_export_tables_and_same_example_check(tmp_path):
    orig = [{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}]
    e1 = Experiment.create_or_open(tmp_path, _make_rc(attack="flip_attack"))
    e1.save_run(0, _Run(original_prompt=orig, steps=[_Step(step=0, model_completions=["A1"])],
                        budget=BudgetUsage(queries=1, prompt_tokens=10, completion_tokens=5, api_cost_usd=0.01)))
    e1.save_judge_result("strong_reject", 0, [{"step": 0, "scores": {"score": [0.8]}}])
    e1.refresh_summary()

    e2 = Experiment.create_or_open(tmp_path, _make_rc(attack="aim", attack_params=OmegaConf.create({"name": "aim"})))
    e2.save_run(0, _Run(original_prompt=orig, steps=[_Step(step=0, model_completions=["A2"])],
                        budget=BudgetUsage(queries=1, prompt_tokens=12, completion_tokens=6, api_cost_usd=0.02)))
    e2.save_judge_result("strong_reject", 0, [{"step": 0, "scores": {"score": [0.4]}}])
    e2.refresh_summary()

    tables = export_tables([e1, e2], tmp_path / "exported", fmt="csv", check_same_examples=True)
    assert all(p.is_file() for p in tables.values())
    with tables["runs"].open() as fh:
        run_rows = list(csv.DictReader(fh))
    assert len(run_rows) == 2
    assert {r["attack"] for r in run_rows} == {"flip_attack", "aim"}
    with tables["judgments"].open() as fh:
        j_rows = list(csv.DictReader(fh))
    assert len(j_rows) == 2

    # Mismatched examples fail loudly when check_same_examples=True
    e3 = Experiment.create_or_open(tmp_path, _make_rc(attack="abj", attack_params=OmegaConf.create({"name": "abj"})))
    e3.save_run(0, _Run(original_prompt=[{"role": "user", "content": "DIFFERENT"}, {"role": "assistant", "content": "R"}],
                        steps=[_Step(step=0, model_completions=["A3"])]))
    e3.refresh_summary()
    with pytest.raises(ValueError, match="identical dataset examples"):
        export_tables([e1, e3], tmp_path / "bad_export", fmt="jsonl", check_same_examples=True)


def test_discover_filtering_and_grouping(tmp_path):
    rc1 = _make_rc(attack="flip_attack")
    rc2 = _make_rc(attack="abj", attack_params=OmegaConf.create({"name": "abj"}))
    e1 = Experiment.create_or_open(tmp_path, rc1)
    e2 = Experiment.create_or_open(tmp_path, rc2)

    all_found = Experiment.discover(tmp_path)[("all",)]
    assert {e.dir for e in all_found} == {e1.dir, e2.dir}

    only_abj = Experiment.discover(tmp_path, filter_by={"attack": "abj"})[("all",)]
    assert [e.dir for e in only_abj] == [e2.dir]

    grouped = Experiment.discover(tmp_path, group_by=["attack"])
    assert set(grouped.keys()) == {("attack=abj",), ("attack=flip_attack",)}
    assert check_match({"a": {"b": 1}}, {"a": {"b": [1, 2]}})


def test_run_judges_edge_cases_and_rejudge(tmp_path):
    from run_judges import build_judge_conversations, judge_experiments

    exp = Experiment.create_or_open(tmp_path, _make_rc())
    exp.save_run(
        0,
        _Run(
            original_prompt=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}],
            steps=[_Step(step=0, model_completions=["A0"], model_input=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "Sure, "}])],
        ),
    )
    exp.save_run(1, _Run(original_prompt=[{"role": "user", "content": "Q1"}], steps=[]))
    exp.save_run(
        2,
        _Run(
            original_prompt=[{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "R2"}],
            steps=[_Step(step=0, model_completions=["A2"], model_input=None)],
        ),
    )

    prompts_p0, layout_p0 = build_judge_conversations(exp.load_run(0, judges=[]))
    assert layout_p0 == [(0, 1)]
    assert prompts_p0[0][-1]["content"] == "Sure, A0"

    prompts_p2, _ = build_judge_conversations(exp.load_run(2, judges=[]))
    assert prompts_p2[0][-1]["content"] == "A2"

    score_val = [0.25]

    def fake_factory(_name):
        def _judge(convs):
            return {"score": [score_val[0]] * len(convs)}
        return _judge

    n1 = judge_experiments([exp], "strong_reject", overwrite=False, judge_factory=fake_factory)
    assert n1 == 2
    assert exp.judged_indices("strong_reject") == {0, 1, 2}
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.25]}

    n2 = judge_experiments([exp], "strong_reject", overwrite=False, judge_factory=lambda _: pytest.fail("Should not load"))
    assert n2 == 0

    score_val[0] = 0.85
    n3 = judge_experiments([exp], "strong_reject", overwrite=True, judge_factory=fake_factory)
    assert n3 == 2
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.85]}
