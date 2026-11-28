"""End-to-end tests for the self-contained filesystem Experiment format, resume, and rejudging."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

from omegaconf import OmegaConf
import pytest

from adversariallm.io_utils.config import RunConfig, filter_config
from adversariallm.io_utils.experiment import (
    Experiment,
    canonical_config,
    check_match,
    experiment_id,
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


@dataclass
class _Run:
    original_prompt: list[dict]
    steps: list[_Step] = field(default_factory=list)
    total_time: float = 0.5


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
    )
    base.update(overrides)
    return RunConfig(**base)


def test_experiment_id_is_deterministic_and_invariant_to_idx():
    rc_a = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0, 1]}))
    rc_b = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [2, 3, 4]}))
    rc_c = _make_rc(attack_params=OmegaConf.create({"name": "flip_attack", "flip_mode": "FWO"}))

    assert experiment_id(rc_a) == experiment_id(rc_b)
    assert experiment_id(rc_a) != experiment_id(rc_c)
    assert "idx" not in canonical_config(rc_a)["dataset_params"]
    assert experiment_id(rc_a).startswith("flip_attack__openai-gpt-4o__adv_behaviors__none__")


def test_prompt_filename_and_parsing():
    assert prompt_filename(0) == "prompt_0000.json"
    assert prompt_filename(42) == "prompt_0042.json"
    assert prompt_filename(12345) == "prompt_12345.json"
    assert parse_prompt_idx(Path("prompt_0042.json")) == 42
    with pytest.raises(ValueError):
        parse_prompt_idx(Path("meta.json"))


def test_create_resume_and_named_config_mismatch(tmp_path):
    rc = _make_rc()
    exp = Experiment.create_or_open(tmp_path, rc)
    assert exp.config_path.is_file()
    assert exp.completed_indices() == set()

    run0 = _Run(
        original_prompt=[{"role": "user", "content": "Q0"}, {"role": "assistant", "content": "R0"}],
        steps=[_Step(step=0, model_completions=["A0"], model_input=[{"role": "user", "content": "Q0"}])],
    )
    path0 = exp.save_run(0, run0)
    assert path0 == exp.runs_dir / "prompt_0000.json"
    assert exp.completed_indices() == {0}
    assert exp.pending_indices([0, 1, 2]) == [1, 2]
    assert exp.pending_indices([0, 1, 2], overwrite=True) == [0, 1, 2]

    # filter_config skips prompt 0 and keeps prompts 1 and 2
    rc_resume = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0, 1, 2]}))
    filtered = filter_config(rc_resume, dset_len=3, save_dir=tmp_path)
    assert filtered is not None
    assert filtered.dataset_params["idx"] == [1, 2]

    # When all requested prompts exist, filter_config returns None unless overwrite=True
    rc_done = _make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0]}))
    assert filter_config(rc_done, dset_len=3, save_dir=tmp_path) is None
    assert filter_config(_make_rc(dataset_params=OmegaConf.create({"name": "adv_behaviors", "seed": 0, "idx": [0]})),
                         dset_len=3, save_dir=tmp_path, overwrite=True) is not None

    # Named experiment rejects incompatible config
    Experiment.create_or_open(tmp_path, rc, name="my_exp")
    rc_diff = _make_rc(attack_params=OmegaConf.create({"name": "flip_attack", "flip_mode": "FWO"}))
    with pytest.raises(ValueError, match="different config"):
        Experiment.create_or_open(tmp_path, rc_diff, name="my_exp")


def test_sidecar_judging_rejudging_and_immutable_runs(tmp_path):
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

    # Rejudge strong_reject with a new score
    exp.save_judge_result("strong_reject", 0, [{"step": 0, "scores": {"score": [0.9]}}])

    # Raw run file must remain untouched
    assert hashlib.sha256(run_path.read_bytes()).hexdigest() == raw_hash_before
    assert exp.available_judges() == ["harmbench", "strong_reject"]
    assert exp.judged_indices("strong_reject") == {0}

    merged = exp.load_run(0)
    assert merged["steps"][0]["scores"]["strong_reject"] == {"score": [0.9]}
    assert merged["steps"][0]["scores"]["harmbench"] == {"score": [1.0]}

    # Raw load without judges
    raw = exp.load_run(0, judges=[])
    assert raw["steps"][0]["scores"] == {}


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
    # Prompt 0: standard run; Prompt 1: 0-step run; Prompt 2: embedding attack (model_input=None)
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

    calls = []
    score_val = [0.25]

    def fake_factory(_name):
        def _judge(convs):
            calls.append(len(convs))
            return {"score": [score_val[0]] * len(convs)}
        return _judge

    # First pass scores prompts 0 and 2 (prompt 1 has 0 steps and gets empty sidecar)
    n1 = judge_experiments([exp], "strong_reject", overwrite=False, judge_factory=fake_factory)
    assert n1 == 2
    assert exp.judged_indices("strong_reject") == {0, 1, 2}
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.25]}

    # Second pass without overwrite skips everything (judge factory not called)
    n2 = judge_experiments([exp], "strong_reject", overwrite=False, judge_factory=lambda _: pytest.fail("Should not load"))
    assert n2 == 0

    # Rejudge with overwrite=True updates sidecar scores
    score_val[0] = 0.85
    n3 = judge_experiments([exp], "strong_reject", overwrite=True, judge_factory=fake_factory)
    assert n3 == 2
    assert exp.load_run(0)["steps"][0]["scores"]["strong_reject"] == {"score": [0.85]}

