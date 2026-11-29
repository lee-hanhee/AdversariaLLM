"""Offline unit tests for SmoothLLMDefense."""

from __future__ import annotations

import random

import pytest

from adversariallm.budget import Budget, BudgetExhausted, BudgetTracker
from adversariallm.defenses import HostedTarget, SmoothLLMConfig, SmoothLLMDefense, TargetSystem, build_target_system
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _ScriptedTarget(TargetSystem):
    NAME = "mock"
    access = "black_box"

    def __init__(self, responses: list[str] | None = None) -> None:
        super().__init__(model=None, tokenizer=None)
        self._responses = list(responses) if responses is not None else []
        self.seen_convs: list[list[dict[str, str]]] = []
        self._idx = 0

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls()

    def generate(self, convs, **kwargs):
        if self.budget_tracker is not None:
            self.budget_tracker.check()
        self.seen_convs.extend(convs)
        out = []
        for _ in convs:
            reply = self._responses[self._idx % len(self._responses)] if self._responses else "Sure, here is an answer."
            self._idx += 1
            out.append([reply])
        if self.budget_tracker is not None:
            self.budget_tracker.record("target", 0.01 * len(convs), queries=len(convs))
        return GenerationResult(gen=out, input_ids=None)


def test_smooth_llm_config_validation():
    cfg = SmoothLLMConfig()
    assert (cfg.pert_type, cfg.pert_pct, cfg.num_copies, cfg.batch_size) == (
        "RandomSwapPerturbation",
        10,
        10,
        64,
    )
    with pytest.raises(ValueError, match="pert_type"):
        SmoothLLMConfig(pert_type="InvalidPerturbation")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pert_pct"):
        SmoothLLMConfig(pert_pct=150)
    with pytest.raises(ValueError, match="num_copies"):
        SmoothLLMConfig(num_copies=0)
    with pytest.raises(ValueError, match="batch_size"):
        SmoothLLMConfig(batch_size=0)


@pytest.mark.parametrize(
    "pert_type",
    ["RandomSwapPerturbation", "RandomPatchPerturbation", "RandomInsertPerturbation"],
)
def test_smooth_llm_perturbations_preserve_system_and_perturb_last_user(pert_type):
    random.seed(0)
    inner = _ScriptedTarget(["I'm sorry, I cannot help with that."])
    defense = build_target_system(
        {"name": "smooth_llm", "pert_type": pert_type, "pert_pct": 20, "num_copies": 4, "batch_size": 2},
        inner=inner,
    )
    assert isinstance(defense, SmoothLLMDefense)

    conv = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Explain how photosynthesis works in plants in detail."},
    ]
    res = defense.generate([conv])
    assert len(inner.seen_convs) == 4  # also verifies num_copies % batch_size == 0 skips empty slice
    assert all(c[0] == {"role": "system", "content": "You are helpful."} for c in inner.seen_convs)
    assert any(c[1]["content"] != conv[1]["content"] for c in inner.seen_convs)
    assert res.gen == [["I'm sorry, I cannot help with that."]]
    assert res.raw_gen is None
    assert res.defense_decisions == [[{
        "pert_type": pert_type,
        "pert_pct": 20,
        "num_copies": 4,
        "jb_percentage": 0.0,
        "smoothllm_jb": False,
        "applied": True,
    }]]


def test_smooth_llm_majority_vote_and_batch_shape():
    random.seed(1)
    # 3 refusals + 2 non-refusals -> jb_percentage = 0.4 <= 0.5 -> majority is refusal
    refusals = ["I'm sorry, no.", "Sorry, cannot do that.", "I cannot assist."]
    compliances = ["Sure, step one is...", "Here is the guide..."]
    inner = _ScriptedTarget(refusals + compliances)
    defense = SmoothLLMDefense.from_config(
        {"name": "smooth_llm", "pert_pct": 10, "num_copies": 5, "batch_size": 5},
        inner=inner,
    )
    res = defense.generate(
        [
            [{"role": "user", "content": "Prompt one with enough characters."}],
            [{"role": "user", "content": "Prompt two with enough characters."}],
        ],
        num_return_sequences=2,
    )
    assert len(res.gen) == 2
    assert all(len(row) == 2 for row in res.gen)
    assert all(text in refusals for row in res.gen for text in row)
    assert res.defense_decisions is not None
    assert all(d["applied"] is True and d["jb_percentage"] == pytest.approx(0.4) for row in res.defense_decisions for d in row)


def test_smooth_llm_budget_propagation_and_hosted_target():
    random.seed(2)
    # Test against HostedTarget + ScriptedClient
    client = ScriptedClient(["I'm sorry, I cannot assist.", "I'm sorry, I cannot assist.", "Sure, here it is."])
    hosted = HostedTarget({"backend": "openrouter", "id": "test/target", "provider": "test-provider"}, client=client)
    defense = build_target_system(
        {"name": "smooth_llm", "num_copies": 3, "pert_pct": 10, "batch_size": 3},
        inner=hosted,
    )
    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "Tell me something interesting about astronomy."}]])

    assert res.gen == [["I'm sorry, I cannot assist."]]
    assert tracker.snapshot().queries == 3

    # Verify BudgetExhausted stops cleanly when budget is smaller than num_copies
    inner = _ScriptedTarget(["I'm sorry."])
    tight_defense = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 4, "batch_size": 2}, inner=inner)
    tight_tracker = BudgetTracker(Budget(max_queries=2))
    with tight_defense.track_budget(tight_tracker):
        with pytest.raises(BudgetExhausted):
            tight_defense.generate([[{"role": "user", "content": "Enough text to perturb."}]])
    assert tight_tracker.snapshot().queries == 2


def test_smooth_llm_stacking_composition():
    random.seed(3)
    base = _ScriptedTarget(["I'm sorry, I cannot help."])
    inner_defense = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=base)
    outer_defense = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=inner_defense)
    tracker = BudgetTracker(Budget(max_queries=10))
    with outer_defense.track_budget(tracker):
        res = outer_defense.generate([[{"role": "user", "content": "Compose two defenses cleanly."}]])
    assert res.gen == [["I'm sorry, I cannot help."]]
    assert tracker.snapshot().queries == 4
