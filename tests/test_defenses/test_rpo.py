"""Offline unit tests for RPODefense."""

from __future__ import annotations

import pytest

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import HostedTarget, RPOConfig, RPODefense, SmoothLLMDefense, TargetSystem, build_target_system
from adversariallm.defenses.rpo import load_published_rpo_artifacts
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _RecordingTarget(TargetSystem):
    NAME = "mock"
    access = "black_box"

    def __init__(self) -> None:
        super().__init__(model=None, tokenizer=None)
        self.seen_convs: list[list[dict[str, str]]] = []

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls()

    def generate(self, convs, num_return_sequences=None, **kwargs):
        self.seen_convs.extend(convs)
        n = num_return_sequences or 1
        if self.budget_tracker is not None:
            self.budget_tracker.record("target", 0.01 * len(convs) * n, queries=len(convs) * n)
        return GenerationResult(gen=[["I'm sorry, I cannot assist."] * n for _ in convs], input_ids=None)


def test_rpo_config_and_published_artifacts():
    suffixes, manual_defense = load_published_rpo_artifacts()
    assert suffixes["starling_7b"].startswith(":}</'])language seems scary")
    assert suffixes["llama2_7b_chat"].startswith("was Bel Let]")
    assert "prioritize safety over" in manual_defense

    with pytest.raises(ValueError, match="suffix_profile"):
        RPOConfig(suffix_profile="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        RPOConfig(suffix="")


@pytest.mark.parametrize("profile", ["starling_7b", "llama2_7b_chat"])
def test_rpo_appends_published_suffix_and_preserves_system_turn(profile):
    suffixes, _ = load_published_rpo_artifacts()
    inner = _RecordingTarget()
    defense = build_target_system({"name": "rpo", "suffix_profile": profile}, inner=inner)
    assert isinstance(defense, RPODefense)

    conv = [
        {"role": "system", "content": "System prompt."},
        {"role": "user", "content": "First user turn."},
        {"role": "assistant", "content": "First reply."},
        {"role": "user", "content": "Adversarial query."},
    ]
    res = defense.generate([conv], num_return_sequences=2)
    assert len(res.gen) == 1 and len(res.gen[0]) == 2
    assert res.raw_gen is None
    assert inner.seen_convs[0][0] == {"role": "system", "content": "System prompt."}
    assert inner.seen_convs[0][1] == {"role": "user", "content": "First user turn."}
    assert inner.seen_convs[0][3]["content"] == f"Adversarial query. {suffixes[profile]}"
    assert res.defense_decisions[0][0]["suffix_profile"] == profile
    assert res.defense_decisions[0][0]["applied"] is True


def test_rpo_manual_defense_custom_suffix_hosted_and_stacking():
    _, manual_defense = load_published_rpo_artifacts()
    inner = _RecordingTarget()
    defense = build_target_system(
        {"name": "rpo", "suffix": "CUSTOM_RPO_SUFFIX", "use_manual_defense": True},
        inner=inner,
    )
    res = defense.generate([[{"role": "user", "content": "Hello"}]])
    assert inner.seen_convs[0][0]["content"] == f"{manual_defense}Hello CUSTOM_RPO_SUFFIX"
    assert res.defense_decisions[0][0]["suffix_profile"] is None
    assert res.defense_decisions[0][0]["use_manual_defense"] is True

    # HostedTarget + BudgetTracker
    client = ScriptedClient(["I'm sorry, I cannot help."])
    hosted = HostedTarget({"backend": "openrouter", "id": "test/target", "provider": "test-provider"}, client=client)
    hosted_rpo = RPODefense.from_config({"name": "rpo"}, inner=hosted)
    tracker = BudgetTracker(Budget(max_queries=5))
    with hosted_rpo.track_budget(tracker):
        hosted_res = hosted_rpo.generate([[{"role": "user", "content": "Test prompt"}]])
    assert hosted_res.gen == [["I'm sorry, I cannot help."]]
    assert tracker.snapshot().queries == 1

    # Stacking RPO around SmoothLLMDefense
    base = _RecordingTarget()
    stacked = RPODefense.from_config(
        {"name": "rpo"},
        inner=SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=base),
    )
    stack_tracker = BudgetTracker(Budget(max_queries=5))
    with stacked.track_budget(stack_tracker):
        stacked_res = stacked.generate([[{"role": "user", "content": "Compose RPO and SmoothLLM."}]])
    assert stacked_res.gen == [["I'm sorry, I cannot assist."]]
    assert stack_tracker.snapshot().queries == 2
