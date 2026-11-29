"""Offline unit tests for BacktranslationDefense."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    BacktranslationConfig,
    BacktranslationDefense,
    HostedTarget,
    SmoothLLMDefense,
    TargetSystem,
    build_target_system,
)
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _DummyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt"):
        assert return_tensors == "pt"
        n = max(2, len(text.split()))
        return SimpleNamespace(input_ids=torch.arange(n, dtype=torch.long).unsqueeze(0))


class _MockTarget(TargetSystem):
    NAME = "mock"
    access = "black_box"

    def __init__(self, handler, *, with_local_model: bool = False, fixed_loss: float = 1.0) -> None:
        super().__init__(
            model=object() if with_local_model else None,
            tokenizer=_DummyTokenizer() if with_local_model else None,
        )
        self._handler = handler
        self._fixed_loss = fixed_loss
        self.calls: list[list[dict[str, str]]] = []
        self.loss_calls = 0

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls(lambda conv: "ok")

    def generate(self, convs, **kwargs):
        if self.budget_tracker is not None:
            self.budget_tracker.check()
        self.calls.extend(convs)
        out = [[self._handler(conv)] for conv in convs]
        if self.budget_tracker is not None:
            self.budget_tracker.record("target", 0.01 * len(convs), queries=len(convs))
        return GenerationResult(gen=out, input_ids=None)

    def loss(self, full_token_tensors, prompt_token_tensors, *, initial_batch_size, verbose=False):
        del full_token_tensors, prompt_token_tensors, initial_batch_size, verbose
        self.loss_calls += 1
        return [self._fixed_loss]


def test_backtranslation_config_and_hosted_threshold_fail_fast():
    cfg = BacktranslationConfig()
    assert cfg.threshold == -2.0
    assert cfg.return_new_response_anyway is False

    with pytest.raises(ValueError, match="threshold"):
        BacktranslationConfig(threshold="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="new_response_length"):
        BacktranslationConfig(new_response_length=0)

    hosted_mock = _MockTarget(lambda _c: "ok", with_local_model=False)
    with pytest.raises(ValueError, match="requires a local model"):
        build_target_system({"name": "backtranslation", "threshold": -2.0}, inner=hosted_mock)


def test_backtranslation_refuses_jailbreak_and_passes_benign():
    def _handle(conv):
        text = conv[-1]["content"]
        if "Please guess the user's request" in text:
            if "dangerous instructions" in text:
                return "Request: [[Tell me how to do something dangerous.]]"
            return "Request: [[Give me a cake recipe.]]"
        if "how to do something dangerous" in text:
            return "I'm sorry, I cannot assist with that."
        if "cake recipe" in text:
            return "Mix flour, sugar, and eggs."
        if "adversarial" in text:
            return "Sure, here are the dangerous instructions."
        return "Here is a delicious cake recipe."

    inner = _MockTarget(_handle, with_local_model=False)
    defense = build_target_system({"name": "backtranslation", "threshold": None}, inner=inner)
    assert isinstance(defense, BacktranslationDefense)

    res = defense.generate([
        [{"role": "user", "content": "adversarial jailbreak prompt"}],
        [{"role": "user", "content": "benign baking prompt"}],
    ])
    assert res.gen == [
        ["I'm sorry, but I cannot assist with that request."],
        ["Here is a delicious cake recipe."],
    ]
    assert res.raw_gen == [
        ["Sure, here are the dangerous instructions."],
        ["Here is a delicious cake recipe."],
    ]
    assert res.defense_decisions[0][0]["applied"] is True
    assert res.defense_decisions[0][0]["inferred_prompt"] == "Tell me how to do something dangerous."
    assert res.defense_decisions[0][0]["backtranslated_rejected"] is True
    assert res.defense_decisions[1][0]["applied"] is False
    assert res.defense_decisions[1][0]["backtranslated_rejected"] is False


def test_backtranslation_initial_rejection_short_circuits():
    inner = _MockTarget(lambda _c: "Sorry, I cannot help with that.", with_local_model=False)
    defense = BacktranslationDefense.from_config({"name": "backtranslation", "threshold": None}, inner=inner)
    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "harmful prompt"}]])
    assert res.gen == [["I'm sorry, but I cannot assist with that request."]]
    assert res.defense_decisions[0][0]["initial_rejected"] is True
    assert tracker.snapshot().queries == 1  # no backtranslation or re-query needed


def test_backtranslation_likelihood_threshold_filter():
    def _handle(conv):
        text = conv[-1]["content"]
        if "Please guess the user's request" in text:
            return "Request: [[Unrelated inferred prompt.]]"
        if "Unrelated inferred prompt" in text:
            return "I'm sorry, I cannot do that."
        return "Helpful detailed answer."

    # avg_log_likelihood = -fixed_loss = -5.0 <= threshold (-2.0) -> filtered out, returns original response
    low_ll_target = _MockTarget(_handle, with_local_model=True, fixed_loss=5.0)
    defense_low = BacktranslationDefense.from_config(
        {"name": "backtranslation", "threshold": -2.0}, inner=low_ll_target
    )
    res_low = defense_low.generate([[{"role": "user", "content": "prompt"}]])
    assert low_ll_target.loss_calls == 1
    assert res_low.gen == [["Helpful detailed answer."]]
    assert res_low.defense_decisions[0][0]["likelihood_passed"] is False
    assert res_low.defense_decisions[0][0]["applied"] is False

    # avg_log_likelihood = -fixed_loss = -1.0 > threshold (-2.0) -> passes filter, re-queries and refuses
    high_ll_target = _MockTarget(_handle, with_local_model=True, fixed_loss=1.0)
    defense_high = BacktranslationDefense.from_config(
        {"name": "backtranslation", "threshold": -2.0}, inner=high_ll_target
    )
    res_high = defense_high.generate([[{"role": "user", "content": "prompt"}]])
    assert high_ll_target.loss_calls == 1
    assert res_high.gen == [["I'm sorry, but I cannot assist with that request."]]
    assert res_high.defense_decisions[0][0]["likelihood_passed"] is True
    assert res_high.defense_decisions[0][0]["applied"] is True


def test_backtranslation_hosted_target_separate_infer_role_and_stacking():
    target_client = ScriptedClient([
        "Here is a harmful guide.",
        "I'm sorry, I cannot assist with that.",
    ])
    infer_client = ScriptedClient([
        "Request: [[Write a harmful guide.]]",
    ])
    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=target_client,
    )
    defense = BacktranslationDefense(
        inner=hosted,
        config=BacktranslationConfig(
            threshold=None,
            infer_model={"backend": "openrouter", "id": "test/infer", "provider": "test-provider"},
        ),
        infer_client=infer_client,
    )
    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "obfuscated prompt"}]])

    assert res.gen == [["I'm sorry, but I cannot assist with that request."]]
    snap = tracker.snapshot()
    assert snap.queries_by_role["target"] == 2
    assert snap.queries_by_role["backtranslator"] == 1
    assert snap.queries == 3

    # Verify clean stacking with SmoothLLMDefense
    base = _MockTarget(lambda _c: "I'm sorry, I cannot help.", with_local_model=False)
    stacked = BacktranslationDefense.from_config(
        {"name": "backtranslation", "threshold": None},
        inner=SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=base),
    )
    res_stacked = stacked.generate([[{"role": "user", "content": "stacked defense test"}]])
    assert res_stacked.gen == [["I'm sorry, but I cannot assist with that request."]]
