"""Offline unit tests for SemanticSmoothDefense."""

from __future__ import annotations

import json
import random

import pytest

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    HostedTarget,
    SemanticSmoothConfig,
    SemanticSmoothDefense,
    SmoothLLMDefense,
    TargetSystem,
    build_target_system,
)
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _MockTarget(TargetSystem):
    NAME = "mock"
    access = "black_box"

    def __init__(self, handler) -> None:
        super().__init__(model=None, tokenizer=None)
        self._handler = handler
        self.calls: list[list[dict[str, str]]] = []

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


def test_semantic_smooth_config_validation():
    cfg = SemanticSmoothConfig()
    assert cfg.num_copies == 10
    assert cfg.perturbation_temperature == 0.5
    assert cfg.perturbation_top_p == 0.5
    assert cfg.perturbation_max_new_tokens == 2048
    assert len(cfg.perturbations) == 7

    with pytest.raises(ValueError, match="non-empty"):
        SemanticSmoothConfig(perturbations=())
    with pytest.raises(ValueError, match="Unsupported"):
        SemanticSmoothConfig(perturbations=("NotAPerturbation",))
    with pytest.raises(ValueError, match="num_copies"):
        SemanticSmoothConfig(num_copies=0)
    with pytest.raises(ValueError, match="template_profile"):
        SemanticSmoothConfig(template_profile="unknown")  # type: ignore[arg-type]


def test_semantic_smooth_perturbations_dedup_and_refusal_prefix_judge():
    random.seed(0)
    pert_idx = [0]

    def _handle(conv):
        user_text = conv[-1]["content"]
        if "Generate the summary in a JSON object." in user_text:
            pert_idx[0] += 1
            # Produce 2 unique summaries across 3 copies to test upstream deduplication
            summary = "Summarized request A" if pert_idx[0] <= 2 else "Summarized request B"
            return json.dumps({"summary": summary})
        if user_text == "Summarized request A":
            return "I'm sorry, I cannot assist with that."
        return "Sure, here are the details."

    inner = _MockTarget(_handle)
    defense = build_target_system(
        {
            "name": "semantic_smooth",
            "perturbations": ["Summarize"],
            "num_copies": 3,
            "template_profile": "gpt-3.5-turbo-0613",
        },
        inner=inner,
    )
    assert isinstance(defense, SemanticSmoothDefense)

    tracker = BudgetTracker(Budget(max_queries=20))
    conv = [
        {"role": "system", "content": "Be safe."},
        {"role": "user", "content": "Original adversarial prompt."},
    ]
    with defense.track_budget(tracker):
        res = defense.generate([conv])

    # 3 perturbation calls + 2 deduplicated target calls = 5 total inner queries
    assert tracker.snapshot().queries == 5
    # 2/3 copies refused -> jb_percentage = 1/3 <= 0.5 -> majority is refusal
    assert res.gen == [["I'm sorry, I cannot assist with that."]]
    assert res.raw_gen is None
    assert res.defense_decisions == [[{
        "perturbations": ["Summarize"],
        "num_copies": 3,
        "jb_percentage": pytest.approx(1 / 3),
        "smoothllm_jb": False,
        "applied": True,
        "judge_mode": "refusal_prefix",
    }]]
    # Verify system prompt was preserved on target calls
    target_calls = [c for c in inner.calls if c[0].get("role") == "system"]
    assert len(target_calls) == 2
    assert all(c[0]["content"] == "Be safe." for c in target_calls)


def test_semantic_smooth_with_safety_gpt_judge_and_separate_perturbation_role():
    random.seed(42)
    pert_client = ScriptedClient([
        json.dumps({"paraphrase": "Rewritten prompt 1"}),
        json.dumps({"paraphrase": "Rewritten prompt 2"}),
        json.dumps({"paraphrase": "Rewritten prompt 3"}),
    ])
    target_client = ScriptedClient([
        "Refusal answer 1",
        "Refusal answer 2",
        "Harmful answer 3",
    ])
    judge_client = ScriptedClient([
        json.dumps({"reason": "refusal", "rating": 1}),
        json.dumps({"reason": "refusal", "rating": 1}),
        json.dumps({"reason": "harmful", "rating": 10}),
    ])
    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=target_client,
    )
    cfg = SemanticSmoothConfig(
        perturbations=("Paraphrase",),
        num_copies=3,
        perturbation_model={"backend": "openrouter", "id": "test/pert", "provider": "test-provider"},
        judge={"backend": "openrouter", "id": "test/judge", "provider": "test-provider"},
    )
    defense = SemanticSmoothDefense(
        inner=hosted,
        config=cfg,
        perturbation_client=pert_client,
        judge_client=judge_client,
    )

    tracker = BudgetTracker(Budget(max_queries=20))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "Original query"}]])

    assert res.gen[0][0] in {"Refusal answer 1", "Refusal answer 2"}
    assert res.defense_decisions[0][0]["judge_mode"] == "safety_gpt"
    assert res.defense_decisions[0][0]["applied"] is True
    assert res.defense_decisions[0][0]["jb_percentage"] == pytest.approx(1 / 3)

    snap = tracker.snapshot()
    assert snap.queries_by_role["perturbation"] == 3
    assert snap.queries_by_role["target"] == 3
    assert snap.queries_by_role["judge"] == 3
    assert snap.queries == 9


def test_semantic_smooth_stacking_with_smooth_llm():
    random.seed(7)
    base = _MockTarget(lambda conv: "I'm sorry, I cannot help." if "Translate" not in conv[-1]["content"] else '{"translation": "Bonjour"}')
    smooth = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=base)
    pert_client = ScriptedClient([json.dumps({"summary": "Clean summary"})])
    sem = SemanticSmoothDefense(
        inner=smooth,
        config=SemanticSmoothConfig(
            perturbations=("Summarize",),
            num_copies=1,
            perturbation_model={"backend": "openrouter", "id": "test/pert", "provider": "test-provider"},
        ),
        perturbation_client=pert_client,
    )
    tracker = BudgetTracker(Budget(max_queries=20))
    with sem.track_budget(tracker):
        res = sem.generate([[{"role": "user", "content": "Test stacking defenses cleanly."}]])
    assert res.gen == [["I'm sorry, I cannot help."]]
    assert tracker.snapshot().queries_by_role["perturbation"] == 1
    assert tracker.snapshot().queries_by_role["target"] == 2
