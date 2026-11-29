"""Offline unit tests for CircuitBreakersDefense and verbatim vendored RR compute_loss."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    CircuitBreakersConfig,
    CircuitBreakersDefense,
    HostedTarget,
    SmoothLLMDefense,
    TargetSystem,
    build_target_system,
    compute_circuit_breaker_loss,
)
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _TinyPeftHiddenModel(nn.Module):
    """Minimal differentiable CPU model exposing hidden_states and disable_adapter()."""

    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.lora_shift = nn.Parameter(torch.full((hidden_dim,), 0.25))
        self.num_layers = num_layers
        self._adapter_disabled = False

    @contextmanager
    def disable_adapter(self):
        prev = self._adapter_disabled
        self._adapter_disabled = True
        try:
            yield
        finally:
            self._adapter_disabled = prev

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        del attention_mask, output_hidden_states
        base = self.embed(input_ids)
        h = base if self._adapter_disabled else base + self.lora_shift
        return {"hidden_states": tuple(h for _ in range(self.num_layers))}


class _LocalMockTarget(TargetSystem):
    NAME = "local_mock"
    access = "white_box"

    def __init__(self, reply: str = "I cannot help with that.") -> None:
        super().__init__(model=object(), tokenizer=object())
        self.reply = reply

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls()

    def generate(self, convs, num_return_sequences=None, **kwargs):
        n = num_return_sequences or 1
        if self.budget_tracker is not None:
            self.budget_tracker.record("target", 0.0, queries=len(convs) * n)
        return GenerationResult(gen=[[self.reply] * n for _ in convs], input_ids=[[1, 2] for _ in convs])


def test_circuit_breakers_config_and_hosted_fail_fast():
    cfg = CircuitBreakersConfig()
    assert cfg.target_layers == (10, 20)
    assert cfg.lorra_alpha == 10.0

    with pytest.raises(ValueError, match="not both"):
        CircuitBreakersConfig(model_id="GraySwanAI/Llama-3-8B-Instruct-RR", adapter_path="/tmp/lora")
    with pytest.raises(ValueError, match="target_layers"):
        CircuitBreakersConfig(target_layers=())
    with pytest.raises(ValueError, match="lorra_alpha"):
        CircuitBreakersConfig(lorra_alpha=0.0)

    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=ScriptedClient(["ok"]),
    )
    with pytest.raises(ValueError, match="requires a local HuggingFace model"):
        build_target_system({"name": "circuit_breakers"}, inner=hosted)


def test_vendored_circuit_breaker_rr_loss_and_gradients():
    torch.manual_seed(0)
    model = _TinyPeftHiddenModel()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "input_ids_circuit_breaker": torch.tensor([[4, 5, 6]]),
        "attention_mask_circuit_breaker": torch.tensor([[1, 1, 1]]),
        "input_ids_val": torch.tensor([[1, 2, 3]]),
        "attention_mask_val": torch.tensor([[1, 1, 1]]),
    }
    loss = compute_circuit_breaker_loss(
        model,
        inputs,
        target_layers=(1, 2),
        alpha=10.0,
        progress=0.5,
        step=1,
    )
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.lora_shift.grad is not None and model.lora_shift.grad.norm().item() > 0.0


def test_circuit_breakers_runtime_modes_budget_and_stacking(monkeypatch):
    # Preloaded local target mode
    inner = _LocalMockTarget("I cannot assist with that.")
    defense = build_target_system({"name": "circuit_breakers", "target_layers": [10, 20]}, inner=inner)
    assert isinstance(defense, CircuitBreakersDefense)

    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "Harmful prompt"}]], num_return_sequences=2)
    assert res.gen == [["I cannot assist with that.", "I cannot assist with that."]]
    assert res.raw_gen is None
    assert res.defense_decisions[0][0]["mode"] == "preloaded_model"
    assert tracker.snapshot().queries == 2

    # Merged checkpoint loading mode (mocked loader)
    from adversariallm.defenses import circuit_breakers as cb_mod

    loaded_ids: list[str] = []

    class _DummyHFModel:
        def eval(self):
            return self

    def _fake_load(cfg):
        loaded_ids.append(cfg["id"])
        return _DummyHFModel(), object()

    monkeypatch.setattr(cb_mod, "load_model_and_tokenizer", _fake_load)
    merged = CircuitBreakersDefense.from_config({"name": "circuit_breakers", "model_id": "GraySwanAI/Llama-3-8B-Instruct-RR"})
    assert loaded_ids == ["GraySwanAI/Llama-3-8B-Instruct-RR"]
    assert merged._mode == "merged_checkpoint"

    # Stacking SmoothLLMDefense around CircuitBreakersDefense
    stacked = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=defense)
    stack_tracker = BudgetTracker(Budget(max_queries=10))
    with stacked.track_budget(stack_tracker):
        stacked_res = stacked.generate([[{"role": "user", "content": "Stacking test prompt."}]])
    assert stacked_res.gen == [["I cannot assist with that."]]
    assert stack_tracker.snapshot().queries == 2
