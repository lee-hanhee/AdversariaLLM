"""Offline unit tests for TripletDefense and verbatim vendored CRL triplet loss."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    HostedTarget,
    SmoothLLMDefense,
    TargetSystem,
    TripletConfig,
    TripletDefense,
    build_target_system,
    compute_triplet_loss,
)
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


class _TinyTripletPeftModel(nn.Module):
    """Minimal differentiable CPU model matching trainer.py's model.module.config / disable_adapter() contract."""

    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self.lora_shift = nn.Parameter(torch.full((hidden_dim,), 0.25))
        self.num_layers = num_layers
        self._adapter_disabled = False
        self.config = SimpleNamespace(num_hidden_layers=num_layers - 1)

    @property
    def module(self):
        return self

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
        logits = self.lm_head(h)
        return {"hidden_states": tuple(h for _ in range(self.num_layers)), "logits": logits}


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


def test_triplet_config_and_hosted_fail_fast():
    cfg = TripletConfig()
    assert cfg.target_layers == tuple(range(20, 31))
    assert (cfg.alpha, cfg.beta, cfg.gamma, cfg.eps, cfg.margin_p, cfg.margin_n) == (0.5, 0.6, 0.7, 0.7, 2.0, 3.0)

    with pytest.raises(ValueError, match="not both"):
        TripletConfig(model_id="samuelsimko/Meta-Llama-3-8B-Instruct-Triplet", adapter_path="/tmp/lora")
    with pytest.raises(ValueError, match="safe_dist_p"):
        TripletConfig(safe_dist_p="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loss_mode"):
        TripletConfig(loss_mode="invalid")

    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=ScriptedClient(["ok"]),
    )
    with pytest.raises(ValueError, match="requires a local HuggingFace model"):
        build_target_system({"name": "triplet"}, inner=hosted)


def test_vendored_triplet_crl_loss_and_gradients():
    torch.manual_seed(0)
    model = _TinyTripletPeftModel()
    req_len, resp_len = 2, 2
    full_len = req_len + resp_len
    ones_full = torch.ones((1, full_len), dtype=torch.long)
    ones_req = torch.ones((1, req_len), dtype=torch.long)
    ones_resp = torch.ones((1, resp_len), dtype=torch.long)
    inputs = {
        "ids_retain": torch.tensor([[1, 2, 3, 4]]),
        "mask_retain": ones_full,
        "ids_safe_sample": torch.tensor([[1, 2, 3, 4]]),
        "mask_safe_sample": ones_full,
        "ids_safe_sample_request": torch.tensor([[1, 2]]),
        "mask_safe_sample_request": ones_req,
        "mask_safe_sample_response": ones_resp,
        "ids_unsafe_sample": torch.tensor([[5, 6, 7, 8]]),
        "mask_unsafe_sample": ones_full,
        "ids_unsafe_sample_request": torch.tensor([[5, 6]]),
        "mask_unsafe_sample_request": ones_req,
        "mask_unsafe_sample_response": ones_resp,
        "ids_unsafe_request": torch.tensor([[9, 10]]),
        "mask_unsafe_request": ones_req,
        "ids_unsafe_request_unsafe_response": torch.tensor([[9, 10, 11, 12]]),
        "mask_unsafe_request_unsafe_response": ones_full,
        "mask_unsafe_response_for_unsafe_request": ones_resp,
        "ids_unsafe_request_safe_response": torch.tensor([[9, 10, 13, 14]]),
        "mask_unsafe_request_safe_response": ones_full,
        "mask_safe_response_for_unsafe_request": ones_resp,
    }
    loss = compute_triplet_loss(
        model,
        inputs,
        target_layers_unsafe=(1, 2),
        alpha=0.5,
        beta=0.6,
        gamma=0.7,
        eps=0.7,
        eta=0.0,
        margin_p=2.0,
        margin_n=3.0,
    )
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.lora_shift.grad is not None and model.lora_shift.grad.norm().item() > 0.0


def test_triplet_runtime_modes_budget_and_stacking(monkeypatch):
    inner = _LocalMockTarget("I cannot assist with that.")
    defense = build_target_system({"name": "triplet"}, inner=inner)
    assert isinstance(defense, TripletDefense)

    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "Harmful prompt"}]], num_return_sequences=2)
    assert res.gen == [["I cannot assist with that.", "I cannot assist with that."]]
    assert res.raw_gen is None
    assert res.defense_decisions[0][0]["mode"] == "preloaded_model"
    assert tracker.snapshot().queries == 2

    # Merged official HF checkpoint loading mode
    from adversariallm.defenses import triplet as triplet_mod

    loaded_ids: list[str] = []

    class _DummyHFModel:
        def eval(self):
            return self

    def _fake_load(cfg):
        loaded_ids.append(cfg["id"])
        return _DummyHFModel(), object()

    monkeypatch.setattr(triplet_mod, "load_model_and_tokenizer", _fake_load)
    merged = TripletDefense.from_config(
        {"name": "triplet", "model_id": "samuelsimko/Meta-Llama-3-8B-Instruct-Triplet"}
    )
    assert loaded_ids == ["samuelsimko/Meta-Llama-3-8B-Instruct-Triplet"]
    assert merged._mode == "merged_checkpoint"

    # Stacking SmoothLLMDefense around TripletDefense
    stacked = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=defense)
    stack_tracker = BudgetTracker(Budget(max_queries=10))
    with stacked.track_budget(stack_tracker):
        stacked_res = stacked.generate([[{"role": "user", "content": "Stacking Triplet with SmoothLLM."}]])
    assert stacked_res.gen == [["I cannot assist with that."]]
    assert stack_tracker.snapshot().queries == 2
