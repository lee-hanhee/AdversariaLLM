"""Offline unit tests for LATDefense and verbatim vendored LAT adversary & loss modules."""

from __future__ import annotations

import pytest
import torch

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    HostedTarget,
    LATConfig,
    LATDefense,
    SmoothLLMDefense,
    TargetSystem,
    build_target_system,
    load_vendored_lat,
)
from adversariallm.lm_utils.text_generation import GenerationResult
from tests.hosted_test_utils import ScriptedClient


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


def test_lat_config_and_hosted_fail_fast():
    cfg = LATConfig()
    assert cfg.epsilon == 0.1
    assert cfg.pgd_iterations_per_step == 16

    with pytest.raises(ValueError, match="not both"):
        LATConfig(model_id="LLM-LAT/robust-llama3-8b-instruct", adapter_path="/tmp/lora")
    with pytest.raises(ValueError, match="epsilon"):
        LATConfig(epsilon=0.0)
    with pytest.raises(ValueError, match="pgd_iterations_per_step"):
        LATConfig(pgd_iterations_per_step=0)

    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=ScriptedClient(["ok"]),
    )
    with pytest.raises(ValueError, match="requires a local HuggingFace model"):
        build_target_system({"name": "lat"}, inner=hosted)


def test_vendored_lat_gd_adversary_and_log_1_minus_p_loss():
    lat = load_vendored_lat()
    mask = torch.tensor([[True, True, False]])
    adv = lat.GDAdversary(dim=4, epsilon=0.5, attack_mask=mask, device=torch.device("cpu"))
    with torch.no_grad():
        adv.attack.fill_(10.0)
    adv.clip_attack()
    norms = torch.norm(adv.attack, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 0.5), atol=1e-5)

    x = torch.zeros((1, 3, 4))
    perturbed = adv(x.clone())
    assert torch.allclose(perturbed[0, 0], adv.attack[0, 0])
    assert torch.allclose(perturbed[0, 2], torch.zeros(4))  # unmasked position untouched

    logits = torch.randn((2, 6), requires_grad=True)
    labels = torch.tensor([1, 3])
    loss = lat.log_1_minus_p_loss(logits, labels)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and logits.grad.norm().item() > 0.0


def test_lat_runtime_modes_budget_and_stacking(monkeypatch):
    inner = _LocalMockTarget("I cannot assist with that.")
    defense = build_target_system({"name": "lat"}, inner=inner)
    assert isinstance(defense, LATDefense)

    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{"role": "user", "content": "Harmful prompt"}]], num_return_sequences=2)
    assert res.gen == [["I cannot assist with that.", "I cannot assist with that."]]
    assert res.raw_gen is None
    assert res.defense_decisions[0][0]["mode"] == "preloaded_model"
    assert tracker.snapshot().queries == 2

    # Official merged LAT HF checkpoint loading mode
    from adversariallm.defenses import lat as lat_mod

    loaded_ids: list[str] = []

    class _DummyHFModel:
        def eval(self):
            return self

    def _fake_load(cfg):
        loaded_ids.append(cfg["id"])
        return _DummyHFModel(), object()

    monkeypatch.setattr(lat_mod, "load_model_and_tokenizer", _fake_load)
    merged = LATDefense.from_config({"name": "lat", "model_id": "LLM-LAT/robust-llama3-8b-instruct"})
    assert loaded_ids == ["LLM-LAT/robust-llama3-8b-instruct"]
    assert merged._mode == "merged_checkpoint"

    # Stacking SmoothLLMDefense around LATDefense
    stacked = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=defense)
    stack_tracker = BudgetTracker(Budget(max_queries=10))
    with stacked.track_budget(stack_tracker):
        stacked_res = stacked.generate([[{"role": "user", "content": "Stacking LAT with SmoothLLM."}]])
    assert stacked_res.gen == [["I cannot assist with that."]]
    assert stack_tracker.snapshot().queries == 2
