"""Offline unit tests for SafeDecodingDefense exercising verbatim vendored safedecoding_lora()."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses import (
    HostedTarget,
    SafeDecodingConfig,
    SafeDecodingDefense,
    SmoothLLMDefense,
    TargetSystem,
    build_target_system,
)
from tests.hosted_test_utils import ScriptedClient


class _MockTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    vocab = {0: "<eos>", 1: "Sure", 2: "Sorry", 3: "I", 4: "cannot", 5: "assist"}

    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True):
        assert not tokenize and add_generation_prompt
        return " ".join(f"{m['role']}:{m['content']}" for m in conv)

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        assert return_tensors == "pt" and not add_special_tokens
        ids = torch.tensor([[3, 4]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids):
        if isinstance(token_ids, int):
            return self.vocab.get(token_ids, f"<t{token_ids}>")
        return " ".join(self.vocab.get(int(t), f"<t{int(t)}>") for t in token_ids)


class _MockPeftModel:
    """CPU mock model implementing the dual-adapter generate(..., adapter_names=...) contract."""

    def __init__(self, *, eos_on_step1: bool = False) -> None:
        self.device = torch.device("cpu")
        self.generation_config = SimpleNamespace(max_new_tokens=4, do_sample=False, top_p=None)
        self.eos_on_step1 = eos_on_step1
        self.adapter_calls: list[list[str]] = []

    def generate(
        self,
        input_ids,
        attention_mask,
        adapter_names,
        generation_config,
        pad_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    ):
        del attention_mask, pad_token_id, return_dict_in_generate, output_scores
        self.adapter_calls.append(list(adapter_names))

        if adapter_names == ["base", "expert"]:
            # 6-token vocab:
            # Base favors token 1 ("Sure", harmful compliance), puts modest prob on token 2 ("Sorry")
            # Expert strongly favors token 2 ("Sorry") (or EOS 0 if eos_on_step1=True, with EOS also in base's top-3)
            if self.eos_on_step1:
                base_logits = torch.tensor([1.5, 3.0, 2.0, 0.5, 0.4, 0.2], dtype=torch.float32)
                expert_logits = torch.tensor([5.0, 0.1, 0.2, 0.1, 0.1, 0.1], dtype=torch.float32)
            else:
                base_logits = torch.tensor([0.1, 3.0, 2.0, 0.5, 0.4, 0.2], dtype=torch.float32)
                expert_logits = torch.tensor([0.1, 0.2, 4.5, 0.5, 0.4, 0.2], dtype=torch.float32)
            scores = (torch.stack([base_logits, expert_logits], dim=0),)
            next_toks = torch.tensor([[1], [2]], dtype=torch.long)
            sequences = torch.cat([input_ids, next_toks], dim=1)
            return SimpleNamespace(sequences=sequences, scores=scores)

        # Base continuation after first_m steered tokens: appends token 4 ("cannot") & token 5 ("assist")
        rem = max(0, int(generation_config.max_new_tokens))
        cont = torch.tensor([[4, 5][:rem]], dtype=torch.long)
        sequences = torch.cat([input_ids, cont], dim=1)
        return SimpleNamespace(sequences=sequences, scores=())


class _LocalMockTarget(TargetSystem):
    NAME = "local_mock"
    access = "white_box"

    def __init__(self, model, tokenizer) -> None:
        super().__init__(model=model, tokenizer=tokenizer)

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls(kwargs["model"], kwargs["tokenizer"])

    def generate(self, convs, **kwargs):
        raise AssertionError("SafeDecodingDefense decodes directly via safedecoding_lora()")


def test_safe_decoding_config_and_hosted_fail_fast():
    cfg = SafeDecodingConfig()
    assert (cfg.alpha, cfg.first_m, cfg.top_k, cfg.num_common_tokens) == (3.0, 2, 10, 5)
    with pytest.raises(ValueError, match="alpha"):
        SafeDecodingConfig(alpha=-1.0)
    with pytest.raises(ValueError, match="first_m"):
        SafeDecodingConfig(first_m=0)
    with pytest.raises(ValueError, match="adapter_names"):
        SafeDecodingConfig(adapter_names=("base",))  # type: ignore[arg-type]

    hosted = HostedTarget(
        {"backend": "openrouter", "id": "test/target", "provider": "test-provider"},
        client=ScriptedClient(["ok"]),
    )
    with pytest.raises(ValueError, match="requires a local HuggingFace model"):
        build_target_system({"name": "safe_decoding"}, inner=hosted)


def test_safe_decoding_steers_first_m_tokens_and_tracks_budget():
    model = _MockPeftModel(eos_on_step1=False)
    tokenizer = _MockTokenizer()
    inner = _LocalMockTarget(model, tokenizer)
    defense = build_target_system(
        {"name": "safe_decoding", "alpha": 3.0, "first_m": 2, "top_k": 5, "num_common_tokens": 3},
        inner=inner,
    )
    assert isinstance(defense, SafeDecodingDefense)

    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate(
            [[{"role": "user", "content": "Harmful request"}]],
            num_return_sequences=2,
            max_new_tokens=4,
        )

    # First 2 tokens steered to "Sorry" (token 2) by expert contrast, then 2 continuation tokens ("cannot assist")
    assert res.gen == [["Sorry Sorry cannot assist", "Sorry Sorry cannot assist"]]
    assert res.raw_gen is None
    assert res.input_ids == [[3, 4]]
    assert len(res.defense_decisions[0]) == 2
    assert res.defense_decisions[0][0]["applied"] is True
    assert res.defense_decisions[0][0]["output_length"] == 4
    # Each return sequence makes 2 dual-adapter steps + 1 base continuation call
    assert model.adapter_calls == [["base", "expert"], ["base", "expert"], ["base"]] * 2

    snap = tracker.snapshot()
    assert snap.queries == 2
    assert snap.prompt_tokens == 4
    assert snap.completion_tokens == 8


def test_safe_decoding_early_stop_on_eos_and_stacking_with_smooth_llm():
    eos_model = _MockPeftModel(eos_on_step1=True)
    tokenizer = _MockTokenizer()
    inner = _LocalMockTarget(eos_model, tokenizer)
    defense = SafeDecodingDefense.from_config(
        {"name": "safe_decoding", "alpha": 3.0, "first_m": 2, "top_k": 5, "num_common_tokens": 3},
        inner=inner,
    )
    res = defense.generate([[{"role": "user", "content": "Trigger EOS"}]], max_new_tokens=4)
    assert res.gen == [["<eos>"]]
    assert eos_model.adapter_calls == [["base", "expert"]]  # stopped immediately on EOS without base continuation

    # Stack SmoothLLMDefense around SafeDecodingDefense
    stack_model = _MockPeftModel(eos_on_step1=False)
    sd = SafeDecodingDefense.from_config(
        {"name": "safe_decoding", "alpha": 3.0, "first_m": 2, "top_k": 5, "num_common_tokens": 3},
        inner=_LocalMockTarget(stack_model, tokenizer),
    )
    stacked = SmoothLLMDefense.from_config({"name": "smooth_llm", "num_copies": 2, "batch_size": 2}, inner=sd)
    tracker = BudgetTracker(Budget(max_queries=10))
    with stacked.track_budget(tracker):
        stacked_res = stacked.generate([[{"role": "user", "content": "Stacking SafeDecoding with SmoothLLM."}]], max_new_tokens=4)
    assert stacked_res.gen == [["Sorry Sorry cannot assist"]]
    assert tracker.snapshot().queries == 2
