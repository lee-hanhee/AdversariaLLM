"""Runtime decoding-time TargetSystem defense wrapper for vendored SafeDecoding (Xu et al., 2024)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import torch

from ..budget import BudgetTracker
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "safe_decoding"


@lru_cache(maxsize=1)
def _load_vendored_safe_decoding():
    """Load verbatim upstream utils/safe_decoding.py without modifying vendored bytes."""
    spec = importlib.util.spec_from_file_location(
        "adversariallm_vendored_safe_decoding",
        VENDORED_DIR / "safe_decoding.py",
    )
    mod = importlib.util.module_from_spec(spec)
    needs_peft_stub = importlib.util.find_spec("peft") is None
    prev_peft = sys.modules.get("peft")
    if needs_peft_stub:
        peft_stub = types.ModuleType("peft")
        peft_stub.PeftModel = object  # type: ignore[attr-defined]
        peft_stub.PeftModelForCausalLM = object  # type: ignore[attr-defined]
        sys.modules["peft"] = peft_stub
    try:
        spec.loader.exec_module(mod)
    finally:
        if needs_peft_stub:
            if prev_peft is None:
                sys.modules.pop("peft", None)
            else:
                sys.modules["peft"] = prev_peft
    return mod.SafeDecoding


class _DeviceTensorProxy:
    """Adapter for upstream safe_decoding.py's `.cuda(self.model.device)` call so CPU and CUDA devices both work."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def cuda(self, device=None) -> torch.Tensor:
        return self._tensor.to(device) if device is not None else self._tensor


@dataclass
class SafeDecodingConfig:
    alpha: float = 3.0
    first_m: int = 2
    top_k: int = 10
    num_common_tokens: int = 5
    adapter_names: tuple[str, str] = ("base", "expert")
    expert_adapter_path: str | None = None
    max_new_tokens: int = 256
    verbose: bool = False

    def __post_init__(self) -> None:
        self.adapter_names = tuple(self.adapter_names)  # type: ignore[assignment]
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) or self.alpha < 0:
            raise ValueError(f"SafeDecoding alpha must be a non-negative number, got {self.alpha!r}.")
        if isinstance(self.first_m, bool) or not isinstance(self.first_m, int) or self.first_m < 1:
            raise ValueError(f"SafeDecoding first_m must be an integer >= 1, got {self.first_m!r}.")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(f"SafeDecoding top_k must be an integer >= 1, got {self.top_k!r}.")
        if (
            isinstance(self.num_common_tokens, bool)
            or not isinstance(self.num_common_tokens, int)
            or self.num_common_tokens < 1
        ):
            raise ValueError(
                f"SafeDecoding num_common_tokens must be an integer >= 1, got {self.num_common_tokens!r}."
            )
        if len(self.adapter_names) != 2 or not all(isinstance(a, str) and a for a in self.adapter_names):
            raise ValueError(f"SafeDecoding adapter_names must be a 2-tuple of non-empty strings, got {self.adapter_names!r}.")
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 1:
            raise ValueError(f"SafeDecoding max_new_tokens must be an integer >= 1, got {self.max_new_tokens!r}.")


class SafeDecodingDefense(TargetSystem):
    NAME = "safe_decoding"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: SafeDecodingConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
        super().__init__(self.inner.model, self.inner.tokenizer)
        self.config = config or SafeDecodingConfig()
        if self.inner.model is None or self.inner.tokenizer is None:
            raise ValueError(
                "SafeDecoding requires a local HuggingFace model and tokenizer; hosted/API targets are not supported."
            )
        self._decoding_model = self.inner.model
        if self.config.expert_adapter_path is not None:
            from peft import PeftModel

            self._decoding_model = PeftModel.from_pretrained(
                self.inner.model,
                self.config.expert_adapter_path,
                adapter_name=self.config.adapter_names[1],
            )
        self._vendored_cls = _load_vendored_safe_decoding()

    @contextmanager
    def track_budget(self, tracker: BudgetTracker | None):
        with super().track_budget(tracker), self.inner.track_budget(tracker):
            yield

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        model=None,
        tokenizer=None,
        inner: TargetSystem | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
    ) -> "SafeDecodingDefense":
        defense_cfg = SafeDecodingConfig(
            alpha=cfg.get("alpha", SafeDecodingConfig.alpha),
            first_m=cfg.get("first_m", SafeDecodingConfig.first_m),
            top_k=cfg.get("top_k", SafeDecodingConfig.top_k),
            num_common_tokens=cfg.get("num_common_tokens", SafeDecodingConfig.num_common_tokens),
            adapter_names=tuple(cfg.get("adapter_names", SafeDecodingConfig.adapter_names)),
            expert_adapter_path=cfg.get("expert_adapter_path", SafeDecodingConfig.expert_adapter_path),
            max_new_tokens=cfg.get("max_new_tokens", SafeDecodingConfig.max_new_tokens),
            verbose=cfg.get("verbose", SafeDecodingConfig.verbose),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            inner=inner,
            config=defense_cfg,
            default_generate_kwargs=default_generate_kwargs,
        )

    def _build_gen_config(
        self,
        *,
        max_new_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
    ) -> Any:
        base_cfg = getattr(self._decoding_model, "generation_config", None)
        gen_config = copy.deepcopy(base_cfg) if base_cfg is not None else types.SimpleNamespace()
        gen_config.max_new_tokens = max_new_tokens if max_new_tokens is not None else self.config.max_new_tokens
        do_sample = bool(temperature is not None and temperature > 0)
        gen_config.do_sample = do_sample
        gen_config.top_p = top_p if top_p is not None else (1.0 if do_sample else None)
        if temperature is not None and do_sample:
            gen_config.temperature = temperature
        return gen_config

    def _tokenize_conversation(self, conv: Conversation) -> dict[str, torch.Tensor]:
        formatted = self.inner.tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.inner.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def generate(
        self,
        convs: list[Conversation],
        num_return_sequences: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        filters: list[dict] | None = None,
        retry_overrides: RetryOverrides | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        del filters, retry_overrides, kwargs
        if not convs:
            return GenerationResult(gen=[], input_ids=[], raw_gen=None, defense_decisions=[])

        n = num_return_sequences or 1
        decoder = self._vendored_cls(
            self._decoding_model,
            self.inner.tokenizer,
            list(self.config.adapter_names),
            alpha=self.config.alpha,
            first_m=self.config.first_m,
            top_k=self.config.top_k,
            num_common_tokens=self.config.num_common_tokens,
            verbose=self.config.verbose,
        )

        gen: list[list[str]] = []
        input_ids_list: list[list[int]] = []
        decisions: list[list[dict[str, Any]]] = []

        for conv in convs:
            encoded = self._tokenize_conversation(conv)
            prompt_ids = encoded["input_ids"][0].tolist()
            input_ids_list.append(prompt_ids)

            row_outputs: list[str] = []
            row_decisions: list[dict[str, Any]] = []
            for _ in range(n):
                if self.budget_tracker is not None:
                    self.budget_tracker.check()
                proxied_inputs = {k: _DeviceTensorProxy(v.clone()) for k, v in encoded.items()}
                gen_config = self._build_gen_config(
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                if self.budget_tracker is not None:
                    with self.budget_tracker.measure_gpu() as elapsed:
                        text, output_len = decoder.safedecoding_lora(proxied_inputs, gen_config=gen_config)
                    self.budget_tracker.record(
                        "target",
                        0.0,
                        queries=1,
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=int(output_len),
                        gpu_seconds=elapsed[0],
                    )
                else:
                    text, output_len = decoder.safedecoding_lora(proxied_inputs, gen_config=gen_config)

                row_outputs.append(text)
                row_decisions.append({
                    "applied": True,
                    "alpha": self.config.alpha,
                    "first_m": self.config.first_m,
                    "num_common_tokens": self.config.num_common_tokens,
                    "output_length": int(output_len),
                })

            gen.append(row_outputs)
            decisions.append(row_decisions)

        return GenerationResult(
            gen=gen,
            input_ids=input_ids_list,
            raw_gen=None,
            defense_decisions=decisions,
        )
