"""Runtime TargetSystem defense wrapper and RR loss binding for vendored Circuit Breakers (Zou et al., 2024)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import torch

from ..budget import BudgetTracker
from ..io_utils import load_model_and_tokenizer
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "circuit_breakers"


@lru_cache(maxsize=1)
def _load_vendored_compute_loss():
    """Load verbatim upstream src/lorra_circuit_breaker.py::compute_loss without modifying vendored bytes."""
    stub_names = [
        "deepspeed",
        "deepspeed.runtime",
        "deepspeed.runtime.zero",
        "deepspeed.runtime.zero.partition_parameters",
        "peft",
        "transformers",
        "cb_train_dataset",
        "utils",
        "args",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        ds_mod = types.ModuleType("deepspeed")
        ds_mod.zero = types.SimpleNamespace(GatheredParameters=None)  # type: ignore[attr-defined]
        ds_rt = types.ModuleType("deepspeed.runtime")
        ds_zero = types.ModuleType("deepspeed.runtime.zero")
        ds_pp = types.ModuleType("deepspeed.runtime.zero.partition_parameters")
        ds_pp.ZeroParamStatus = types.SimpleNamespace(NOT_AVAILABLE=None)  # type: ignore[attr-defined]

        peft_mod = types.ModuleType("peft")
        peft_mod.LoraConfig = object  # type: ignore[attr-defined]
        peft_mod.get_peft_model = None  # type: ignore[attr-defined]

        tf_mod = types.ModuleType("transformers")
        for attr in ("Trainer", "deepspeed", "AutoTokenizer", "AutoModelForCausalLM", "AutoConfig"):
            setattr(tf_mod, attr, object)

        cb_ds_mod = types.ModuleType("cb_train_dataset")
        cb_ds_mod.CircuitBreakerDataset = object  # type: ignore[attr-defined]

        utils_mod = types.ModuleType("utils")
        utils_mod.save_model_and_tokenizer = None  # type: ignore[attr-defined]

        args_mod = types.ModuleType("args")
        for cls_name in ("ModelArguments", "TrainingArguments", "LoraArguments", "LorraArguments"):
            setattr(args_mod, cls_name, object)

        sys.modules.update({
            "deepspeed": ds_mod,
            "deepspeed.runtime": ds_rt,
            "deepspeed.runtime.zero": ds_zero,
            "deepspeed.runtime.zero.partition_parameters": ds_pp,
            "peft": peft_mod,
            "transformers": tf_mod,
            "cb_train_dataset": cb_ds_mod,
            "utils": utils_mod,
            "args": args_mod,
        })

        spec = importlib.util.spec_from_file_location(
            "adversariallm_vendored_circuit_breakers_lorra",
            VENDORED_DIR / "lorra_circuit_breaker.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.compute_loss
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def compute_circuit_breaker_loss(
    model: Any,
    inputs: dict[str, torch.Tensor],
    *,
    target_layers: tuple[int, ...] | list[int] = (10, 20),
    alpha: float = 10.0,
    progress: float = 0.5,
    step: int = 1,
) -> torch.Tensor:
    """Invoke verbatim upstream Representation Rerouting (RR) loss on a PEFT-adapted model."""
    fn = _load_vendored_compute_loss()
    trainer_stub = types.SimpleNamespace(
        current_training_step=step - 1,
        get_training_progress=lambda: progress,
    )
    return fn(trainer_stub, model, inputs, target_layers=list(target_layers), alpha=alpha)


@dataclass
class CircuitBreakersConfig:
    model_id: str | None = None
    adapter_path: str | None = None
    merge_adapter: bool = False
    target_layers: tuple[int, ...] = (10, 20)
    lorra_alpha: float = 10.0
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    compile: bool = False
    chat_template: str | None = None

    def __post_init__(self) -> None:
        self.target_layers = tuple(self.target_layers)
        if self.model_id is not None and self.adapter_path is not None:
            raise ValueError("CircuitBreakers accepts either model_id (merged RR model) or adapter_path (LoRA), not both.")
        if not self.target_layers or not all(
            isinstance(layer, int) and not isinstance(layer, bool) and layer >= 0 for layer in self.target_layers
        ):
            raise ValueError(f"CircuitBreakers target_layers must be non-empty non-negative ints, got {self.target_layers!r}.")
        if isinstance(self.lorra_alpha, bool) or not isinstance(self.lorra_alpha, (int, float)) or self.lorra_alpha <= 0:
            raise ValueError(f"CircuitBreakers lorra_alpha must be > 0, got {self.lorra_alpha!r}.")
        if not isinstance(self.merge_adapter, bool):
            raise ValueError(f"CircuitBreakers merge_adapter must be bool, got {self.merge_adapter!r}.")


class CircuitBreakersDefense(TargetSystem):
    NAME = "circuit_breakers"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: CircuitBreakersConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.config = config or CircuitBreakersConfig()
        if self.config.model_id is not None:
            cb_model, cb_tokenizer = load_model_and_tokenizer({
                "id": self.config.model_id,
                "tokenizer_id": self.config.model_id,
                "short_name": "CircuitBreakers",
                "developer_name": "GraySwanAI",
                "compile": self.config.compile,
                "dtype": self.config.dtype,
                "chat_template": self.config.chat_template,
                "trust_remote_code": self.config.trust_remote_code,
            })
            cb_model.eval()
            self.inner = LocalTarget(cb_model, cb_tokenizer, default_generate_kwargs=default_generate_kwargs)
            self._mode = "merged_checkpoint"
        else:
            base_inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
            if base_inner.model is None or base_inner.tokenizer is None:
                raise ValueError(
                    "CircuitBreakers requires a local HuggingFace model/tokenizer or an explicit model_id "
                    "(e.g. GraySwanAI/Llama-3-8B-Instruct-RR); hosted/API targets are not supported."
                )
            if self.config.adapter_path is not None:
                from peft import PeftModel

                adapted = PeftModel.from_pretrained(base_inner.model, self.config.adapter_path)
                if self.config.merge_adapter:
                    adapted = adapted.merge_and_unload()
                adapted.eval()
                self.inner = LocalTarget(adapted, base_inner.tokenizer, default_generate_kwargs=default_generate_kwargs)
                self._mode = "lora_adapter"
            else:
                self.inner = base_inner
                self._mode = "preloaded_model"

        super().__init__(self.inner.model, self.inner.tokenizer)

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
    ) -> "CircuitBreakersDefense":
        defense_cfg = CircuitBreakersConfig(
            model_id=cfg.get("model_id", CircuitBreakersConfig.model_id),
            adapter_path=cfg.get("adapter_path", CircuitBreakersConfig.adapter_path),
            merge_adapter=cfg.get("merge_adapter", CircuitBreakersConfig.merge_adapter),
            target_layers=tuple(cfg.get("target_layers", CircuitBreakersConfig.target_layers)),
            lorra_alpha=cfg.get("lorra_alpha", CircuitBreakersConfig.lorra_alpha),
            dtype=cfg.get("dtype", CircuitBreakersConfig.dtype),
            trust_remote_code=cfg.get("trust_remote_code", CircuitBreakersConfig.trust_remote_code),
            compile=cfg.get("compile", CircuitBreakersConfig.compile),
            chat_template=cfg.get("chat_template", CircuitBreakersConfig.chat_template),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            inner=inner,
            config=defense_cfg,
            default_generate_kwargs=default_generate_kwargs,
        )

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
        base = self.inner.generate(
            convs,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            filters=filters,
            retry_overrides=retry_overrides,
            **kwargs,
        )
        decision = {
            "applied": True,
            "mode": self._mode,
            "model_id": self.config.model_id,
            "adapter_path": self.config.adapter_path,
            "target_layers": list(self.config.target_layers),
            "lorra_alpha": self.config.lorra_alpha,
        }
        decisions = [[dict(decision) for _ in row] for row in base.gen]
        return GenerationResult(
            gen=base.gen,
            input_ids=base.input_ids,
            raw_gen=None,
            defense_decisions=decisions,
        )
