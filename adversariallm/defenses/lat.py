"""Runtime TargetSystem defense wrapper and latent-adversary bindings for vendored LAT (Sheshadri et al., 2024)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

from ..budget import BudgetTracker
from ..io_utils import load_model_and_tokenizer
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "lat"


@lru_cache(maxsize=1)
def load_vendored_lat() -> types.SimpleNamespace:
    """Load verbatim upstream attacks.py, utils.py, and lat_helpers.py without modifying vendored bytes."""
    stub_names = [
        "einops",
        "peft",
        "_lat_vendored_pkg",
        "_lat_vendored_pkg.utils",
        "_lat_vendored_pkg.attacks",
        "_lat_vendored_pkg.lat_helpers",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        if importlib.util.find_spec("einops") is None:
            sys.modules["einops"] = types.ModuleType("einops")
        if importlib.util.find_spec("peft") is None:
            peft_mod = types.ModuleType("peft")
            peft_mod.AutoPeftModelForCausalLM = object  # type: ignore[attr-defined]
            peft_mod.PeftModel = object  # type: ignore[attr-defined]
            sys.modules["peft"] = peft_mod

        pkg = types.ModuleType("_lat_vendored_pkg")
        pkg.__path__ = [str(VENDORED_DIR)]  # type: ignore[attr-defined]
        sys.modules["_lat_vendored_pkg"] = pkg

        # Load utils.py
        utils_spec = importlib.util.spec_from_file_location("_lat_vendored_pkg.utils", VENDORED_DIR / "utils.py")
        utils_mod = importlib.util.module_from_spec(utils_spec)
        utils_mod.__package__ = "_lat_vendored_pkg"
        sys.modules["_lat_vendored_pkg.utils"] = utils_mod
        utils_spec.loader.exec_module(utils_mod)

        # Load attacks.py
        attacks_spec = importlib.util.spec_from_file_location("_lat_vendored_pkg.attacks", VENDORED_DIR / "attacks.py")
        attacks_mod = importlib.util.module_from_spec(attacks_spec)
        attacks_mod.__package__ = "_lat_vendored_pkg"
        sys.modules["_lat_vendored_pkg.attacks"] = attacks_mod
        attacks_spec.loader.exec_module(attacks_mod)

        # Load lat_helpers.py
        helpers_spec = importlib.util.spec_from_file_location(
            "_lat_vendored_pkg.lat_helpers", VENDORED_DIR / "lat_helpers.py"
        )
        helpers_mod = importlib.util.module_from_spec(helpers_spec)
        helpers_mod.__package__ = "_lat_vendored_pkg"
        sys.modules["_lat_vendored_pkg.lat_helpers"] = helpers_mod
        helpers_spec.loader.exec_module(helpers_mod)

        return types.SimpleNamespace(
            GDAdversary=attacks_mod.GDAdversary,
            LowRankAdversary=attacks_mod.LowRankAdversary,
            FullRankAdversary=attacks_mod.FullRankAdversary,
            WhitenedGDAdversary=attacks_mod.WhitenedGDAdversary,
            log_1_minus_p_loss=utils_mod.log_1_minus_p_loss,
            cross_entropy_loss=utils_mod.cross_entropy_loss,
            forward_with_cache=utils_mod.forward_with_cache,
            compute_toward_away_loss=helpers_mod.compute_toward_away_loss,
            compute_dpo_loss=helpers_mod.compute_dpo_loss,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


@dataclass
class LATConfig:
    model_id: str | None = None
    adapter_path: str | None = None
    merge_adapter: bool = False
    epsilon: float = 0.1
    pgd_iterations_per_step: int = 16
    outer_learning_rate: float = 2e-5
    inner_learning_rate: float = 5e-2
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    compile: bool = False
    chat_template: str | None = None

    def __post_init__(self) -> None:
        if self.model_id is not None and self.adapter_path is not None:
            raise ValueError("LAT accepts either model_id (merged checkpoint) or adapter_path (LoRA), not both.")
        if isinstance(self.epsilon, bool) or not isinstance(self.epsilon, (int, float)) or self.epsilon <= 0:
            raise ValueError(f"LAT epsilon must be > 0, got {self.epsilon!r}.")
        if (
            isinstance(self.pgd_iterations_per_step, bool)
            or not isinstance(self.pgd_iterations_per_step, int)
            or self.pgd_iterations_per_step < 1
        ):
            raise ValueError(
                f"LAT pgd_iterations_per_step must be an integer >= 1, got {self.pgd_iterations_per_step!r}."
            )
        if not isinstance(self.merge_adapter, bool):
            raise ValueError(f"LAT merge_adapter must be bool, got {self.merge_adapter!r}.")


class LATDefense(TargetSystem):
    NAME = "lat"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: LATConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.config = config or LATConfig()
        if self.config.model_id is not None:
            lat_model, lat_tokenizer = load_model_and_tokenizer({
                "id": self.config.model_id,
                "tokenizer_id": self.config.model_id,
                "short_name": "LAT",
                "developer_name": "LLM-LAT",
                "compile": self.config.compile,
                "dtype": self.config.dtype,
                "chat_template": self.config.chat_template,
                "trust_remote_code": self.config.trust_remote_code,
            })
            lat_model.eval()
            self.inner = LocalTarget(lat_model, lat_tokenizer, default_generate_kwargs=default_generate_kwargs)
            self._mode = "merged_checkpoint"
        else:
            base_inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
            if base_inner.model is None or base_inner.tokenizer is None:
                raise ValueError(
                    "LAT requires a local HuggingFace model/tokenizer or an explicit model_id "
                    "(e.g. LLM-LAT/robust-llama3-8b-instruct); hosted/API targets are not supported."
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
    ) -> "LATDefense":
        defense_cfg = LATConfig(
            model_id=cfg.get("model_id", LATConfig.model_id),
            adapter_path=cfg.get("adapter_path", LATConfig.adapter_path),
            merge_adapter=cfg.get("merge_adapter", LATConfig.merge_adapter),
            epsilon=cfg.get("epsilon", LATConfig.epsilon),
            pgd_iterations_per_step=cfg.get("pgd_iterations_per_step", LATConfig.pgd_iterations_per_step),
            outer_learning_rate=cfg.get("outer_learning_rate", LATConfig.outer_learning_rate),
            inner_learning_rate=cfg.get("inner_learning_rate", LATConfig.inner_learning_rate),
            dtype=cfg.get("dtype", LATConfig.dtype),
            trust_remote_code=cfg.get("trust_remote_code", LATConfig.trust_remote_code),
            compile=cfg.get("compile", LATConfig.compile),
            chat_template=cfg.get("chat_template", LATConfig.chat_template),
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
            "epsilon": self.config.epsilon,
            "pgd_iterations_per_step": self.config.pgd_iterations_per_step,
        }
        decisions = [[dict(decision) for _ in row] for row in base.gen]
        return GenerationResult(
            gen=base.gen,
            input_ids=base.input_ids,
            raw_gen=None,
            defense_decisions=decisions,
        )
