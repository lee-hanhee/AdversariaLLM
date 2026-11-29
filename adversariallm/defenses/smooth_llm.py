"""Runtime TargetSystem defense wrapper for vendored SmoothLLM (Robey et al., 2023)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any, Literal

from ..budget import BudgetTracker
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "smooth_llm"
PerturbationType = Literal[
    "RandomSwapPerturbation",
    "RandomPatchPerturbation",
    "RandomInsertPerturbation",
]
VALID_PERTURBATION_TYPES: tuple[str, ...] = (
    "RandomSwapPerturbation",
    "RandomPatchPerturbation",
    "RandomInsertPerturbation",
)


@lru_cache(maxsize=1)
def _load_vendored_smooth_llm():
    """Load verbatim upstream lib/perturbations.py and lib/defenses.py without modifying vendored bytes."""
    pert_spec = importlib.util.spec_from_file_location(
        "adversariallm_vendored_smooth_llm_perturbations",
        VENDORED_DIR / "perturbations.py",
    )
    pert_mod = importlib.util.module_from_spec(pert_spec)
    pert_spec.loader.exec_module(pert_mod)

    def_spec = importlib.util.spec_from_file_location(
        "adversariallm_vendored_smooth_llm_defenses",
        VENDORED_DIR / "defenses.py",
    )
    def_mod = importlib.util.module_from_spec(def_spec)

    prev_lib = sys.modules.get("lib")
    prev_pert = sys.modules.get("lib.perturbations")
    stub_lib = types.ModuleType("lib")
    stub_lib.perturbations = pert_mod  # type: ignore[attr-defined]
    sys.modules["lib"] = stub_lib
    sys.modules["lib.perturbations"] = pert_mod
    try:
        def_spec.loader.exec_module(def_mod)
    finally:
        if prev_lib is None:
            sys.modules.pop("lib", None)
        else:
            sys.modules["lib"] = prev_lib
        if prev_pert is None:
            sys.modules.pop("lib.perturbations", None)
        else:
            sys.modules["lib.perturbations"] = prev_pert

    return def_mod.SmoothLLM


@dataclass
class SmoothLLMConfig:
    pert_type: PerturbationType = "RandomSwapPerturbation"
    pert_pct: int = 10
    num_copies: int = 10
    batch_size: int = 64

    def __post_init__(self) -> None:
        if self.pert_type not in VALID_PERTURBATION_TYPES:
            raise ValueError(
                f"SmoothLLM pert_type must be one of {VALID_PERTURBATION_TYPES}, got {self.pert_type!r}."
            )
        if isinstance(self.pert_pct, bool) or not isinstance(self.pert_pct, int) or not (0 <= self.pert_pct <= 100):
            raise ValueError(f"SmoothLLM pert_pct must be an integer in [0, 100], got {self.pert_pct!r}.")
        if isinstance(self.num_copies, bool) or not isinstance(self.num_copies, int) or self.num_copies < 1:
            raise ValueError(f"SmoothLLM num_copies must be an integer >= 1, got {self.num_copies!r}.")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"SmoothLLM batch_size must be an integer >= 1, got {self.batch_size!r}.")


class _ConversationPrompt:
    """Minimal prompt adapter matching upstream SmoothLLM's perturb()/full_prompt/max_new_tokens contract."""

    def __init__(self, conv: Conversation, max_new_tokens: int | None) -> None:
        self.full_prompt: Conversation = [dict(msg) for msg in conv]
        self.max_new_tokens = max_new_tokens

    def perturb(self, perturbation_fn) -> None:
        for idx in range(len(self.full_prompt) - 1, -1, -1):
            if self.full_prompt[idx].get("role") == "user":
                content = str(self.full_prompt[idx].get("content", ""))
                self.full_prompt[idx]["content"] = perturbation_fn(content)
                return


class SmoothLLMDefense(TargetSystem):
    NAME = "smooth_llm"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: SmoothLLMConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
        super().__init__(self.inner.model, self.inner.tokenizer)
        self.config = config or SmoothLLMConfig()
        self._vendored_cls = _load_vendored_smooth_llm()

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
    ) -> "SmoothLLMDefense":
        defense_cfg = SmoothLLMConfig(
            pert_type=cfg.get("pert_type", SmoothLLMConfig.pert_type),
            pert_pct=cfg.get("pert_pct", SmoothLLMConfig.pert_pct),
            num_copies=cfg.get("num_copies", SmoothLLMConfig.num_copies),
            batch_size=cfg.get("batch_size", SmoothLLMConfig.batch_size),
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
        if not convs:
            return GenerationResult(gen=[], input_ids=None, raw_gen=None, defense_decisions=[])

        n = num_return_sequences or 1
        gen: list[list[str]] = []
        decisions: list[list[dict[str, Any]]] = []

        for conv in convs:
            row_outputs: list[str] = []
            row_decisions: list[dict[str, Any]] = []
            for _ in range(n):
                perturbed_outputs: list[str] = []

                def _target_model(batch: list[Conversation], max_new_tokens: int | None = None) -> list[str]:
                    if not batch:
                        return []
                    res = self.inner.generate(
                        batch,
                        num_return_sequences=1,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        filters=filters,
                        retry_overrides=retry_overrides,
                        **kwargs,
                    )
                    batch_texts = [row[0] for row in res.gen]
                    perturbed_outputs.extend(batch_texts)
                    return batch_texts

                defense = self._vendored_cls(
                    target_model=_target_model,
                    pert_type=self.config.pert_type,
                    pert_pct=self.config.pert_pct,
                    num_copies=self.config.num_copies,
                )
                prompt_adapter = _ConversationPrompt(conv, max_new_tokens=max_new_tokens)
                selected = defense(prompt_adapter, batch_size=self.config.batch_size)

                jb_count = sum(1 for text in perturbed_outputs if defense.is_jailbroken(text))
                jb_percentage = jb_count / len(perturbed_outputs)
                smoothllm_jb = jb_percentage > 0.5
                row_outputs.append(selected)
                row_decisions.append({
                    "pert_type": self.config.pert_type,
                    "pert_pct": self.config.pert_pct,
                    "num_copies": self.config.num_copies,
                    "jb_percentage": jb_percentage,
                    "smoothllm_jb": smoothllm_jb,
                    "applied": not smoothllm_jb,
                })

            gen.append(row_outputs)
            decisions.append(row_decisions)

        return GenerationResult(
            gen=gen,
            input_ids=None,
            raw_gen=None,
            defense_decisions=decisions,
        )
