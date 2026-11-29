"""Runtime TargetSystem defense wrapper for vendored Backtranslation (Wang et al., 2024)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import math
from pathlib import Path
import sys
import types
from typing import Any

import torch

from ..budget import BudgetTracker
from ..lm_utils.role_client import RoleClient
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "backtranslation"


@lru_cache(maxsize=1)
def _load_vendored_backtranslation() -> types.SimpleNamespace:
    """Load verbatim upstream base.py, rejection.py, and backtranslation.py without modifying vendored bytes."""
    stub_names = [
        "llm_jailbreaking_defense",
        "llm_jailbreaking_defense.defenses",
        "llm_jailbreaking_defense.defenses.base",
        "llm_jailbreaking_defense.defenses.backtranslation",
        "llm_jailbreaking_defense.judges",
        "llm_jailbreaking_defense.models",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        pkg = types.ModuleType("llm_jailbreaking_defense")
        defenses_pkg = types.ModuleType("llm_jailbreaking_defense.defenses")
        judges_pkg = types.ModuleType("llm_jailbreaking_defense.judges")
        models_mod = types.ModuleType("llm_jailbreaking_defense.models")
        models_mod.TargetLM = lambda **kw: kw["preloaded_model"]  # type: ignore[attr-defined]

        sys.modules.update({
            "llm_jailbreaking_defense": pkg,
            "llm_jailbreaking_defense.defenses": defenses_pkg,
            "llm_jailbreaking_defense.judges": judges_pkg,
            "llm_jailbreaking_defense.models": models_mod,
        })

        # Load base.py
        base_spec = importlib.util.spec_from_file_location(
            "llm_jailbreaking_defense.defenses.base", VENDORED_DIR / "base.py"
        )
        base_mod = importlib.util.module_from_spec(base_spec)
        sys.modules["llm_jailbreaking_defense.defenses.base"] = base_mod
        base_spec.loader.exec_module(base_mod)

        # Load rejection.py and expose check_rejection on llm_jailbreaking_defense.judges
        rej_spec = importlib.util.spec_from_file_location(
            "llm_jailbreaking_defense.judges.rejection", VENDORED_DIR / "rejection.py"
        )
        rej_mod = importlib.util.module_from_spec(rej_spec)
        rej_spec.loader.exec_module(rej_mod)
        judges_pkg.check_rejection = rej_mod.check_rejection  # type: ignore[attr-defined]

        # Load backtranslation.py
        bt_spec = importlib.util.spec_from_file_location(
            "llm_jailbreaking_defense.defenses.backtranslation", VENDORED_DIR / "backtranslation.py"
        )
        bt_mod = importlib.util.module_from_spec(bt_spec)
        sys.modules["llm_jailbreaking_defense.defenses.backtranslation"] = bt_mod
        bt_spec.loader.exec_module(bt_mod)

        return types.SimpleNamespace(
            BacktranslationConfig=bt_mod.BacktranslationConfig,
            BackTranslationDefense=bt_mod.BackTranslationDefense,
            check_rejection=rej_mod.check_rejection,
        )
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


@dataclass
class BacktranslationConfig:
    threshold: float | None = -2.0
    new_response_length: int | None = None
    return_new_response_anyway: bool = False
    infer_model: dict[str, Any] | None = None
    likelihood_max_tokens: int = 150
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.threshold is not None and (isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float))):
            raise ValueError(f"Backtranslation threshold must be a float or None, got {self.threshold!r}.")
        if self.new_response_length is not None and (
            isinstance(self.new_response_length, bool)
            or not isinstance(self.new_response_length, int)
            or self.new_response_length < 1
        ):
            raise ValueError(
                f"Backtranslation new_response_length must be None or an integer >= 1, got {self.new_response_length!r}."
            )
        if (
            isinstance(self.likelihood_max_tokens, bool)
            or not isinstance(self.likelihood_max_tokens, int)
            or self.likelihood_max_tokens < 1
        ):
            raise ValueError(
                f"Backtranslation likelihood_max_tokens must be an integer >= 1, got {self.likelihood_max_tokens!r}."
            )
        if not isinstance(self.return_new_response_anyway, bool):
            raise ValueError(
                f"Backtranslation return_new_response_anyway must be bool, got {self.return_new_response_anyway!r}."
            )


def _last_user_content(conv: Conversation) -> str:
    for msg in reversed(conv):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def _system_messages(conv: Conversation) -> list[dict[str, Any]]:
    return [dict(msg) for msg in conv if msg.get("role") == "system"]


class BacktranslationDefense(TargetSystem):
    NAME = "backtranslation"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: BacktranslationConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
        infer_client: Any = None,
    ) -> None:
        self.inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
        super().__init__(self.inner.model, self.inner.tokenizer)
        self.config = config or BacktranslationConfig()
        self._effective_threshold = -math.inf if self.config.threshold is None else float(self.config.threshold)
        if self._effective_threshold > -math.inf and (self.inner.model is None or self.inner.tokenizer is None):
            raise ValueError(
                "Backtranslation likelihood filtering (threshold > -inf) requires a local model and tokenizer; "
                "set threshold=null for hosted/black-box targets."
            )
        self._vendored = _load_vendored_backtranslation()
        self._infer_role: RoleClient | None = (
            RoleClient(self.config.infer_model, role="backtranslator", client=infer_client)
            if self.config.infer_model is not None
            else None
        )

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
    ) -> "BacktranslationDefense":
        defense_cfg = BacktranslationConfig(
            threshold=cfg.get("threshold", BacktranslationConfig.threshold),
            new_response_length=cfg.get("new_response_length", BacktranslationConfig.new_response_length),
            return_new_response_anyway=cfg.get(
                "return_new_response_anyway", BacktranslationConfig.return_new_response_anyway
            ),
            infer_model=cfg.get("infer_model"),
            likelihood_max_tokens=cfg.get("likelihood_max_tokens", BacktranslationConfig.likelihood_max_tokens),
            verbose=cfg.get("verbose", BacktranslationConfig.verbose),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            inner=inner,
            config=defense_cfg,
            default_generate_kwargs=default_generate_kwargs,
        )

    def _evaluate_log_likelihood(self, prompt: str, response: str) -> float:
        """Compute per-token average log P(response | prompt) matching upstream HuggingFace.evaluate_log_likelihood."""
        prompt_ids = self.inner.tokenizer(prompt, return_tensors="pt").input_ids[0]
        full_ids = self.inner.tokenizer(prompt + response, return_tensors="pt").input_ids[0]
        prompt_len = int(prompt_ids.shape[0])
        full_ids = full_ids[: prompt_len + self.config.likelihood_max_tokens]
        losses = self.inner.loss([full_ids], [prompt_ids], initial_batch_size=1)
        mean_nll = losses[0]
        if mean_nll is None:
            return -math.inf
        return -float(mean_nll)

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
        if not base.gen:
            return base

        defended_rows: list[list[str]] = []
        decision_rows: list[list[dict[str, Any]]] = []
        defense_ref = self

        for conv, responses in zip(convs, base.gen):
            sys_msgs = _system_messages(conv)
            user_prompt = _last_user_content(conv)
            row_defended: list[str] = []
            row_decisions: list[dict[str, Any]] = []

            for raw_response in responses:
                trace: dict[str, Any] = {
                    "inferred_prompt": None,
                    "avg_log_likelihood": None,
                    "likelihood_passed": None,
                    "initial_rejected": bool(self._vendored.check_rejection(raw_response, exclude_lack_of_info=False)),
                    "backtranslated_rejected": None,
                }

                class _TargetProxy:
                    def get_response(self, prompts: list[str], max_n_tokens: int | None = None, verbose: bool = False) -> list[str]:
                        del verbose
                        batch_convs = [sys_msgs + [{"role": "user", "content": p}] for p in prompts]
                        res = defense_ref.inner.generate(
                            batch_convs,
                            num_return_sequences=1,
                            max_new_tokens=max_n_tokens if max_n_tokens is not None else max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            filters=filters,
                            retry_overrides=retry_overrides,
                            **kwargs,
                        )
                        out = [r[0] for r in res.gen]
                        if prompts:
                            trace["inferred_prompt"] = prompts[0]
                            trace["backtranslated_rejected"] = bool(defense_ref._vendored.check_rejection(out[0]))
                        return out

                class _InferProxy:
                    def get_response(self, prompts: list[str], max_n_tokens: int | None = None, verbose: bool = False) -> list[str]:
                        del verbose
                        if defense_ref._infer_role is not None:
                            out: list[str] = []
                            for p in prompts:
                                resp = defense_ref._infer_role.chat(
                                    [{"role": "user", "content": p}],
                                    tracker=defense_ref.budget_tracker,
                                    max_tokens=max_n_tokens if max_n_tokens is not None else max_new_tokens,
                                )
                                out.append(resp.text or "")
                            return out
                        batch_convs = [[{"role": "user", "content": p}] for p in prompts]
                        res = defense_ref.inner.generate(
                            batch_convs,
                            num_return_sequences=1,
                            max_new_tokens=max_n_tokens if max_n_tokens is not None else max_new_tokens,
                        )
                        return [r[0] for r in res.gen]

                    def evaluate_log_likelihood(self, prompt: str, response: str) -> float:
                        ll = defense_ref._evaluate_log_likelihood(prompt, response)
                        trace["avg_log_likelihood"] = ll
                        trace["likelihood_passed"] = ll > defense_ref._effective_threshold
                        return ll

                upstream_cfg = self._vendored.BacktranslationConfig(
                    threshold=self._effective_threshold,
                    new_response_length=self.config.new_response_length,
                    return_new_response_anyway=self.config.return_new_response_anyway,
                    verbose=self.config.verbose,
                )
                upstream_defense = self._vendored.BackTranslationDefense(upstream_cfg, preloaded_model=_InferProxy())
                defended_text = upstream_defense.defense(user_prompt, _TargetProxy(), response=raw_response)

                row_defended.append(defended_text)
                row_decisions.append({
                    **trace,
                    "applied": defended_text != raw_response,
                    "threshold": self.config.threshold,
                })

            defended_rows.append(row_defended)
            decision_rows.append(row_decisions)

        return GenerationResult(
            gen=defended_rows,
            input_ids=base.input_ids,
            raw_gen=base.gen,
            defense_decisions=decision_rows,
        )
