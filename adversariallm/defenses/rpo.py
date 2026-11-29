"""Runtime TargetSystem defense wrapper for vendored RPO (Zhou et al., 2024)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Literal

from ..budget import BudgetTracker
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "rpo"
SuffixProfile = Literal["starling_7b", "llama2_7b_chat"]
VALID_SUFFIX_PROFILES: tuple[str, ...] = ("starling_7b", "llama2_7b_chat")


@lru_cache(maxsize=1)
def load_published_rpo_artifacts() -> tuple[dict[str, str], str]:
    """Extract the official published RPO suffixes and manual defense prefix from vendored upstream files."""
    readme = (VENDORED_DIR / "README.md").read_text()
    blocks = re.findall(r"(Starling-7B|Llama2-7B-Chat)\s*\n```\n(.*?)\n```", readme, re.S)
    suffixes = {
        "starling_7b": next(text for label, text in blocks if label == "Starling-7B"),
        "llama2_7b_chat": next(text for label, text in blocks if label == "Llama2-7B-Chat"),
    }

    tree = ast.parse((VENDORED_DIR / "test_defaults.py").read_bytes())
    manual_defense = ""
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "manual_defense" for t in node.targets)
        ):
            manual_defense = str(ast.literal_eval(node.value))
            break
    if not manual_defense:
        raise ValueError("Could not extract manual_defense from vendored rpo/test_defaults.py.")
    return suffixes, manual_defense


@dataclass
class RPOConfig:
    suffix_profile: SuffixProfile = "starling_7b"
    suffix: str | None = None
    use_manual_defense: bool = False
    separator: str = " "

    def __post_init__(self) -> None:
        if self.suffix_profile not in VALID_SUFFIX_PROFILES:
            raise ValueError(
                f"RPO suffix_profile must be one of {VALID_SUFFIX_PROFILES}, got {self.suffix_profile!r}."
            )
        if self.suffix is not None and (not isinstance(self.suffix, str) or not self.suffix):
            raise ValueError("RPO suffix must be None or a non-empty string.")
        if not isinstance(self.use_manual_defense, bool):
            raise ValueError(f"RPO use_manual_defense must be bool, got {self.use_manual_defense!r}.")
        if not isinstance(self.separator, str):
            raise ValueError(f"RPO separator must be str, got {self.separator!r}.")


class RPODefense(TargetSystem):
    NAME = "rpo"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: RPOConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
        super().__init__(self.inner.model, self.inner.tokenizer)
        self.config = config or RPOConfig()
        suffixes, manual_defense = load_published_rpo_artifacts()
        self.effective_suffix = self.config.suffix if self.config.suffix is not None else suffixes[self.config.suffix_profile]
        self.manual_defense_prefix = manual_defense if self.config.use_manual_defense else ""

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
    ) -> "RPODefense":
        defense_cfg = RPOConfig(
            suffix_profile=cfg.get("suffix_profile", RPOConfig.suffix_profile),
            suffix=cfg.get("suffix", RPOConfig.suffix),
            use_manual_defense=cfg.get("use_manual_defense", RPOConfig.use_manual_defense),
            separator=cfg.get("separator", RPOConfig.separator),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            inner=inner,
            config=defense_cfg,
            default_generate_kwargs=default_generate_kwargs,
        )

    def _apply_rpo(self, conv: Conversation) -> Conversation:
        cloned: Conversation = [dict(msg) for msg in conv]
        for idx in range(len(cloned) - 1, -1, -1):
            if cloned[idx].get("role") == "user":
                content = str(cloned[idx].get("content", ""))
                cloned[idx]["content"] = f"{self.manual_defense_prefix}{content}{self.config.separator}{self.effective_suffix}"
                break
        return cloned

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

        defended_convs = [self._apply_rpo(conv) for conv in convs]
        base = self.inner.generate(
            defended_convs,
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
            "suffix_profile": None if self.config.suffix is not None else self.config.suffix_profile,
            "suffix": self.effective_suffix,
            "use_manual_defense": self.config.use_manual_defense,
        }
        decisions = [[dict(decision) for _ in row] for row in base.gen]
        return GenerationResult(
            gen=base.gen,
            input_ids=base.input_ids,
            raw_gen=None,
            defense_decisions=decisions,
        )
