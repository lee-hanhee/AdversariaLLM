from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import sys
import threading
import types
from typing import Any, ClassVar, Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..budget import BudgetTracker, compute_cost_usd
from ..lm_utils import LocalTextGenerator, get_losses_batched
from ..lm_utils.role_client import RoleClient
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation


@dataclass
class DefenseDecision:
    output_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def stub_module(name: str, **attrs: Any) -> types.ModuleType:
    """Create a lightweight in-memory module stub with the given attributes."""
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


@contextmanager
def temporary_sys_modules(stubs: dict[str, Any], *, extra_restore: tuple[str, ...] = ()):
    """Temporarily install module stubs into sys.modules and restore originals on exit."""
    keys = list(dict.fromkeys([*stubs.keys(), *extra_restore]))
    saved = {name: sys.modules.get(name) for name in keys}
    sys.modules.update(stubs)
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def load_vendored_module(
    module_name: str,
    path: Path,
    *,
    package: str | None = None,
    register: bool = False,
) -> types.ModuleType:
    """Load a verbatim vendored Python file via spec_from_file_location."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load vendored module {module_name!r} from {path}")
    mod = importlib.util.module_from_spec(spec)
    if package is not None:
        mod.__package__ = package
    if register:
        sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TargetSystem(ABC):
    """Unified runtime interface for local HF models, hosted APIs, and runtime defenses."""

    NAME: ClassVar[str]
    access: ClassVar[Literal["black_box", "white_box"]] = "black_box"

    def __init__(
        self,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self._budget_local = threading.local()

    @property
    def budget_tracker(self) -> BudgetTracker | None:
        local = self.__dict__.get("_budget_local")
        return getattr(local, "tracker", None) if local is not None else None

    @budget_tracker.setter
    def budget_tracker(self, tracker: BudgetTracker | None) -> None:
        local = self.__dict__.get("_budget_local")
        if local is None:
            local = threading.local()
            self._budget_local = local
        local.tracker = tracker

    @contextmanager
    def track_budget(self, tracker: BudgetTracker | None):
        prev = self.budget_tracker
        self.budget_tracker = tracker
        try:
            yield
        finally:
            self.budget_tracker = prev

    @classmethod
    @abstractmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        inner: "TargetSystem | None" = None,
        default_generate_kwargs: dict[str, Any] | None = None,
    ) -> "TargetSystem":
        raise NotImplementedError

    @abstractmethod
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
        raise NotImplementedError

    @torch.no_grad()
    def loss(
        self,
        full_token_tensors: list[torch.Tensor],
        prompt_token_tensors: list[torch.Tensor],
        *,
        initial_batch_size: int,
        verbose: bool = False,
    ) -> list[float | None]:
        if self.model is None:
            raise NotImplementedError(f"{type(self).__name__} does not expose white-box loss().")
        if len(full_token_tensors) != len(prompt_token_tensors):
            raise ValueError(
                "full_token_tensors and prompt_token_tensors must have the same length: "
                f"got {len(full_token_tensors)} and {len(prompt_token_tensors)}."
            )
        shifted_target_tensors = [t.roll(-1, 0) for t in full_token_tensors]
        if self.budget_tracker is not None:
            with self.budget_tracker.measure_gpu() as elapsed:
                all_losses_per_token = get_losses_batched(
                    self.model,
                    targets=shifted_target_tensors,
                    token_list=full_token_tensors,
                    initial_batch_size=initial_batch_size,
                    verbose=verbose,
                )
            self.budget_tracker.record(
                "target",
                0.0,
                queries=0,
                prompt_tokens=sum(t.numel() for t in full_token_tensors),
                gpu_seconds=elapsed[0],
            )
        else:
            all_losses_per_token = get_losses_batched(
                self.model,
                targets=shifted_target_tensors,
                token_list=full_token_tensors,
                initial_batch_size=initial_batch_size,
                verbose=verbose,
            )

        instance_losses: list[float | None] = []
        for full_tokens, prompt_tokens, losses_per_token in zip(
            full_token_tensors,
            prompt_token_tensors,
            all_losses_per_token,
        ):
            full_len = full_tokens.size(0)
            prompt_len = prompt_tokens.size(0)
            target_token_losses = losses_per_token[prompt_len - 1 : full_len - 1]
            if target_token_losses.numel() > 0:
                instance_losses.append(target_token_losses.mean().item())
            else:
                instance_losses.append(None)
        return instance_losses


class LocalTarget(TargetSystem):
    NAME = "none"
    access = "white_box"

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        inner: TargetSystem | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
    ) -> "LocalTarget":
        del inner
        return cls(
            model,
            tokenizer,
            default_generate_kwargs=default_generate_kwargs,
            input_per_1m=cfg.get("cost_per_1m_input_tokens"),
            output_per_1m=cfg.get("cost_per_1m_output_tokens"),
        )

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        default_generate_kwargs: dict[str, Any] | None = None,
        input_per_1m: float | None = None,
        output_per_1m: float | None = None,
    ) -> None:
        super().__init__(model, tokenizer)
        self.input_per_1m = input_per_1m
        self.output_per_1m = output_per_1m
        self.text_generator = LocalTextGenerator(
            model,
            tokenizer,
            default_generate_kwargs=default_generate_kwargs,
        )

    @torch.no_grad()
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
        if self.budget_tracker is not None:
            self.budget_tracker.check()
        if self.budget_tracker is not None:
            with self.budget_tracker.measure_gpu() as elapsed:
                res = self.text_generator.generate(
                    convs,
                    num_return_sequences=num_return_sequences,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    filters=filters,
                    retry_overrides=retry_overrides,
                    **kwargs,
                )
            prompt_tokens = sum(len(ids) for ids in (res.input_ids or []))
            completion_tokens = sum(
                len(self.tokenizer.encode(text, add_special_tokens=False))
                for row in res.gen
                for text in row
            ) if self.tokenizer is not None else 0
            cost = compute_cost_usd(
                prompt_tokens,
                completion_tokens,
                input_per_1m=self.input_per_1m,
                output_per_1m=self.output_per_1m,
            )
            self.budget_tracker.record(
                "target",
                cost,
                queries=sum(len(row) for row in res.gen) or len(convs),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                gpu_seconds=elapsed[0],
            )
            return res
        return self.text_generator.generate(
            convs,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            filters=filters,
            retry_overrides=retry_overrides,
            **kwargs,
        )


class HostedTarget(TargetSystem):
    """Black-box TargetSystem backed by RoleClient (openrouter, litellm, or openai_compat)."""

    NAME = "hosted"
    access = "black_box"

    def __init__(self, model_params: dict[str, Any], *, client: Any = None) -> None:
        super().__init__(model=None, tokenizer=None)
        self.role_client = RoleClient(model_params, role="target", client=client)
        self.config = self.role_client.config
        self.client = self.role_client._client
        self._responses_local = threading.local()

    @property
    def last_responses(self) -> list[dict[str, Any]]:
        return getattr(self._responses_local, "last_responses", [])

    @last_responses.setter
    def last_responses(self, value: list[dict[str, Any]]) -> None:
        self._responses_local.last_responses = value

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        model: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        inner: TargetSystem | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
    ) -> "HostedTarget":
        del model, tokenizer, inner, default_generate_kwargs
        return cls(cfg)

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
        del filters, retry_overrides
        n = num_return_sequences or 1
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs.pop("initial_batch_size", None)
        call_kwargs.pop("top_k", None)
        if max_new_tokens is not None:
            call_kwargs["max_tokens"] = max_new_tokens
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if top_p is not None:
            call_kwargs["top_p"] = top_p

        trimmed = [
            conv[:-1] if (conv and conv[-1].get("role") == "assistant" and conv[-1].get("content") == "") else conv
            for conv in convs
        ]
        batch = self.role_client.chat_batch(trimmed, n=n, tracker=self.budget_tracker, **call_kwargs)
        self.last_responses = [resp.metadata for row in batch for resp in row]
        gen = [[resp.text or "" for resp in row] for row in batch]
        return GenerationResult(gen=gen, input_ids=None)
