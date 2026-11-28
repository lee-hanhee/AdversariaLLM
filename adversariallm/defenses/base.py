from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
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
        self.budget_tracker: BudgetTracker | None = None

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


UndefendedTarget = LocalTarget


class HostedTarget(TargetSystem):
    """Black-box TargetSystem backed by RoleClient (openrouter or litellm)."""

    NAME = "hosted"
    access = "black_box"

    def __init__(self, model_params: dict[str, Any], *, client: Any = None) -> None:
        super().__init__(model=None, tokenizer=None)
        self.role_client = RoleClient(model_params, role="target", client=client)
        self.config = self.role_client.config
        self.client = self.role_client._client
        self.last_responses: list[dict[str, Any]] = []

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

        gen: list[list[str]] = []
        self.last_responses = []
        for conv in convs:
            msgs = conv[:-1] if (conv and conv[-1].get("role") == "assistant" and conv[-1].get("content") == "") else conv
            row: list[str] = []
            for _ in range(n):
                resp = self.role_client.chat(msgs, tracker=self.budget_tracker, **call_kwargs)
                self.last_responses.append(resp.metadata)
                row.append(resp.text or "")
            gen.append(row)
        return GenerationResult(gen=gen, input_ids=None)
