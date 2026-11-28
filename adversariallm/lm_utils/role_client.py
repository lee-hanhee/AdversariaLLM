"""Standardized LLM endpoint validation and client across openrouter, litellm, and local backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from omegaconf import OmegaConf
from openai import OpenAI

from ..budget import BudgetTracker, compute_cost_usd
from ..types import Conversation


VALID_BACKENDS = ("local", "openrouter", "litellm")


def normalize_endpoint(cfg: Any) -> dict[str, Any]:
    """Convert DictConfig, dataclass, or mapping into a resolved plain endpoint dict."""
    if is_dataclass(cfg):
        data = asdict(cfg)
    elif OmegaConf.is_config(cfg):
        data = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    else:
        data = dict(cfg)
    data.setdefault("backend", "local")
    return data


def validate_endpoint(cfg: Any, role: str) -> dict[str, Any]:
    """Validate standardized {backend, id, provider?} endpoint config for target or auxiliary roles."""
    data = normalize_endpoint(cfg)
    backend = data["backend"]
    if backend not in VALID_BACKENDS:
        raise ValueError(f"{role} backend must be one of {VALID_BACKENDS}, got {backend!r}.")

    model_id = data.get("id")
    if not isinstance(model_id, str) or not model_id.strip() or model_id == "???":
        raise ValueError(f"{role} requires an explicit model id.")

    if backend in ("openrouter", "litellm"):
        provider = data.get("provider")
        if not isinstance(provider, str) or not provider.strip() or provider == "???":
            raise ValueError(f"{role} requires an explicit provider for backend={backend!r}.")
    if backend == "openrouter" and data.get("base_url"):
        raise ValueError("OpenRouter transport uses only https://openrouter.ai/api/v1.")
    return data


@dataclass
class ChatResponse:
    text: str | None
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_response: Any = None


@dataclass
class EmbeddingResponse:
    vectors: list[list[float]]
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_response: Any = None


def _extract_usage_dict(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "cost": getattr(usage, "cost", None),
    }


class RoleClient:
    """Unified chat & embeddings client for openrouter, litellm, and local backends with cost tracking."""

    def __init__(
        self,
        config: Any,
        *,
        role: str,
        client: Any = None,
        local_model: Any = None,
        local_tokenizer: Any = None,
    ) -> None:
        self.role = role
        self.config = validate_endpoint(config, role)
        self.backend: str = self.config["backend"]
        self.model_id: str = self.config["id"]
        self.provider: str | None = self.config.get("provider")
        self.input_per_1m: float | None = self.config.get("cost_per_1m_input_tokens")
        self.output_per_1m: float | None = self.config.get("cost_per_1m_output_tokens")

        self._client = client
        self._local_model = local_model
        self._local_tokenizer = local_tokenizer
        self._local_generator = None

        if self.backend == "openrouter" and self._client is None:
            load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is required for backend='openrouter'.")
            self._client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    @property
    def endpoint_label(self) -> str:
        if self.backend == "openrouter":
            return str(getattr(self._client, "base_url", "https://openrouter.ai/api/v1"))
        if self.backend == "litellm":
            return "litellm://router"
        return f"local://{self.model_id}"

    def _ensure_local_generator(self):
        if self._local_generator is None:
            from ..io_utils.model_loading import load_model_and_tokenizer
            from .text_generation import LocalTextGenerator

            if self._local_model is None or self._local_tokenizer is None:
                self._local_model, self._local_tokenizer = load_model_and_tokenizer(self.config)
            self._local_generator = LocalTextGenerator(self._local_model, self._local_tokenizer)
        return self._local_generator

    def _route_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        routed = dict(kwargs)
        if self.backend == "litellm":
            prefix = f"{self.provider}/"
            routed["model"] = self.model_id if self.model_id.startswith(prefix) else f"{prefix}{self.model_id}"
        elif self.backend == "openrouter":
            routed["model"] = self.model_id
            routed["extra_body"] = {
                "provider": {
                    "only": [self.provider],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                }
            }
        return routed

    def _compute_response_cost(self, response: Any, usage: dict[str, Any]) -> float:
        reported = usage.get("cost")
        if reported is None and self.backend == "litellm" and self._client is None:
            import litellm
            reported = litellm.completion_cost(completion_response=response)
        return compute_cost_usd(
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            input_per_1m=self.input_per_1m,
            output_per_1m=self.output_per_1m,
            reported_cost=reported,
        )

    def chat(
        self,
        messages: Conversation,
        *,
        tracker: BudgetTracker | None = None,
        max_retries: int | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        if tracker is not None:
            tracker.check()

        if self.backend == "local":
            gen = self._ensure_local_generator()
            local_kwargs: dict[str, Any] = {}
            if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
                local_kwargs["max_new_tokens"] = kwargs["max_tokens"]
            elif "max_new_tokens" in kwargs and kwargs["max_new_tokens"] is not None:
                local_kwargs["max_new_tokens"] = kwargs["max_new_tokens"]
            for key in ("temperature", "top_p", "top_k", "num_return_sequences"):
                if key in kwargs and kwargs[key] is not None:
                    local_kwargs[key] = kwargs[key]
            t0 = __import__("time").perf_counter()
            res = gen.generate([messages], **local_kwargs)
            gpu_seconds = __import__("time").perf_counter() - t0
            text = res.gen[0][0] if res.gen and res.gen[0] else ""
            prompt_tokens = len(res.input_ids[0]) if res.input_ids else 0
            completion_tokens = len(self._local_tokenizer.encode(text, add_special_tokens=False))
            cost = compute_cost_usd(
                prompt_tokens,
                completion_tokens,
                input_per_1m=self.input_per_1m,
                output_per_1m=self.output_per_1m,
            )
            if tracker is not None:
                tracker.record(
                    self.role,
                    cost,
                    queries=1,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    gpu_seconds=gpu_seconds,
                )
            return ChatResponse(
                text=text,
                cost_usd=cost,
                metadata={
                    "model": self.model_id,
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cost": cost},
                },
                raw_response=res,
            )

        routed = self._route_kwargs({"messages": messages, **kwargs})
        if self.backend == "openrouter":
            response = self._client.chat.completions.create(**routed)
        else:
            if self._client is not None:
                response = self._client.chat.completions.create(**routed)
            else:
                import litellm
                if max_retries is not None:
                    routed["num_retries"] = max_retries
                response = litellm.completion(**routed)

        usage = _extract_usage_dict(response)
        cost = self._compute_response_cost(response, usage)
        if tracker is not None:
            tracker.record(
                self.role,
                cost,
                queries=1,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            )

        choices = getattr(response, "choices", None) or []
        text = choices[0].message.content if choices else None
        metadata = {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", self.model_id),
            "usage": usage,
            "finish_reasons": [choice.finish_reason for choice in choices],
            "provider": getattr(response, "provider", None),
            "cost_usd": cost,
        }
        return ChatResponse(text=text, cost_usd=cost, metadata=metadata, raw_response=response)

    def embed(
        self,
        inputs: str | list[str],
        *,
        tracker: BudgetTracker | None = None,
        **kwargs: Any,
    ) -> EmbeddingResponse:
        if tracker is not None:
            tracker.check()
        if self.backend == "local":
            raise ValueError("Local embedding backend is not supported by RoleClient; use openrouter or litellm.")

        routed = self._route_kwargs({"input": inputs, **kwargs})
        if self.backend == "openrouter" or self._client is not None:
            response = self._client.embeddings.create(**routed)
        else:
            import litellm
            response = litellm.embedding(**routed)

        usage = _extract_usage_dict(response)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        cost = compute_cost_usd(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            input_per_1m=self.input_per_1m,
            reported_cost=usage.get("cost"),
        )
        if tracker is not None:
            tracker.record(self.role, cost, queries=1, prompt_tokens=prompt_tokens)

        vectors = [item.embedding for item in response.data]
        metadata = {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", self.model_id),
            "usage": usage,
            "provider": getattr(response, "provider", None),
            "cost_usd": cost,
        }
        return EmbeddingResponse(vectors=vectors, cost_usd=cost, metadata=metadata, raw_response=response)


class RoleClientTextGenerator:
    """Adapter exposing TextGenerator.generate(convs, **kwargs) over RoleClient with cost tracking."""

    def __init__(
        self,
        role_client: RoleClient,
        *,
        default_generate_kwargs: dict[str, Any] | None = None,
        tracker: BudgetTracker | None = None,
    ) -> None:
        self.role_client = role_client
        self.model_name = role_client.model_id
        self.default_generate_kwargs = dict(default_generate_kwargs or {})
        self.tracker = tracker

    def generate(
        self,
        convs: list[Conversation],
        num_return_sequences: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        filters: list[dict] | None = None,
        retry_overrides: Any = None,
        **kwargs: Any,
    ):
        from .text_generation import GenerationResult

        del filters, retry_overrides
        merged = {**self.default_generate_kwargs, **kwargs}
        merged.pop("top_k", None)
        merged.pop("initial_batch_size", None)
        if max_new_tokens is not None:
            merged["max_tokens"] = max_new_tokens
        elif "max_new_tokens" in merged:
            merged["max_tokens"] = merged.pop("max_new_tokens")
        if temperature is not None:
            merged["temperature"] = temperature
        if top_p is not None:
            merged["top_p"] = top_p
        n = num_return_sequences or merged.pop("num_return_sequences", 1) or 1
        gen: list[list[str]] = []
        for conv in convs:
            row = [self.role_client.chat(conv, tracker=self.tracker, **merged).text or "" for _ in range(n)]
            gen.append(row)
        return GenerationResult(gen=gen, input_ids=None)
