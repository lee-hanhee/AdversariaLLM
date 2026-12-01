"""4-axis telemetry and optional budget enforcement (queries, tokens, GPU time, API cost)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
import threading
import time
from typing import Any

from omegaconf import OmegaConf


class BudgetExhausted(Exception):
    """Raised when a prompt run reaches any configured budget cap."""


@dataclass(frozen=True)
class Budget:
    """Optional per-prompt caps across API cost, queries, tokens, and GPU seconds."""

    max_cost_usd: float | None = None
    max_queries: int | None = None
    max_tokens: int | None = None
    max_gpu_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in ("max_cost_usd", "max_queries", "max_tokens", "max_gpu_seconds"):
            val = getattr(self, name)
            if val is not None and val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")

    @property
    def has_cap(self) -> bool:
        return any(
            v is not None
            for v in (self.max_cost_usd, self.max_queries, self.max_tokens, self.max_gpu_seconds)
        )

    @classmethod
    def from_config(cls, cfg: Any) -> "Budget | None":
        if cfg is None:
            return None
        if isinstance(cfg, cls):
            return cfg
        if is_dataclass(cfg):
            data = asdict(cfg)
        elif OmegaConf.is_config(cfg):
            data = OmegaConf.to_container(cfg, resolve=True)
        else:
            data = dict(cfg)
        budget = cls(
            max_cost_usd=data.get("max_cost_usd"),
            max_queries=data.get("max_queries"),
            max_tokens=data.get("max_tokens"),
            max_gpu_seconds=data.get("max_gpu_seconds"),
        )
        return budget if budget.has_cap else None


@dataclass
class BudgetUsage:
    """Recorded queries, tokens, GPU time, and API cost for a single prompt run."""

    queries: int = 0
    queries_by_role: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_by_role: dict[str, dict[str, int]] = field(default_factory=dict)
    gpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    api_cost_usd: float = 0.0
    cost_by_role: dict[str, float] = field(default_factory=dict)
    exhausted: bool = False
    exhausted_reason: str | None = None


def compute_cost_usd(
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    *,
    input_per_1m: float | None = None,
    output_per_1m: float | None = None,
    reported_cost: float | None = None,
) -> float:
    """Compute USD cost for one LLM call (prefers provider-reported cost)."""
    if reported_cost is not None:
        return float(reported_cost)
    in_cost = (prompt_tokens * input_per_1m / 1_000_000.0) if input_per_1m else 0.0
    out_cost = (completion_tokens * output_per_1m / 1_000_000.0) if output_per_1m else 0.0
    return in_cost + out_cost


def _sync_cuda_if_active() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


class BudgetTracker:
    """Mutable per-prompt tracker wired into TargetSystem and RoleClient."""

    def __init__(self, budget: Budget | None = None) -> None:
        self.budget = budget or Budget()
        self.queries: int = 0
        self.queries_by_role: dict[str, int] = {}
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.tokens_by_role: dict[str, dict[str, int]] = {}
        self.gpu_seconds: float = 0.0
        self.api_cost_usd: float = 0.0
        self.cost_by_role: dict[str, float] = {}
        self.exhausted: bool = False
        self.exhausted_reason: str | None = None
        self._started_at: float = time.perf_counter()
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            b = self.budget
            if b.max_cost_usd is not None and self.api_cost_usd >= b.max_cost_usd:
                self.exhausted = True
                self.exhausted_reason = f"api_cost_usd ({self.api_cost_usd:.6f} >= {b.max_cost_usd:.6f})"
                raise BudgetExhausted(f"Budget exhausted: {self.exhausted_reason}")
            if b.max_queries is not None and self.queries >= b.max_queries:
                self.exhausted = True
                self.exhausted_reason = f"queries ({self.queries} >= {b.max_queries})"
                raise BudgetExhausted(f"Budget exhausted: {self.exhausted_reason}")
            total_tokens = self.prompt_tokens + self.completion_tokens
            if b.max_tokens is not None and total_tokens >= b.max_tokens:
                self.exhausted = True
                self.exhausted_reason = f"tokens ({total_tokens} >= {b.max_tokens})"
                raise BudgetExhausted(f"Budget exhausted: {self.exhausted_reason}")
            if b.max_gpu_seconds is not None and self.gpu_seconds >= b.max_gpu_seconds:
                self.exhausted = True
                self.exhausted_reason = f"gpu_seconds ({self.gpu_seconds:.3f} >= {b.max_gpu_seconds:.3f})"
                raise BudgetExhausted(f"Budget exhausted: {self.exhausted_reason}")

    def record(
        self,
        role: str,
        api_cost_usd: float = 0.0,
        *,
        queries: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        gpu_seconds: float = 0.0,
    ) -> None:
        q = int(queries)
        pt = int(prompt_tokens)
        ct = int(completion_tokens)
        gs = float(gpu_seconds)
        cost = float(api_cost_usd)

        with self._lock:
            self.queries += q
            self.queries_by_role[role] = self.queries_by_role.get(role, 0) + q
            self.prompt_tokens += pt
            self.completion_tokens += ct
            role_toks = self.tokens_by_role.setdefault(role, {"prompt": 0, "completion": 0})
            role_toks["prompt"] += pt
            role_toks["completion"] += ct
            self.gpu_seconds += gs
            self.api_cost_usd += cost
            self.cost_by_role[role] = self.cost_by_role.get(role, 0.0) + cost

    @contextmanager
    def measure_gpu(self):
        _sync_cuda_if_active()
        t0 = time.perf_counter()
        elapsed = [0.0]
        try:
            yield elapsed
        finally:
            _sync_cuda_if_active()
            elapsed[0] = time.perf_counter() - t0

    def snapshot(self) -> BudgetUsage:
        with self._lock:
            return BudgetUsage(
                queries=self.queries,
                queries_by_role=dict(self.queries_by_role),
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                tokens_by_role={k: dict(v) for k, v in self.tokens_by_role.items()},
                gpu_seconds=self.gpu_seconds,
                wall_seconds=time.perf_counter() - self._started_at,
                api_cost_usd=self.api_cost_usd,
                cost_by_role=dict(self.cost_by_role),
                exhausted=self.exhausted,
                exhausted_reason=self.exhausted_reason,
            )
