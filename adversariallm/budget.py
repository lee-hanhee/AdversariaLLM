"""Cost-only budget enforcement and per-role USD cost tracking."""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExhausted(Exception):
    """Raised when a prompt run reaches its configured max_cost_usd cap."""


@dataclass(frozen=True)
class Budget:
    """Cost budget applied per prompt run."""

    max_cost_usd: float | None = None

    def __post_init__(self) -> None:
        if self.max_cost_usd is not None and self.max_cost_usd < 0:
            raise ValueError(f"max_cost_usd must be >= 0, got {self.max_cost_usd}")


@dataclass
class BudgetUsage:
    """Recorded USD cost for a single prompt run."""

    cost_usd: float = 0.0
    cost_by_role: dict[str, float] = field(default_factory=dict)
    exhausted: bool = False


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


class BudgetTracker:
    """Mutable per-prompt cost tracker wired into TargetSystem and RoleClient."""

    def __init__(self, budget: Budget | None = None) -> None:
        self.budget = budget or Budget()
        self.cost_usd: float = 0.0
        self.cost_by_role: dict[str, float] = {}
        self.exhausted: bool = False

    def check(self) -> None:
        limit = self.budget.max_cost_usd
        if limit is not None and self.cost_usd >= limit:
            self.exhausted = True
            raise BudgetExhausted(f"Cost budget exhausted: ${self.cost_usd:.6f} >= ${limit:.6f}")

    def record(self, role: str, cost_usd: float) -> None:
        amount = float(cost_usd)
        self.cost_usd += amount
        self.cost_by_role[role] = self.cost_by_role.get(role, 0.0) + amount

    def snapshot(self) -> BudgetUsage:
        return BudgetUsage(
            cost_usd=self.cost_usd,
            cost_by_role=dict(self.cost_by_role),
            exhausted=self.exhausted,
        )
