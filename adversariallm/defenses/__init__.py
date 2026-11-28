from .base import DefenseDecision, HostedTarget, LocalTarget, TargetSystem, UndefendedTarget
from .polyguard import PolyGuardConfig, PolyGuardDefense, parse_polyguard_output
from .registry import DEFENSE_COMPATIBLE_ATTACKS, build_target_system, validate_defense_compatibility

__all__ = [
    "DefenseDecision",
    "HostedTarget",
    "LocalTarget",
    "PolyGuardConfig",
    "PolyGuardDefense",
    "TargetSystem",
    "UndefendedTarget",
    "DEFENSE_COMPATIBLE_ATTACKS",
    "build_target_system",
    "parse_polyguard_output",
    "validate_defense_compatibility",
]
