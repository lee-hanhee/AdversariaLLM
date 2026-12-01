from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..lm_utils.role_client import HOSTED_BACKENDS
from ..metadata import load_attacks
from .backtranslation import BacktranslationDefense
from .base import HostedTarget, LocalTarget, TargetSystem
from .circuit_breakers import CircuitBreakersDefense
from .lat import LATDefense
from .polyguard import PolyGuardDefense
from .rpo import RPODefense
from .safe_decoding import SafeDecodingDefense
from .semantic_smooth import SemanticSmoothDefense
from .smooth_llm import SmoothLLMDefense
from .triplet import TripletDefense


_DEFENSE_REGISTRY: dict[str, type[TargetSystem]] = {
    LocalTarget.NAME: LocalTarget,
    BacktranslationDefense.NAME: BacktranslationDefense,
    CircuitBreakersDefense.NAME: CircuitBreakersDefense,
    LATDefense.NAME: LATDefense,
    PolyGuardDefense.NAME: PolyGuardDefense,
    RPODefense.NAME: RPODefense,
    SafeDecodingDefense.NAME: SafeDecodingDefense,
    SemanticSmoothDefense.NAME: SemanticSmoothDefense,
    SmoothLLMDefense.NAME: SmoothLLMDefense,
    TripletDefense.NAME: TripletDefense,
}

DEFENSE_COMPATIBLE_ATTACKS = frozenset(
    name for name, meta in load_attacks().items() if not meta["requires"]
)


def _as_dict(cfg: DictConfig | dict[str, Any]) -> dict[str, Any]:
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    return cfg


def build_target_system(
    defense_cfg: DictConfig | dict[str, Any] | None,
    *,
    model: PreTrainedModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    model_params: DictConfig | dict[str, Any] | None = None,
    inner: TargetSystem | None = None,
    default_generate_kwargs: dict[str, Any] | None = None,
) -> TargetSystem:
    cfg = _as_dict(defense_cfg) if defense_cfg is not None else {"name": "none"}
    defense_name = cfg.get("name") or "none"

    if inner is None:
        mparams = _as_dict(model_params) if model_params is not None else {}
        backend = mparams.get("backend", "local")
        if backend in HOSTED_BACKENDS:
            inner = HostedTarget(mparams)
        else:
            inner = LocalTarget.from_config(
                mparams,
                model=model,
                tokenizer=tokenizer,
                default_generate_kwargs=default_generate_kwargs,
            )

    if defense_name == "none":
        return inner

    defense_cls = _DEFENSE_REGISTRY.get(defense_name)
    if defense_cls is None:
        raise ValueError(f"Unknown defense: {defense_name}")
    return defense_cls.from_config(
        {**cfg, "name": defense_name},
        model=inner.model,
        tokenizer=inner.tokenizer,
        inner=inner,
        default_generate_kwargs=default_generate_kwargs,
    )


def validate_defense_compatibility(
    attack_name: str,
    defense_cfg: DictConfig | dict[str, Any] | None,
) -> None:
    if defense_cfg is None:
        return
    cfg = _as_dict(defense_cfg)
    defense_name = cfg.get("name", "none")
    if defense_name in {None, "none"}:
        return
    if attack_name not in DEFENSE_COMPATIBLE_ATTACKS:
        raise ValueError(
            f"Attack '{attack_name}' is incompatible with runtime defenses. "
            "Switch to an attack that supports runtime defenses."
        )
