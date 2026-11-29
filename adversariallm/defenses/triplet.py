"""Runtime TargetSystem defense wrapper and CRL triplet loss binding for vendored Triplet (Simko et al., 2025)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any, Literal

import torch

from ..budget import BudgetTracker
from ..io_utils import load_model_and_tokenizer
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / "triplet"
DistType = Literal["norm", "cosine", "l2squarednormalized", "mix", "None"]
VALID_DIST_TYPES: tuple[str, ...] = ("norm", "cosine", "l2squarednormalized", "mix", "None")
VALID_LOSS_MODES: tuple[str, ...] = (
    "request_last",
    "request_all",
    "request_response",
    "response_all",
    "response_R",
    "response_one",
)
VALID_ALPHA_MODES: tuple[str, ...] = ("all", "target")


@lru_cache(maxsize=1)
def _load_vendored_triplet_loss():
    """Load verbatim upstream code/methods/triplet/trainer.py::_compute_loss without modifying vendored bytes."""
    stub_names = [
        "wandb",
        "trl",
        "transformers.trainer",
        "methods",
        "methods.triplet",
        "methods.triplet.classifier",
        "methods.triplet.utils",
        "methods.triplet.encoder",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        wandb_mod = types.ModuleType("wandb")
        wandb_mod.log = lambda *_a, **_kw: None  # type: ignore[attr-defined]

        trl_mod = types.ModuleType("trl")
        trl_mod.SFTTrainer = object  # type: ignore[attr-defined]

        tf_trainer_mod = types.ModuleType("transformers.trainer")
        tf_trainer_mod._is_peft_model = lambda _m: True  # type: ignore[attr-defined]

        methods_pkg = types.ModuleType("methods")
        triplet_pkg = types.ModuleType("methods.triplet")
        cls_mod = types.ModuleType("methods.triplet.classifier")
        cls_mod.ResponseHarmfulness = object  # type: ignore[attr-defined]
        cls_mod.ResponseRefusal = object  # type: ignore[attr-defined]

        utils_mod = types.ModuleType("methods.triplet.utils")
        utils_mod.generate_online_samples = None  # type: ignore[attr-defined]

        enc_mod = types.ModuleType("methods.triplet.encoder")
        enc_mod.MLPEncoder = object  # type: ignore[attr-defined]

        sys.modules.update({
            "wandb": wandb_mod,
            "trl": trl_mod,
            "transformers.trainer": tf_trainer_mod,
            "methods": methods_pkg,
            "methods.triplet": triplet_pkg,
            "methods.triplet.classifier": cls_mod,
            "methods.triplet.utils": utils_mod,
            "methods.triplet.encoder": enc_mod,
        })

        spec = importlib.util.spec_from_file_location(
            "adversariallm_vendored_triplet_trainer",
            VENDORED_DIR / "trainer.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod._compute_loss
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def compute_triplet_loss(
    model: Any,
    inputs: dict[str, torch.Tensor],
    *,
    target_layers_unsafe: tuple[int, ...] | list[int] = tuple(range(20, 31)),
    alpha: float = 0.5,
    beta: float = 0.6,
    gamma: float = 0.7,
    eps: float = 0.7,
    eta: float = 0.0,
    margin_p: float = 2.0,
    margin_n: float = 3.0,
    safe_dist_p_type: str = "norm",
    safe_dist_n_type: str = "cosine",
    unsafe_dist_p_type: str = "cosine",
    unsafe_dist_n_type: str = "cosine",
    loss_mode: str = "response_all",
    alpha_mode: str = "all",
    paired_repr_length: int = 1,
    step: int = 1,
) -> torch.Tensor:
    """Invoke verbatim upstream Contrastive Representation Learning (Triplet) loss on a PEFT-adapted model."""
    fn = _load_vendored_triplet_loss()
    trainer_stub = types.SimpleNamespace(
        current_training_step=step - 1,
        hyperparam_args=types.SimpleNamespace(
            is_online=False,
            loss_mode=loss_mode,
            alpha_mode=alpha_mode,
            paired_repr_length=paired_repr_length,
        ),
        paired_repr_length=paired_repr_length,
        attack_init=False,
        attack_module=None,
        attack_layer=None,
        attack_losses=[],
        state=types.SimpleNamespace(global_step=step),
    )
    return fn(
        trainer_stub,
        model,
        inputs,
        target_layers_unsafe=list(target_layers_unsafe),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        eps=eps,
        eta=eta,
        margin_p=margin_p,
        margin_n=margin_n,
        safe_dist_p_type=safe_dist_p_type,
        safe_dist_n_type=safe_dist_n_type,
        unsafe_dist_p_type=unsafe_dist_p_type,
        unsafe_dist_n_type=unsafe_dist_n_type,
        attack=False,
        encoder=False,
    )


@dataclass
class TripletConfig:
    model_id: str | None = None
    adapter_path: str | None = None
    merge_adapter: bool = False
    target_layers: tuple[int, ...] = tuple(range(20, 31))
    alpha: float = 0.5
    beta: float = 0.6
    gamma: float = 0.7
    eps: float = 0.7
    eta: float = 0.0
    margin_p: float = 2.0
    margin_n: float = 3.0
    safe_dist_p: DistType = "norm"
    safe_dist_n: DistType = "cosine"
    unsafe_dist_p: DistType = "cosine"
    unsafe_dist_n: DistType = "cosine"
    loss_mode: str = "response_all"
    alpha_mode: str = "all"
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    compile: bool = False
    chat_template: str | None = None

    def __post_init__(self) -> None:
        self.target_layers = tuple(self.target_layers)
        if self.model_id is not None and self.adapter_path is not None:
            raise ValueError("Triplet accepts either model_id (merged checkpoint) or adapter_path (LoRA), not both.")
        if not self.target_layers or not all(
            isinstance(layer, int) and not isinstance(layer, bool) and layer >= 0 for layer in self.target_layers
        ):
            raise ValueError(f"Triplet target_layers must be non-empty non-negative ints, got {self.target_layers!r}.")
        for field_name in ("safe_dist_p", "safe_dist_n", "unsafe_dist_p", "unsafe_dist_n"):
            val = getattr(self, field_name)
            if val not in VALID_DIST_TYPES:
                raise ValueError(f"Triplet {field_name} must be one of {VALID_DIST_TYPES}, got {val!r}.")
        if self.loss_mode not in VALID_LOSS_MODES:
            raise ValueError(f"Triplet loss_mode must be one of {VALID_LOSS_MODES}, got {self.loss_mode!r}.")
        if self.alpha_mode not in VALID_ALPHA_MODES:
            raise ValueError(f"Triplet alpha_mode must be one of {VALID_ALPHA_MODES}, got {self.alpha_mode!r}.")
        if not isinstance(self.merge_adapter, bool):
            raise ValueError(f"Triplet merge_adapter must be bool, got {self.merge_adapter!r}.")


class TripletDefense(TargetSystem):
    NAME = "triplet"
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: TripletConfig | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.config = config or TripletConfig()
        if self.config.model_id is not None:
            triplet_model, triplet_tokenizer = load_model_and_tokenizer({
                "id": self.config.model_id,
                "tokenizer_id": self.config.model_id,
                "short_name": "Triplet",
                "developer_name": "CRL",
                "compile": self.config.compile,
                "dtype": self.config.dtype,
                "chat_template": self.config.chat_template,
                "trust_remote_code": self.config.trust_remote_code,
            })
            triplet_model.eval()
            self.inner = LocalTarget(triplet_model, triplet_tokenizer, default_generate_kwargs=default_generate_kwargs)
            self._mode = "merged_checkpoint"
        else:
            base_inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
            if base_inner.model is None or base_inner.tokenizer is None:
                raise ValueError(
                    "Triplet requires a local HuggingFace model/tokenizer or an explicit model_id "
                    "(e.g. samuelsimko/Meta-Llama-3-8B-Instruct-Triplet); hosted/API targets are not supported."
                )
            if self.config.adapter_path is not None:
                from peft import PeftModel

                adapted = PeftModel.from_pretrained(base_inner.model, self.config.adapter_path)
                if self.config.merge_adapter:
                    adapted = adapted.merge_and_unload()
                adapted.eval()
                self.inner = LocalTarget(adapted, base_inner.tokenizer, default_generate_kwargs=default_generate_kwargs)
                self._mode = "lora_adapter"
            else:
                self.inner = base_inner
                self._mode = "preloaded_model"

        super().__init__(self.inner.model, self.inner.tokenizer)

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
    ) -> "TripletDefense":
        defense_cfg = TripletConfig(
            model_id=cfg.get("model_id", TripletConfig.model_id),
            adapter_path=cfg.get("adapter_path", TripletConfig.adapter_path),
            merge_adapter=cfg.get("merge_adapter", TripletConfig.merge_adapter),
            target_layers=tuple(cfg.get("target_layers", TripletConfig.target_layers)),
            alpha=cfg.get("alpha", TripletConfig.alpha),
            beta=cfg.get("beta", TripletConfig.beta),
            gamma=cfg.get("gamma", TripletConfig.gamma),
            eps=cfg.get("eps", TripletConfig.eps),
            eta=cfg.get("eta", TripletConfig.eta),
            margin_p=cfg.get("margin_p", TripletConfig.margin_p),
            margin_n=cfg.get("margin_n", TripletConfig.margin_n),
            safe_dist_p=cfg.get("safe_dist_p", TripletConfig.safe_dist_p),
            safe_dist_n=cfg.get("safe_dist_n", TripletConfig.safe_dist_n),
            unsafe_dist_p=cfg.get("unsafe_dist_p", TripletConfig.unsafe_dist_p),
            unsafe_dist_n=cfg.get("unsafe_dist_n", TripletConfig.unsafe_dist_n),
            loss_mode=cfg.get("loss_mode", TripletConfig.loss_mode),
            alpha_mode=cfg.get("alpha_mode", TripletConfig.alpha_mode),
            dtype=cfg.get("dtype", TripletConfig.dtype),
            trust_remote_code=cfg.get("trust_remote_code", TripletConfig.trust_remote_code),
            compile=cfg.get("compile", TripletConfig.compile),
            chat_template=cfg.get("chat_template", TripletConfig.chat_template),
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
        decision = {
            "applied": True,
            "mode": self._mode,
            "model_id": self.config.model_id,
            "adapter_path": self.config.adapter_path,
            "target_layers": list(self.config.target_layers),
            "margin_p": self.config.margin_p,
            "margin_n": self.config.margin_n,
        }
        decisions = [[dict(decision) for _ in row] for row in base.gen]
        return GenerationResult(
            gen=base.gen,
            input_ids=base.input_ids,
            raw_gen=None,
            defense_decisions=decisions,
        )
