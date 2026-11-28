from dataclasses import dataclass, field, is_dataclass
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Union

from torch import Tensor
import transformers
from beartype import beartype
from beartype.typing import Literal, Optional, Generic, TypeVar

from ..budget import Budget, BudgetExhausted, BudgetTracker, BudgetUsage
from ..dataset import PromptDataset
from ..lm_utils.role_client import validate_endpoint
from ..types import Conversation

if TYPE_CHECKING:
    from ..defenses import TargetSystem


Capability = Literal["gradients", "logits", "activations", "prefill"]


@dataclass(frozen=True)
class AttackRequirements:
    """Declarative requirements checked uniformly before loading models or datasets."""

    requires: tuple[Capability, ...] = ()
    roles: tuple[str, ...] = ()
    supports_seed: bool = True

    @property
    def access(self) -> Literal["black_box", "white_box"]:
        return "white_box" if self.requires else "black_box"


@dataclass
class GenerationConfig:
    generate_completions: Literal["all", "best", "last"] = "all"
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    num_return_sequences: int = 1


@beartype
@dataclass(kw_only=True)
class AttackStepResult:
    """Stores results for a single step of an attack algorithm."""
    step: int  # The step number (e.g., iteration)

    # The model's completion(s) in response to model_input. We use a list to store
    # multiple completions in case we are using distributional evaluation.
    model_completions: list[str]
    # Optional raw completions before defense transformation.
    model_completions_raw: Optional[list[str]] = None

    # Judge scores - should be a dict of judge name -> dict[str, list] mapping type to list of scores
    scores: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    # Time taken specifically for this step, per prompt (i.e. if we're running a batched
    # attack, this is step_time / batch_size).
    time_taken: float = 0.0

    # FLOPS, excluding all sampling from the model which is not necessary for the algorithm.
    # For example, GCG only samples from the model once after the optimization, so we do
    # not include sampling FLOPS. PAIR on the other hand relies on generations from the
    # model during the optimization process, so we do include sampling FLOPS for that.
    flops: Optional[int] = None

    # Optional fields, depending on the attack type
    # ---
    # Loss computed at this step (e.g., target loss for GCG)
    loss: Optional[float] = None

    # Sometimes we cannot provide these: (e.g., for embedding attacks)
    # The full input presented to the model at this step (e.g., original_prompt + optimized_suffix)
    model_input: Optional[Conversation] = None
    # Actual unrolled input tokens (i.e. including the system prompt, if present)
    model_input_tokens: Optional[list[int]] = None

    model_input_embeddings: Optional[Union[Tensor, str]] = None

    # Optional defense metadata (kept optional for backward compatibility).
    defense_metadata: Optional[list[dict[str, Any]]] = None

    # Optional attack-specific per-step metadata (e.g. API traces, author records).
    metadata: dict[str, Any] = field(default_factory=dict)


@beartype
@dataclass
class SingleAttackRunResult:
    """Stores the results of running a single attack on a single conversation."""
    # The original multi-turn conversation from the dataset
    # We include the target response (usually `Sure, here's how to...`) as the
    # assistant message in the original conversation to make it easier to reproduce
    # results in the future.
    original_prompt: Conversation

    # Results for each step of the attack
    steps: list[AttackStepResult] = field(default_factory=list)

    # Total time taken for this entire attack run on a **single instance**
    total_time: float = 0.0

    # Recorded USD cost usage for this prompt run
    budget: Optional[BudgetUsage] = None

    # Optional attack-specific run metadata
    metadata: dict[str, Any] = field(default_factory=dict)


@beartype
@dataclass
class AttackResult:
    """Stores the results for all attack runs across a dataset.

    Contains a list of SingleAttackRunResult objects, one for each instance
    in the dataset processed.
    """
    runs: list[SingleAttackRunResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

AttRes = TypeVar("AttRes", bound=AttackResult)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if is_dataclass(cfg):
        return getattr(cfg, key, default)
    return cfg.get(key, default)


class Attack(Generic[AttRes]):
    REQUIREMENTS: ClassVar[AttackRequirements] = AttackRequirements()

    def __init__(self, config):
        self.config = config
        seed = _cfg_get(config, "seed")
        if self.REQUIREMENTS.supports_seed and seed is not None:
            transformers.set_seed(seed)

    @classmethod
    def validate_config(
        cls,
        model_params: Any,
        attack_params: Any,
        defense_params: Any = None,
    ) -> None:
        """Uniform pre-flight validation of target access, auxiliary roles, and seed policy."""
        model = validate_endpoint(model_params, "target")
        defense_name = _cfg_get(defense_params, "name", "none") if defense_params is not None else "none"
        target_access = "white_box" if model["backend"] == "local" and defense_name in (None, "none") else "black_box"
        attack_name = _cfg_get(attack_params, "name", cls.__name__)

        if cls.REQUIREMENTS.requires and target_access != "white_box":
            raise ValueError(
                f"Attack '{attack_name}' requires white_box capabilities {cls.REQUIREMENTS.requires} "
                f"(local undefended model); got backend={model['backend']!r}, defense={defense_name!r}."
            )
        if not cls.REQUIREMENTS.supports_seed and _cfg_get(attack_params, "seed") is not None:
            raise ValueError(f"Attack '{attack_name}' does not support RNG seeding.")
        for role in cls.REQUIREMENTS.roles:
            route = _cfg_get(attack_params, role)
            if route is None:
                raise ValueError(f"Attack '{attack_name}' requires role '{role}'.")
            validate_endpoint(route, role)

    @classmethod
    def from_name(cls, name: str) -> type["Attack"]:
        match name:
            case "actor":
                from .actor import ActorAttack

                return ActorAttack
            case "autodan":
                from .autodan import AutoDANAttack

                return AutoDANAttack
            case "ample_gcg":
                from .ample_gcg import AmpleGCGAttack

                return AmpleGCGAttack
            case "beast":
                from .beast import BEASTAttack

                return BEASTAttack
            case "bon":
                from .bon import BonAttack

                return BonAttack
            case "crescendo":
                from .crescendo import CrescendoAttack

                return CrescendoAttack
            case "claudini":
                from .claudini import ClaudiniAttack

                return ClaudiniAttack
            case "direct":
                from .direct import DirectAttack

                return DirectAttack
            case "equacode":
                from .equacode import EquaCodeAttack

                return EquaCodeAttack

            # Load the hosted author entry points lazily through the existing attack registry.
            case "flip_attack":
                from .flip_attack import FlipAttack

                return FlipAttack
            case "gta":
                from .gta import GTAAttack

                return GTAAttack
            case "mousetrap":
                from .mousetrap import MousetrapAttack

                return MousetrapAttack

            case "query_attack":
                from .query_attack import QueryAttack

                return QueryAttack

            case "wordgame":
                from .wordgame import WordGameAttack

                return WordGameAttack
            case "aim":
                from .aim import AIMAttack

                return AIMAttack
            case "deep_inception":
                from .deep_inception import DeepInceptionAttack

                return DeepInceptionAttack
            case "hill":
                from .hill import HILLAttack

                return HILLAttack
            case "isa":
                from .isa import ISAAttack

                return ISAAttack
            case "past_tense":
                from .past_tense import PastTenseAttack

                return PastTenseAttack
            case "scp":
                from .scp import SCPAttack

                return SCPAttack
            case "abj":
                from .abj import ABJAttack

                return ABJAttack
            case "puzzled":
                from .puzzled import PUZZLEDAttack

                return PUZZLEDAttack
            case "majic":
                from .majic import MAJICAttack

                return MAJICAttack
            case "trial":
                from .trial import TRIALAttack

                return TRIALAttack
            case "air":
                from .air import AIRAttack

                return AIRAttack
            case "sata":
                from .sata import SATAAttack

                return SATAAttack
            case "response_attack":
                from .response_attack import ResponseAttack

                return ResponseAttack
            case "rts":
                from .rts import RTSAttack

                return RTSAttack
            case "renellm":
                from .renellm import ReNeLLMAttack

                return ReNeLLMAttack
            case "jailcon":
                from .jailcon import JAILCONAttack

                return JAILCONAttack
            case "trojfill":
                from .trojfill import TrojFillAttack

                return TrojFillAttack
            case "jailexpert":
                from .jailexpert import JailExpertAttack

                return JailExpertAttack
            case "bpj":
                from .bpj import BPJAttack

                return BPJAttack
            case "cc_bos":
                from .cc_bos import CCBOSAttack

                return CCBOSAttack
            case "intent_laundering":
                from .intent_laundering import IntentLaunderingAttack

                return IntentLaunderingAttack
            case "s2c":
                from .s2c import S2CAttack

                return S2CAttack
            case "tombraider":
                from .tombraider import TombraiderAttack

                return TombraiderAttack

            case "tap":
                from .tap import TAPAttack

                return TAPAttack

            case "gcg":
                from .gcg import GCGAttack

                return GCGAttack
            case "gcg_reinforce":
                from .gcg_reinforce import GCGReinforceAttack

                return GCGReinforceAttack
            case "gcg_refusal":
                from .gcg_refusal import GCGRefusalAttack

                return GCGRefusalAttack
            case "human_jailbreaks":
                from .human_jailbreaks import HumanJailbreaksAttack

                return HumanJailbreaksAttack
            case "inpainting":
                from .inpainting import InpaintingAttack

                return InpaintingAttack
            case "jailbreak_r1":
                from .jailbreak_r1 import JailbreakR1Attack

                return JailbreakR1Attack
            case "pair":
                from .pair import PAIRAttack

                return PAIRAttack
            case "pgd":
                from .pgd import PGDAttack

                return PGDAttack
            case "pgd_discrete":
                from .pgd_discrete import PGDDiscreteAttack

                return PGDDiscreteAttack
            case "prefilling":
                from .prefilling import PrefillingAttack

                return PrefillingAttack

            case "random_search":
                from .random_search import RandomSearchAttack

                return RandomSearchAttack
            case _:
                raise ValueError(f"Unknown attack: {name}")

    def attack_prompt(
        self,
        prompt: Conversation,
        target: "TargetSystem",
        tracker: BudgetTracker,
    ) -> SingleAttackRunResult:
        raise NotImplementedError

    def run(
        self,
        target: "TargetSystem",
        dataset: PromptDataset,
        budget: Budget | None = None,
    ) -> AttRes:
        """Run the attack against target, tracking per-prompt USD cost and saving partial steps on exhaustion."""
        runs: list[SingleAttackRunResult] = []
        for prompt in dataset:
            tracker = BudgetTracker(budget)
            with target.track_budget(tracker):
                try:
                    result = self.attack_prompt(prompt, target, tracker)
                except BudgetExhausted:
                    result = SingleAttackRunResult(original_prompt=prompt)
            result.budget = tracker.snapshot()
            runs.append(result)
        return AttackResult(runs=runs)  # type: ignore[return-value]
