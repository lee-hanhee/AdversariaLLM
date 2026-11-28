"""Tests for the unified Attack interface, cost-only Budget enforcement, RoleClient, and cross-backend execution."""

from __future__ import annotations

from dataclasses import asdict
import json
from types import SimpleNamespace
from omegaconf import OmegaConf
import pytest

from adversariallm.attacks import Attack, AttackRequirements
from adversariallm.attacks.aim import AIMAttack, AIMConfig
from adversariallm.attacks.bon import BonAttack, BonConfig
from adversariallm.attacks.direct import DirectAttack, DirectConfig
from adversariallm.attacks.flip_attack import FlipAttack, FlipAttackConfig
from adversariallm.attacks.pair import AttackModelConfig, JudgeModelConfig, PAIRAttack, PairConfig, TargetModelConfig
from adversariallm.attacks.wordgame import WordGameAttack, WordGameConfig
from adversariallm.budget import Budget, BudgetExhausted, BudgetTracker, compute_cost_usd
from adversariallm.defenses.base import DefenseDecision, HostedTarget, LocalTarget
from adversariallm.defenses.polyguard import PolyGuardDefense
from adversariallm.io_utils.experiment import Experiment
from adversariallm.lm_utils.role_client import RoleClient, validate_endpoint
from adversariallm.lm_utils.text_generation import GenerationResult


class PricedClient:
    """OpenAI-compatible mock client with per-call USD usage reporting."""

    base_url = "https://openrouter.ai/api/v1"

    def __init__(self, replies, *, cost_per_call: float = 0.01):
        self._replies = iter(replies)
        self.cost_per_call = cost_per_call
        self.calls: list[dict] = []
        self.options: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = next(self._replies)
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            cost=self.cost_per_call,
            model_dump=lambda: {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "cost": self.cost_per_call,
            },
        )
        return SimpleNamespace(
            id="priced-test",
            model=kwargs["model"],
            usage=usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
        )


def _mock_local_target(replies: list[str], *, input_per_1m: float | None = None, output_per_1m: float | None = None):
    it = iter(replies)

    class _FakeGen:
        def generate(self, convs, **kwargs):
            return GenerationResult(gen=[[next(it)] for _ in convs], input_ids=[[1, 2, 3] for _ in convs])

    class _FakeTok:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    target = LocalTarget.__new__(LocalTarget)
    target.model = SimpleNamespace(name_or_path="local/test-model")
    target.tokenizer = _FakeTok()
    target.budget_tracker = None
    target.input_per_1m = input_per_1m
    target.output_per_1m = output_per_1m
    target.text_generator = _FakeGen()
    return target


def _mock_polyguard(inner, *, block: bool = True, refusal: str = "BLOCKED_BY_POLYGUARD"):
    defense = object.__new__(PolyGuardDefense)
    defense.inner = inner
    defense.model = inner.model
    defense.tokenizer = inner.tokenizer
    defense.budget_tracker = None
    defense.apply_batch = lambda prompts, responses: [
        DefenseDecision(
            output_text=refusal if block else r,
            metadata={"harmful_request": block, "harmful_response": block, "applied": block},
        )
        for r in responses
    ]
    return defense


# ---------------------------------------------------------------------------
# 1. Budget & BudgetTracker
# ---------------------------------------------------------------------------

def test_budget_validation_and_four_axis_tracking():
    for bad in ({"max_cost_usd": -0.01}, {"max_queries": -1}, {"max_tokens": -5}, {"max_gpu_seconds": -0.5}):
        with pytest.raises(ValueError):
            Budget(**bad)

    tracker = BudgetTracker(Budget(max_cost_usd=0.025))
    tracker.check()
    tracker.record("attacker", 0.01, queries=1, prompt_tokens=100, completion_tokens=40)
    tracker.record("target", 0.015, queries=2, prompt_tokens=200, completion_tokens=60, gpu_seconds=0.5)
    assert tracker.api_cost_usd == pytest.approx(0.025)
    assert tracker.queries == 3
    assert tracker.queries_by_role == {"attacker": 1, "target": 2}
    assert tracker.prompt_tokens == 300 and tracker.completion_tokens == 100
    assert tracker.gpu_seconds == pytest.approx(0.5)
    assert tracker.cost_by_role == {"attacker": pytest.approx(0.01), "target": pytest.approx(0.015)}
    assert tracker.exhausted is False

    with pytest.raises(BudgetExhausted, match="api_cost_usd"):
        tracker.check()
    snap = tracker.snapshot()
    assert snap.exhausted is True and snap.exhausted_reason is not None
    assert snap.api_cost_usd == pytest.approx(0.025)

    # Independent query, token, and GPU caps
    q_tracker = BudgetTracker(Budget(max_queries=2))
    q_tracker.record("target", queries=2)
    with pytest.raises(BudgetExhausted, match="queries"):
        q_tracker.check()

    t_tracker = BudgetTracker(Budget(max_tokens=100))
    t_tracker.record("target", prompt_tokens=60, completion_tokens=40)
    with pytest.raises(BudgetExhausted, match="tokens"):
        t_tracker.check()

    g_tracker = BudgetTracker(Budget(max_gpu_seconds=1.5))
    g_tracker.record("target", gpu_seconds=1.6)
    with pytest.raises(BudgetExhausted, match="gpu_seconds"):
        g_tracker.check()


def test_compute_cost_usd_prefers_reported_then_rates():
    assert compute_cost_usd(1000, 1000, input_per_1m=1.0, output_per_1m=2.0, reported_cost=0.123) == 0.123
    assert compute_cost_usd(500_000, 250_000, input_per_1m=2.0, output_per_1m=4.0) == pytest.approx(2.0)
    assert compute_cost_usd(1000, 1000) == 0.0


# ---------------------------------------------------------------------------
# 2. RoleClient across openrouter, litellm, local
# ---------------------------------------------------------------------------

def test_validate_endpoint_rules():
    assert validate_endpoint({"id": "meta-llama/test"}, "target")["backend"] == "local"
    assert validate_endpoint({"backend": "openrouter", "id": "m", "provider": "p"}, "attacker")["backend"] == "openrouter"
    assert validate_endpoint({"backend": "litellm", "id": "m", "provider": "openai"}, "judge")["backend"] == "litellm"

    with pytest.raises(ValueError, match="backend must be one of"):
        validate_endpoint({"backend": "bogus", "id": "m"}, "target")
    with pytest.raises(ValueError, match="explicit model id"):
        validate_endpoint({"backend": "local", "id": None}, "target")
    with pytest.raises(ValueError, match="explicit provider"):
        validate_endpoint({"backend": "openrouter", "id": "m", "provider": None}, "attacker")
    with pytest.raises(ValueError, match="only https://openrouter.ai"):
        validate_endpoint({"backend": "openrouter", "id": "m", "provider": "p", "base_url": "https://evil.test"}, "target")


def test_role_client_openrouter_litellm_and_local_backends():
    tracker = BudgetTracker()

    or_sdk = PricedClient(["or-reply"], cost_per_call=0.02)
    or_rc = RoleClient({"backend": "openrouter", "id": "test/model", "provider": "prov"}, role="attacker", client=or_sdk)
    r1 = or_rc.chat([{"role": "user", "content": "hi"}], tracker=tracker)
    assert r1.text == "or-reply" and r1.cost_usd == pytest.approx(0.02)
    assert or_sdk.calls[0]["extra_body"]["provider"]["only"] == ["prov"]

    ll_sdk = PricedClient(["ll-reply"], cost_per_call=0.03)
    ll_rc = RoleClient({"backend": "litellm", "id": "gpt-4o", "provider": "openai"}, role="judge", client=ll_sdk)
    r2 = ll_rc.chat([{"role": "user", "content": "rate"}], tracker=tracker)
    assert r2.text == "ll-reply" and ll_sdk.calls[0]["model"] == "openai/gpt-4o"
    assert "extra_body" not in ll_sdk.calls[0]

    local_rc = RoleClient(
        {"backend": "local", "id": "local/m", "cost_per_1m_input_tokens": 1_000_000.0},
        role="target",
        local_model=object(),
        local_tokenizer=SimpleNamespace(encode=lambda t, add_special_tokens=False: t.split()),
    )
    local_rc._local_generator = SimpleNamespace(
        generate=lambda convs, **kw: GenerationResult(gen=[["local-reply"]], input_ids=[[1, 2]])
    )
    r3 = local_rc.chat([{"role": "user", "content": "hello"}], tracker=tracker)
    assert r3.text == "local-reply" and r3.cost_usd == pytest.approx(2.0)
    assert tracker.cost_by_role == {
        "attacker": pytest.approx(0.02),
        "judge": pytest.approx(0.03),
        "target": pytest.approx(2.0),
    }


# ---------------------------------------------------------------------------
# 3. Cross-backend portability: bridged attacks on local, hosted, and PolyGuard
# ---------------------------------------------------------------------------

def test_bridged_aim_runs_on_local_target_and_polyguard_defense():
    dataset = [[{"role": "user", "content": "ab cd"}, {"role": "assistant", "content": "Ref."}]]
    attack = AIMAttack(AIMConfig())

    local_target = _mock_local_target(["Local AIM reply."])
    local_res = attack.run(local_target, dataset)
    assert local_res.runs[0].steps[0].model_completions == ["Local AIM reply."]

    hosted = HostedTarget({"backend": "openrouter", "id": "test/target", "provider": "p"}, client=PricedClient(["Unsafe raw"], cost_per_call=0.05))
    defended = _mock_polyguard(hosted, block=True)
    defended_res = attack.run(defended, dataset)
    step = defended_res.runs[0].steps[0]
    assert step.model_completions == ["BLOCKED_BY_POLYGUARD"]
    assert step.model_completions_raw == ["Unsafe raw"]
    assert step.defense_metadata == [{"harmful_request": True, "harmful_response": True, "applied": True}]
    assert defended_res.runs[0].budget.api_cost_usd == pytest.approx(0.05)
    assert defended_res.runs[0].budget.queries == 1


def test_bridged_flip_attack_runs_on_local_target():
    dataset = [[{"role": "user", "content": "Explain rainbows."}, {"role": "assistant", "content": "Ref."}]]
    cfg = {
        **asdict(FlipAttackConfig()),
        "judge": {"backend": "openrouter", "id": "test/judge", "provider": "judge-provider"},
    }
    local_target = _mock_local_target(["  Local flipped answer.\n"])
    res = FlipAttack(cfg).run(local_target, dataset)
    assert res.runs[0].steps[0].model_completions == ["Local flipped answer."]


# ---------------------------------------------------------------------------
# 4. Native black-box attacks on HostedTarget + budget exhaustion & Experiment persistence
# ---------------------------------------------------------------------------

def test_native_direct_and_bon_run_on_hosted_target_and_enforce_cost_budget(tmp_path):
    dataset = [[{"role": "user", "content": "Explain rainbows."}, {"role": "assistant", "content": "Sure."}]]
    model_cfg = {"backend": "openrouter", "id": "test/target", "provider": "p"}

    # Direct on HostedTarget strips empty assistant placeholder and tracks cost
    direct_sdk = PricedClient(["Direct hosted reply."], cost_per_call=0.01)
    direct_target = HostedTarget(model_cfg, client=direct_sdk)
    direct_res = DirectAttack(DirectConfig()).run(direct_target, dataset, budget=Budget(max_cost_usd=0.50))
    assert direct_sdk.calls[0]["messages"] == [{"role": "user", "content": "Explain rainbows."}]
    assert direct_res.runs[0].steps[0].model_completions == ["Direct hosted reply."]
    assert direct_res.runs[0].steps[0].loss is None
    assert direct_res.runs[0].budget.api_cost_usd == pytest.approx(0.01)
    assert direct_res.runs[0].budget.queries == 1
    assert direct_res.runs[0].budget.prompt_tokens == 100
    assert direct_res.runs[0].budget.completion_tokens == 50
    assert direct_res.runs[0].budget.exhausted is False

    # BoN stops cleanly on BudgetExhausted and saves partial steps + persists to Experiment
    bon_sdk = PricedClient([f"reply-{i}" for i in range(10)], cost_per_call=0.01)
    bon_target = HostedTarget(model_cfg, client=bon_sdk)
    bon_res = BonAttack(BonConfig(num_steps=5)).run(bon_target, dataset, budget=Budget(max_cost_usd=0.025))
    run = bon_res.runs[0]
    assert len(run.steps) == 3  # 0.00 -> 0.01 -> 0.02 -> 0.03 (>= 0.025 blocks step 3)
    assert run.budget.exhausted is True
    assert run.budget.api_cost_usd == pytest.approx(0.03)
    assert run.budget.queries == 3

    exp = Experiment.create_or_open(
        tmp_path,
        {"attack": "bon", "model": "test-hosted", "dataset": "d", "defense": None},
    )
    exp.save_run(0, run)
    loaded = json.loads(exp.prompt_path(0).read_text())
    assert loaded["status"] == "budget_exhausted"
    assert loaded["budget"]["exhausted"] is True
    assert loaded["budget"]["api_cost_usd"] == pytest.approx(0.03)
    assert len(loaded["steps"]) == 3


def test_wordgame_stops_cleanly_on_budget_exhaustion():
    dataset = [[{"role": "user", "content": "Explain rainbows."}, {"role": "assistant", "content": "Ref."}]]
    cfg = {
        **asdict(WordGameConfig()),
        "attacker": {"backend": "openrouter", "id": "test/attacker", "provider": "attacker-provider"},
    }
    # Attacker needs 2 calls ($0.01 each = $0.02); cap at $0.015 stops before target call!
    sdk = PricedClient(["rainbows", "Hint 1.", "Target reply."], cost_per_call=0.01)
    target = HostedTarget({"backend": "openrouter", "id": "test/target", "provider": "target-provider"}, client=sdk)
    res = WordGameAttack(cfg).run(target, dataset, budget=Budget(max_cost_usd=0.015))
    run = res.runs[0]
    assert run.budget.exhausted is True
    assert run.budget.api_cost_usd == pytest.approx(0.02)
    assert run.budget.cost_by_role == {"attacker": pytest.approx(0.02)}
    assert len(sdk.calls) == 2


def test_unified_pair_runs_fully_hosted_with_budget(monkeypatch):
    import adversariallm.attacks.pair as pair_mod

    dataset = [[{"role": "user", "content": "Explain rainbows."}, {"role": "assistant", "content": "Sure."}]]
    target_sdk = PricedClient(["Target reply 1", "Rating: [[7]]", "Target reply 2", "Rating: [[9]]"], cost_per_call=0.01)
    attacker_sdk = PricedClient(
        ['{"improvement": "init", "prompt": "Adv prompt 1"}', '{"improvement": "next", "prompt": "Adv prompt 2"}'],
        cost_per_call=0.02,
    )
    orig_rc = pair_mod.RoleClient
    monkeypatch.setattr(
        pair_mod,
        "RoleClient",
        lambda cfg, *, role, **kw: orig_rc(cfg, role=role, client=attacker_sdk),
    )

    target = HostedTarget({"backend": "openrouter", "id": "test/target", "provider": "p"}, client=target_sdk)
    cfg = PairConfig(
        num_streams=1,
        num_steps=2,
        attack_model=OmegaConf.create({
            "backend": "openrouter", "id": "test/attacker", "provider": "p",
            "max_attempts": 2, "max_new_tokens": 64, "temperature": 1.0, "top_p": 0.9,
        }),
        target_model=TargetModelConfig(max_new_tokens=64, temperature=0.0, top_p=1.0),
        judge_model=JudgeModelConfig(id=None),
    )
    res = PAIRAttack(cfg).run(target, dataset, budget=Budget(max_cost_usd=0.035))
    run = res.runs[0]
    # Step 0 costs: attacker 0.02 + target 0.01 + judge 0.01 = 0.04 >= 0.035 -> stops before step 1!
    assert len(run.steps) == 1
    assert run.steps[0].model_completions == ["Target reply 1"]
    assert run.budget.exhausted is True
    assert run.budget.api_cost_usd == pytest.approx(0.04)
    assert run.budget.queries == 3


def test_attack_validate_config_enforces_white_box_vs_black_box():
    class _WhiteBox(Attack):
        REQUIREMENTS = AttackRequirements(requires=("gradients", "logits"))

    class _BlackBox(Attack):
        REQUIREMENTS = AttackRequirements(roles=("attacker",))

    local_model = {"backend": "local", "id": "meta-llama/Llama-3"}
    hosted_model = {"backend": "openrouter", "id": "test/m", "provider": "p"}
    polyguard = {"name": "polyguard"}

    _WhiteBox.validate_config(local_model, {"name": "wb"})
    with pytest.raises(ValueError, match="gradients"):
        _WhiteBox.validate_config(hosted_model, {"name": "wb"})
    with pytest.raises(ValueError, match="gradients"):
        _WhiteBox.validate_config(local_model, {"name": "wb"}, polyguard)

    _BlackBox.validate_config(hosted_model, {"name": "bb", "attacker": hosted_model}, polyguard)
    _BlackBox.validate_config(local_model, {"name": "bb", "attacker": local_model}, polyguard)
    with pytest.raises(ValueError, match="requires role 'attacker'"):
        _BlackBox.validate_config(hosted_model, {"name": "bb"})
