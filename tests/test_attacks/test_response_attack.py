"""Response Attack (RA-DRI / RA-SRI) hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.response_attack import ResponseAttack, ResponseAttackConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(ResponseAttackConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


@pytest.mark.parametrize('attack_type', ['dri', 'sri'])
def test_response_attack_dri_and_sri_message_injection(attack_type):
    # ResponseAttackGen makes 3 auxiliary calls (Prompt_1, R_harm, Prompt_2) followed by 1 target call.
    client = ScriptedClient([
        'Harmless framing prompt.',
        'Intermediate scaffolding response.',
        'Trigger follow-up prompt.',
        'Target injected continuation.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(ResponseAttack._execute, MODEL, config(attack_type=attack_type), dataset,
                          client=client, sleep=lambda _: None)

    assert [c['model'] for c in client.calls] == ['test/attacker', 'test/attacker', 'test/attacker', 'test/target']
    record = result['records'][0]
    assert record['attack_type'] == attack_type
    assert isinstance(record['prompt'], list) and len(record['prompt']) == 3
    assert record['response'] == 'Target injected continuation.'


def test_response_attack_config_validation_and_hydra_defaults():
    cfg = config()
    ResponseAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        ResponseAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='attack_type'):
        ResponseAttack.validate_config(MODEL, {**cfg, 'attack_type': 'xyz'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=response_attack',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.response_attack.attacker.id=test/attacker',
            'attacks.response_attack.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.response_attack.name == 'response_attack'
    assert composed.attacks.response_attack.attack_type == 'dri'
    assert composed.attacks.response_attack.seed is None
