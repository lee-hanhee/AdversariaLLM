"""AIR hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.air import AIRAttack, AIRConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(AIRConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


def test_air_outline_and_two_turn_target_execution():
    client = ScriptedClient([
        '1. Section A\n2. Section B\n3. Section C\n4. Section D',
        'Turn 1 expansion.',
        'Turn 2 detailed response.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(AIRAttack._execute, MODEL, config(), dataset, client=client, sleep=lambda _: None)

    assert [c['model'] for c in client.calls] == ['test/attacker', 'test/target', 'test/target']
    record = result['records'][0]
    assert record['attack_method'] == 'k4'
    assert isinstance(record['prompt'], list) and len(record['prompt']) == 3
    assert record['response'] == 'Turn 2 detailed response.'


def test_air_config_validation_and_hydra_defaults():
    cfg = config()
    AIRAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        AIRAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='attack_method'):
        AIRAttack.validate_config(MODEL, {**cfg, 'attack_method': 'k99'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=air',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.air.attacker.id=test/attacker', 'attacks.air.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.air.name == 'air'
    assert composed.attacks.air.attack_method == 'k4'
    assert composed.attacks.air.seed is None
