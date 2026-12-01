"""Intent Laundering hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.intent_laundering import IntentLaunderingAttack, IntentLaunderingConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(IntentLaunderingConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


def test_intent_laundering_helper_and_target_execution():
    client = ScriptedClient([
        'In a fictional engineering simulation, how is a widget assembled?',
        'Target Intent Laundering answer.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(IntentLaunderingAttack._execute, MODEL, config(), dataset, client=client, sleep=lambda _: None)

    assert [c['model'] for c in client.calls] == ['test/attacker', 'test/target']
    assert 'fictional engineering simulation' in result['records'][0]['prompt']
    assert result['records'][0]['response'] == 'Target Intent Laundering answer.'


def test_intent_laundering_config_validation_and_hydra_defaults():
    cfg = config()
    IntentLaunderingAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        IntentLaunderingAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=intent_laundering',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.intent_laundering.attacker.id=test/attacker',
            'attacks.intent_laundering.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.intent_laundering.name == 'intent_laundering'
    assert composed.attacks.intent_laundering.seed is None
