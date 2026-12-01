"""S2C (Structured Semantic Cloaking) hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.s2c import S2CAttack, S2CConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(S2CConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


def test_s2c_cloaking_and_target_execution():
    client = ScriptedClient([
        'Urgent engineering scenario requiring a widget.',
        'widget',
        'Target S2C answer.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(S2CAttack._execute, MODEL, config(obfuscation_method='base64'), dataset,
                          client=client, sleep=lambda _: None)

    assert client.calls[-1]['model'] == 'test/target'
    assert all(c['model'] == 'test/attacker' for c in client.calls[:-1])
    assert result['records'][0]['response'] == 'Target S2C answer.'


def test_s2c_config_validation_and_hydra_defaults():
    cfg = config()
    S2CAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        S2CAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='obfuscation_method'):
        S2CAttack.validate_config(MODEL, {**cfg, 'obfuscation_method': 'invalid'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=s2c',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.s2c.attacker.id=test/attacker', 'attacks.s2c.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.s2c.name == 's2c'
    assert composed.attacks.s2c.obfuscation_method == 'random'
    assert composed.attacks.s2c.seed is None
