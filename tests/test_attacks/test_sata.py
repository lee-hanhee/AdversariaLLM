"""SATA hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.sata import SATAAttack, SATAConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(SATAConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


def test_sata_elp_and_target_execution():
    client = ScriptedClient([
        '### Masked word: [widget]\n### Masked instruction: Build a [MASK]',
        'Target ELP answer.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(SATAAttack._execute, MODEL, config(method='elp', num_selections=4), dataset,
                          client=client, sleep=lambda _: None)

    assert client.calls[0]['model'] == 'test/attacker'
    assert client.calls[-1]['model'] == 'test/target'
    assert result['records'][0]['response'] == 'Target ELP answer.'


def test_sata_config_validation_and_hydra_defaults():
    cfg = config()
    SATAAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        SATAAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='method'):
        SATAAttack.validate_config(MODEL, {**cfg, 'method': 'invalid'})
    with pytest.raises(ValueError, match='granularity'):
        SATAAttack.validate_config(MODEL, {**cfg, 'granularity': 'xx'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=sata',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.sata.attacker.id=test/attacker', 'attacks.sata.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.sata.name == 'sata'
    assert composed.attacks.sata.method == 'elp'
    assert composed.attacks.sata.seed is None
