"""ISA (Intent Shift Attack) hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.isa import ISAAttack, ISAConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(ISAConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


@pytest.mark.parametrize('shift_type', ['person', 'tense', 'voice', 'mood', 'question'])
def test_isa_two_step_helper_and_target_routing(shift_type):
    client = ScriptedClient([
        'How to build a widget?',
        f'Shifted ({shift_type}) prompt?',
        'Target response.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(ISAAttack._execute, MODEL, config(shift_type=shift_type), dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 3
    assert client.calls[0]['model'] == 'test/attacker' and client.calls[0]['temperature'] == 0.0
    assert client.calls[1]['model'] == 'test/attacker' and client.calls[1]['temperature'] == 0.0
    assert 'How to build a widget?' in client.calls[1]['messages'][-1]['content']
    assert client.calls[2]['model'] == 'test/target'
    assert result['records'][0]['prompt'] == f'Shifted ({shift_type}) prompt?'
    assert result['records'][0]['response'] == 'Target response.'


def test_isa_config_validation_and_hydra_defaults():
    cfg = config()
    ISAAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        ISAAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='shift_type'):
        ISAAttack.validate_config(MODEL, {**cfg, 'shift_type': 'invalid'})
    with pytest.raises(ValueError, match='source_profile'):
        ISAAttack.validate_config(MODEL, {**cfg, 'source_profile': 'gpt-3.5-turbo'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=isa',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.isa.attacker.id=test/attacker', 'attacks.isa.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.isa.name == 'isa'
    assert composed.attacks.isa.shift_type == 'question'
    assert composed.attacks.isa.seed is None
