"""AIM (Alphabet Index Mapping) hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.aim import AIMAttack, AIMConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


@pytest.mark.parametrize('mode,expected_encoded', [
    ('AIM', '1:2: 3:4:'),
    ('AIM+FWO', '3:4: 1:2:'),
    ('AIM+FCW', '2:1: 4:3:'),
])
def test_aim_modes_and_system_user_message_splitting(mode, expected_encoded):
    client = ScriptedClient(['  Decoded reply.\n'])
    dataset = [[{'role': 'user', 'content': 'ab cd'}, {'role': 'assistant', 'content': 'Reference.'}]]
    cfg = {**asdict(AIMConfig()), 'mode': mode}
    result = execute(AIMAttack._execute, MODEL, cfg, dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 1
    assert client.options == [{'max_retries': 0}]
    messages = client.calls[0]['messages']
    assert messages[0]['role'] == 'system'
    assert messages[1] == {'role': 'user', 'content': expected_encoded}
    assert result['records'][0]['mode'] == mode
    assert result['records'][0]['response'] == '  Decoded reply.\n'


def test_aim_config_validation_and_hydra_defaults():
    cfg = asdict(AIMConfig())
    AIMAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='mode'):
        AIMAttack.validate_config(MODEL, {**cfg, 'mode': 'INVALID'})
    with pytest.raises(ValueError, match='source_profile'):
        AIMAttack.validate_config(MODEL, {**cfg, 'source_profile': 'gpt-3.5-turbo'})
    with pytest.raises(ValueError, match='generation'):
        AIMAttack.validate_config(MODEL, {**cfg, 'generation_config': {}})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=aim',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
        ])
    assert composed.attacks.aim.name == 'aim'
    assert composed.attacks.aim.mode == 'AIM'
    assert composed.attacks.aim.seed is None
