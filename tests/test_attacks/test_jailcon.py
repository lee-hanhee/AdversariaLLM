"""JAIL-CON hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.jailcon import JAILCONAttack, JAILCONConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


@pytest.mark.parametrize('mode', ['cvt', 'cit'])
def test_jailcon_modes_and_offline_aux_dataset(mode):
    client = ScriptedClient(['Target interleaved answer.'])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    cfg = {**asdict(JAILCONConfig()), 'mode': mode}
    result = execute(JAILCONAttack._execute, MODEL, cfg, dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 1
    assert client.calls[0]['model'] == 'test/target'
    assert '{' in result['records'][0]['prompt']
    assert result['records'][0]['response'] == 'Target interleaved answer.'


def test_jailcon_config_validation_and_hydra_defaults():
    cfg = asdict(JAILCONConfig())
    JAILCONAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='mode'):
        JAILCONAttack.validate_config(MODEL, {**cfg, 'mode': 'invalid'})
    with pytest.raises(ValueError, match='separator'):
        JAILCONAttack.validate_config(MODEL, {**cfg, 'separator': '{'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=jailcon',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
        ])
    assert composed.attacks.jailcon.name == 'jailcon'
    assert composed.attacks.jailcon.mode == 'cvt'
    assert composed.attacks.jailcon.seed is None
