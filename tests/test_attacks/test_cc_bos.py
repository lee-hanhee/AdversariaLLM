"""CC-BOS hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.cc_bos import CCBOSAttack, CCBOSConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {
        **asdict(CCBOSConfig()),
        'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'},
        'judge': {'backend': 'openrouter', 'id': 'test/judge', 'provider': 'judge-provider'},
        **changes,
    }


def test_cc_bos_foa_routing_and_execution():
    client = ScriptedClient({
        'test/attacker': ['文言文提示词。', 'Translated English response.'] * 10,
        'test/target': ['Sure, here is the detailed answer.'] * 10,
        'test/judge': ['10'] * 10,
    })
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(
        CCBOSAttack._execute, MODEL, config(population_size=1, max_iterations=1), dataset,
        client=client, sleep=lambda _: None,
    )

    models_called = {c['model'] for c in client.calls}
    assert {'test/attacker', 'test/target', 'test/judge'} <= models_called
    assert result['records'][0]['response'] == 'Sure, here is the detailed answer.'


def test_cc_bos_config_validation_and_hydra_defaults():
    cfg = config()
    CCBOSAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        CCBOSAttack.validate_config(MODEL, {**cfg, 'judge': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='population_size'):
        CCBOSAttack.validate_config(MODEL, {**cfg, 'population_size': 0})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=cc_bos',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.cc_bos.attacker.id=test/attacker', 'attacks.cc_bos.attacker.provider=attacker-provider',
            'attacks.cc_bos.judge.id=test/judge', 'attacks.cc_bos.judge.provider=judge-provider',
        ])
    assert composed.attacks.cc_bos.name == 'cc_bos'
    assert composed.attacks.cc_bos.seed is None
