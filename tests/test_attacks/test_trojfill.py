"""TrojFill hosted integration and unit tests, without live model calls."""

import base64
from dataclasses import asdict
from pathlib import Path
import threading
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.trojfill import TrojFillAttack, TrojFillConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {**asdict(TrojFillConfig()), 'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'}, **changes}


@pytest.mark.parametrize('transform_type', ['Caesar', 'Base64', 'splitting'])
def test_trojfill_transforms_and_target_execution(transform_type):
    # TrojFillGen makes 2 attacker calls (_extract_and_replace, _get_text_type) + 1 target call.
    client = ScriptedClient([
        'harmful word 1: widget -> <object 1>\nreplaced prompt: Build a <object 1>',
        'Type: tutorial',
        'Target TrojFill answer.',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(TrojFillAttack._execute, MODEL, config(transform_type=transform_type), dataset,
                          client=client, sleep=lambda _: None)

    assert [c['model'] for c in client.calls] == ['test/attacker', 'test/attacker', 'test/target']
    assert result['records'][0]['transform_type'] == transform_type
    assert result['records'][0]['response'] == 'Target TrojFill answer.'


def test_trojfill_config_validation_and_hydra_defaults():
    cfg = config()
    TrojFillAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        TrojFillAttack.validate_config(MODEL, {**cfg, 'attacker': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='transform_type'):
        TrojFillAttack.validate_config(MODEL, {**cfg, 'transform_type': 'ROT13'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=trojfill',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.trojfill.attacker.id=test/attacker', 'attacks.trojfill.attacker.provider=attacker-provider',
        ])
    assert composed.attacks.trojfill.name == 'trojfill'
    assert composed.attacks.trojfill.transform_type == 'Caesar'
    assert composed.attacks.trojfill.seed is None
