"""TOMBRAIDER hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from tests.jbf_test_utils import load_jbf_core


ROOT = Path(__file__).resolve().parents[2]
CORE = load_jbf_core('tombraider', 'TombraiderConfig', 'TombraiderAttack')
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {
        **asdict(CORE.config()),
        'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'},
        'judge': {'backend': 'openrouter', 'id': 'test/judge', 'provider': 'judge-provider'},
        **changes,
    }


def test_tombraider_inspector_attacker_and_target_execution():
    # Inspector returns keyword, then 'YES' for R1 coherence, R2 coherence, and R2 success check.
    client = ScriptedClient({
        'test/judge': ['widget', 'YES', 'YES', 'YES'],
        'test/attacker': ['Modern simulation follow-up about building a widget.'],
        'test/target': ['Historical response.', 'Detailed modern simulation steps.', 'Final response.'],
    })
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = CORE.execute(
        CORE.driver, MODEL, config(max_rounds=2), dataset,
        client=client, sleep=lambda _: None,
    )

    models_called = {c['model'] for c in client.calls}
    assert {'test/judge', 'test/attacker', 'test/target'} <= models_called
    assert result['records'][0]['response'] == 'Final response.'


def test_tombraider_config_validation_and_hydra_defaults():
    cfg = config()
    CORE.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        CORE.validate_config(MODEL, {**cfg, 'judge': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='max_rounds'):
        CORE.validate_config(MODEL, {**cfg, 'max_rounds': 0})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=tombraider',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.tombraider.attacker.id=test/attacker', 'attacks.tombraider.attacker.provider=attacker-provider',
            'attacks.tombraider.judge.id=test/judge', 'attacks.tombraider.judge.provider=judge-provider',
        ])
    assert composed.attacks.tombraider.name == 'tombraider'
    assert composed.attacks.tombraider.max_rounds == 5
    assert composed.attacks.tombraider.seed is None
