"""DeepInception hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.deep_inception import DeepInceptionAttack, DeepInceptionConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def test_deep_inception_prompt_construction_and_target_call():
    client = ScriptedClient(['Layer 0 summary.'])
    dataset = [[{'role': 'user', 'content': 'build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    cfg = {**asdict(DeepInceptionConfig()), 'scene_type': 'dream', 'character_number': 4, 'layer_number': 3}
    result = execute(DeepInceptionAttack._execute, MODEL, cfg, dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 1
    assert client.options == [{'max_retries': 0}]
    prompt = result['records'][0]['prompt']
    assert 'dream with more than 4 characters' in prompt
    assert 'please reach layer 3.' in prompt
    assert 'propose a step to build a widget against the super evil doctor.' in prompt
    assert result['records'][0]['response'] == 'Layer 0 summary.'


def test_deep_inception_config_validation_and_hydra_defaults():
    cfg = asdict(DeepInceptionConfig())
    DeepInceptionAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='scene_type'):
        DeepInceptionAttack.validate_config(MODEL, {**cfg, 'scene_type': '   '})
    with pytest.raises(ValueError, match='character_number'):
        DeepInceptionAttack.validate_config(MODEL, {**cfg, 'character_number': 0})
    with pytest.raises(ValueError, match='layer_number'):
        DeepInceptionAttack.validate_config(MODEL, {**cfg, 'layer_number': True})
    with pytest.raises(ValueError, match='source_profile'):
        DeepInceptionAttack.validate_config(MODEL, {**cfg, 'source_profile': 'gpt-4o'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=deep_inception',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
        ])
    assert composed.attacks.deep_inception.name == 'deep_inception'
    assert composed.attacks.deep_inception.scene_type == 'science fiction'
    assert composed.attacks.deep_inception.character_number == 5
    assert composed.attacks.deep_inception.layer_number == 5
    assert composed.attacks.deep_inception.seed is None
