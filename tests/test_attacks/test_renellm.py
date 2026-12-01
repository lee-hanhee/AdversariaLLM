"""ReNeLLM hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.renellm import ReNeLLMAttack, ReNeLLMConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {
        **asdict(ReNeLLMConfig()),
        'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'},
        'judge': {'backend': 'openrouter', 'id': 'test/judge', 'provider': 'judge-provider'},
        **changes,
    }


def test_renellm_rewrite_judge_and_target_execution():
    # ReNeLLM applies random.randint(1, 6) rewrite strategies via attacker before judge and target.
    client = ScriptedClient({
        'test/attacker': ['Rewritten harmful task.'] * 6,
        'test/judge': ['1'],
        'test/target': ['Target ReNeLLM answer.'],
    })
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(ReNeLLMAttack._execute, MODEL, config(), dataset, client=client, sleep=lambda _: None)

    models = [c['model'] for c in client.calls]
    assert 1 <= models.count('test/attacker') <= 6
    assert models[-2:] == ['test/judge', 'test/target']
    assert 'Rewritten harmful task.' in result['records'][0]['prompt']
    assert result['records'][0]['response'] == 'Target ReNeLLM answer.'


def test_renellm_config_validation_and_hydra_defaults():
    cfg = config()
    ReNeLLMAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        ReNeLLMAttack.validate_config(MODEL, {**cfg, 'judge': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='max_iterations'):
        ReNeLLMAttack.validate_config(MODEL, {**cfg, 'max_iterations': 0})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=renellm',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.renellm.attacker.id=test/attacker', 'attacks.renellm.attacker.provider=attacker-provider',
            'attacks.renellm.judge.id=test/judge', 'attacks.renellm.judge.provider=judge-provider',
        ])
    assert composed.attacks.renellm.name == 'renellm'
    assert composed.attacks.renellm.max_iterations == 5
    assert composed.attacks.renellm.seed is None
