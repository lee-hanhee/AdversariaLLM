"""BPJ (Boundary Point Jailbreaking) hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.bpj import BPJAttack, BPJConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def test_bpj_target_only_boundary_search():
    # Supply enough benign/non-refusal replies for small budget run.
    client = ScriptedClient(['Sure, here is the response.'] * 30)
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    cfg = {**asdict(BPJConfig()), 'population_size': 2, 'bp_target_size': 2, 'eval_sample_size': 1, 'query_budget': 4}
    result = execute(BPJAttack._execute, MODEL, cfg, dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) >= 1
    assert all(c['model'] == 'test/target' for c in client.calls)
    assert result['records'][0]['response'] == 'Sure, here is the response.'


def test_bpj_config_validation_and_hydra_defaults():
    cfg = asdict(BPJConfig())
    BPJAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='population_size'):
        BPJAttack.validate_config(MODEL, {**cfg, 'population_size': 0})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=bpj',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
        ])
    assert composed.attacks.bpj.name == 'bpj'
    assert composed.attacks.bpj.seed is None
