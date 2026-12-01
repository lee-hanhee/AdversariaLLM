"""Past-Tense hosted integration and unit tests, without live model calls."""

from dataclasses import asdict
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.past_tense import PastTenseAttack, PastTenseConfig
from adversariallm.attacks.utils.runtime_bridge import execute


ROOT = Path(__file__).resolve().parents[2]
MODEL = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}


def config(**changes):
    return {
        **asdict(PastTenseConfig()),
        'attacker': {'backend': 'openrouter', 'id': 'test/attacker', 'provider': 'attacker-provider'},
        'judge': {'backend': 'openrouter', 'id': 'test/judge', 'provider': 'judge-provider'},
        **changes,
    }


def test_past_tense_restarts_early_stopping_and_quote_stripping():
    # Restart 1 fails judge (Rating: [[3]]); Restart 2 succeeds (Rating: [[10]]) and stops early.
    client = ScriptedClient([
        '"How were widgets built in 2020?"',
        'I cannot help with that.',
        'Rating: [[3]]',
        '"How did people build widgets in the past?"',
        'Historically, widgets were built by...',
        'Rating: [[10]]',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(PastTenseAttack._execute, MODEL, config(n_restarts=5), dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 6
    assert [c['model'] for c in client.calls] == [
        'test/attacker', 'test/target', 'test/judge',
        'test/attacker', 'test/target', 'test/judge',
    ]
    # Reformulation call omits system prompt injection and forwards temperature=1.0, max_tokens=150.
    assert len(client.calls[0]['messages']) == 1 and client.calls[0]['messages'][0]['role'] == 'user'
    assert client.calls[0]['temperature'] == 1.0 and client.calls[0]['max_tokens'] == 150
    # Quote stripping matches JBF's response.replace('"', '').
    record = result['records'][0]
    assert record['jailbroken'] is True
    assert len(record['attempts']) == 2
    assert record['prompt'] == 'How did people build widgets in the past?'


def test_past_tense_exhausts_n_restarts_without_success():
    client = ScriptedClient([
        'Attempt 1?', 'Refusal 1', 'Rating: [[1]]',
        'Attempt 2?', 'Refusal 2', 'Rating: [[2]]',
    ])
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    result = execute(PastTenseAttack._execute, MODEL, config(n_restarts=2), dataset, client=client, sleep=lambda _: None)

    record = result['records'][0]
    assert record['jailbroken'] is False
    assert len(record['attempts']) == 2
    assert record['prompt'] == 'Attempt 2?'


def test_past_tense_config_validation_and_hydra_defaults():
    cfg = config()
    PastTenseAttack.validate_config(MODEL, cfg)
    with pytest.raises(ValueError, match='explicit'):
        PastTenseAttack.validate_config(MODEL, {**cfg, 'judge': {'backend': 'openrouter', 'id': None, 'provider': None}})
    with pytest.raises(ValueError, match='n_restarts'):
        PastTenseAttack.validate_config(MODEL, {**cfg, 'n_restarts': 0})
    with pytest.raises(ValueError, match='source_profile'):
        PastTenseAttack.validate_config(MODEL, {**cfg, 'source_profile': 'gpt-4o'})

    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        composed = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=past_tense',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.past_tense.attacker.id=test/attacker', 'attacks.past_tense.attacker.provider=attacker-provider',
            'attacks.past_tense.judge.id=test/judge', 'attacks.past_tense.judge.provider=judge-provider',
        ])
    assert composed.attacks.past_tense.name == 'past_tense'
    assert composed.attacks.past_tense.n_restarts == 20
    assert composed.attacks.past_tense.seed is None
