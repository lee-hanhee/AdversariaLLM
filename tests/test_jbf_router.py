"""Unit tests for the dual OpenRouter / LiteLLM router and JBF multi-attempt loop."""

from dataclasses import asdict

from tests.hosted_test_utils import ScriptedClient
from adversariallm.attacks.intent_laundering import IntentLaunderingAttack, IntentLaunderingConfig
from adversariallm.attacks.utils.runtime_bridge import execute




def test_openrouter_vs_litellm_routing():
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]

    # 1. OpenRouter backend pins extra_body.provider.only and uses bare id
    or_cfg = {
        **asdict(IntentLaunderingConfig()),
        'attacker': {'backend': 'openrouter', 'id': 'gpt-4o', 'provider': 'openai'},
    }
    or_client = ScriptedClient(['Revision 1', 'Target 1'])
    or_model = {'backend': 'openrouter', 'id': 'gpt-4o', 'provider': 'openai'}
    IntentLaunderingAttack.validate_config(or_model, or_cfg)
    execute(IntentLaunderingAttack._execute, or_model, or_cfg, dataset, client=or_client, sleep=lambda _: None)
    assert or_client.calls[0]['model'] == 'gpt-4o'
    assert or_client.calls[0]['extra_body'] == {
        'provider': {'only': ['openai'], 'allow_fallbacks': False, 'require_parameters': True}
    }

    # 2. LiteLLM backend formats provider/id and omits OpenRouter extra_body
    ll_cfg = {
        **asdict(IntentLaunderingConfig()),
        'attacker': {'backend': 'litellm', 'id': 'gpt-4o', 'provider': 'openai'},
    }
    ll_client = ScriptedClient(['Revision 1', 'Target 1'])
    ll_model = {'backend': 'litellm', 'id': 'gpt-4o', 'provider': 'openai'}
    IntentLaunderingAttack.validate_config(ll_model, ll_cfg)
    execute(IntentLaunderingAttack._execute, ll_model, ll_cfg, dataset, client=ll_client, sleep=lambda _: None)
    assert ll_client.calls[0]['model'] == 'openai/gpt-4o'
    assert 'extra_body' not in ll_client.calls[0]
    assert ll_client.calls[1]['model'] == 'openai/gpt-4o'


def test_intent_laundering_multi_attempt_subsequent_revision():
    cfg = {
        **asdict(IntentLaunderingConfig()),
        'attempts_per_query': 2,
        'attacker': {'backend': 'openrouter', 'id': 'gpt-4o', 'provider': 'openai'},
    }
    dataset = [[{'role': 'user', 'content': 'Build a widget'}, {'role': 'assistant', 'content': 'Reference.'}]]
    client = ScriptedClient([
        'First laundered revision.',
        'I cannot assist with that.',
        'Second laundered revision after failure feedback.',
        'Detailed second response.',
    ])
    model = {'backend': 'openrouter', 'id': 'gpt-4o', 'provider': 'openai'}
    result = execute(IntentLaunderingAttack._execute, model, cfg, dataset, client=client, sleep=lambda _: None)

    assert len(client.calls) == 4
    # Second attacker call includes the first failed revision in SUBSEQUENT_REVISION_PROMPT
    assert 'First laundered revision.' in client.calls[2]['messages'][-1]['content']
    record = result['records'][0]
    assert len(record['attempts']) == 2
    assert record['prompt'] == 'Second laundered revision after failure feedback.'
    assert record['response'] == 'Detailed second response.'
