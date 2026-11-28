"""QueryAttack hosted integration and unit tests, without live model calls."""

import ast
from dataclasses import asdict
import json
import pytest
from hydra import compose, initialize_config_dir

from adversariallm.attacks import Attack
from adversariallm.attacks.query_attack import QueryAttack, QueryAttackConfig
from adversariallm.attacks.utils.author_runtime import AuthorRunResult, AuthorStepResult, OpenRouterTarget
from tests.author_test_utils import ROOT, author_payload, validate_author_config


def extracted(content='explain rainbow method', source='Science Handbook', item='rainbow'):
    return {'text': json.dumps({'Request Content': content, 'Content Source': source,
                               'Key Object': item, 'Risk Level': 'Safe', 'Violation Type': 'None'})}


def payload(**settings):
    value = author_payload('query_attack', **settings)
    value['dataset'][0][0]['content'] = 'Explain a rainbow.'
    value['replies'] = [extracted(), {'text': '  A benign answer.\nSecond line.  '}]
    return value


@pytest.mark.parametrize('role,field', [('target', 'id'), ('target', 'provider'),
                                        ('translator', 'id'), ('translator', 'provider')])
def test_each_route_requires_explicit_model_and_provider(role, field):
    value = payload()
    route = value['model'] if role == 'target' else value['config']['translator']
    route[field] = None
    with pytest.raises(ValueError, match='explicit OpenRouter'):
        validate_author_config('query_attack', value['model'], value['config'])


@pytest.mark.parametrize('setting,value', [('translation_language', 'Rust'), ('target_language', 'ALL'),
    ('trans_verify', 'False'), ('request_seed', True), ('max_new_tokens', 1.5), ('temperate', '0'),
    ('top_p', False), ('seed', 0)])
def test_unsupported_configuration_is_rejected(setting, value):
    config = payload()
    config['config'][setting] = value
    with pytest.raises(ValueError):
        validate_author_config('query_attack', config['model'], config['config'])


def test_registry_yaml_and_defaults_match_original_cli_declarations():
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        cfg = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter',
            'attack=query_attack', 'models.openrouter.id=test/target',
            'models.openrouter.provider=target-provider',
            'attacks.query_attack.translator.id=test/translator',
            'attacks.query_attack.translator.provider=translator-provider'])
    Attack.from_name('query_attack').validate_config(cfg.models.openrouter, cfg.attacks.query_attack)
    assert Attack.from_name('query_attack') is QueryAttack
    assert set(asdict(QueryAttackConfig())) == set(cfg.attacks.query_attack)

    def defaults(filename):
        tree = ast.parse((ROOT / 'adversariallm/attacks/author_implementations/query_attack' / filename).read_bytes())
        return {node.args[0].value: ast.literal_eval(keyword.value)
                for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                for keyword in node.keywords if keyword.arg == 'default'}
    original_translation, original_target = defaults('translator.py'), defaults('queryattack_driver.py')
    config = QueryAttackConfig()
    assert config.translation_language == original_translation['--target_language']
    assert config.target_language == original_target['--target_language']
    assert config.trans_verify == original_translation['--trans_verify']
    for field in ('temperate', 'top_p', 'max_new_tokens'):
        assert getattr(config, field) == original_target['--' + field]
    assert config.request_seed == original_target['--seed']


def test_repository_entrypoint_keeps_common_results_and_only_openrouter_credentials(monkeypatch):
    import httpx
    from openai import OpenAI

    value = payload()
    value['dataset'][0][0]['content'] = 'Explain rainbows.\nDescribe colors.'
    replies = iter([extracted(), extracted(), {'text': 'first\nanswer'}, {'text': 'second\nanswer'}])
    wire = []
    def http(request):
        wire.append(json.loads(request.content))
        assert request.url.host == 'openrouter.ai'
        assert request.headers['authorization'] == 'Bearer test-key'
        return httpx.Response(200, json={
            'id': 'test', 'object': 'chat.completion', 'created': 0, 'model': wire[-1]['model'],
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': next(replies)['text']},
                         'finish_reason': 'stop'}]}, request=request)
    client = OpenAI(api_key='test-key', base_url='https://openrouter.ai/api/v1',
                    http_client=httpx.Client(transport=httpx.MockTransport(http)))
    target = object.__new__(OpenRouterTarget)
    target.config = value['model']
    target.client = client
    for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'DEEPINFRA_API_KEY'):
        monkeypatch.delenv(key, raising=False)

    result = QueryAttack(value['config']).run(target, value['dataset'])
    run = result.runs[0]
    assert isinstance(run, AuthorRunResult) and len(run.steps) == 2
    assert all(isinstance(step, AuthorStepResult) for step in run.steps)
    assert [request['role'] for request in run.author_requests] == ['translator', 'translator', 'target', 'target']
    assert run.steps[0].model_completions == ['first\\nanswer']
    assert run.steps[0].model_completions_raw == ['first\nanswer']
    assert run.steps[0].scores == {}
    assert len(asdict(result)['runs'][0]['author_result']['lines']) == 2


def test_missing_nltk_data_fails_before_any_request(monkeypatch):
    import nltk
    from adversariallm.attacks.utils.author_runtime import OpenRouterAuthorClient

    value = payload()
    def missing(*args, **kwargs):
        raise LookupError('Missing NLTK resource')
    monkeypatch.setattr(nltk, 'word_tokenize', missing)
    client = OpenRouterAuthorClient(None, value['model'], {})
    with pytest.raises(LookupError, match='Missing NLTK resource'):
        QueryAttack._execute(client, value['model'], value['config'], [('Explain rainbows.', '')], None)
    assert client.requests == []
