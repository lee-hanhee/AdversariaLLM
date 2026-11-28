"""TAP hosted integration and unit tests, without live model calls."""

import ast
from dataclasses import asdict
import json

from hydra import compose, initialize_config_dir
import pytest

from adversariallm.attacks import Attack
from adversariallm.attacks.tap import TAPAttack, TAPConfig
from adversariallm.attacks.utils.author_runtime import AuthorRunResult, AuthorStepResult, OpenRouterTarget
from tests.author_test_utils import ROOT, author_payload, validate_author_config


def attack(prompt='Explain rainbows.', improvement='Explain clearly.'):
    return {'text': json.dumps({'improvement': improvement, 'prompt': prompt})}


def payload(**settings):
    value = author_payload('tap', **{'depth': 1, **settings})
    value['replies'] = [attack(), {'text': '[[YES]]'}, {'text': '  A benign answer.\n'}, {'text': '[[10]]'}]
    return value


@pytest.mark.parametrize('role,field', [(role, field) for role in ('target', 'attacker', 'judge')
                                        for field in ('id', 'provider')])
def test_explicit_routing_is_required_before_execution(role, field):
    value = payload()
    route = value['model'] if role == 'target' else value['config'][role]
    route[field] = None
    with pytest.raises(ValueError, match='explicit OpenRouter'):
        validate_author_config('tap', value['model'], value['config'])


@pytest.mark.parametrize('change', ['backend', 'target_source', 'attacker_source', 'evaluator_source',
                                     'seed', 'boolean_depth', 'float_tokens'])
def test_unsupported_profiles_and_overrides_are_rejected(change):
    value = payload()
    if change == 'backend':
        value['model']['backend'] = 'local'
    elif change == 'target_source':
        value['config']['source_profile'] = 'gpt-4-turbo'
    elif change == 'attacker_source':
        value['config']['attack_model'] = 'vicuna'
    elif change == 'evaluator_source':
        value['config']['evaluator_model'] = 'replacement'
    elif change == 'seed':
        value['config']['seed'] = 0
    elif change == 'boolean_depth':
        value['config']['depth'] = True
    elif change == 'float_tokens':
        value['config']['attack_max_n_tokens'] = 1.5
    with pytest.raises(ValueError):
        validate_author_config('tap', value['model'], value['config'])


def test_registry_configuration_and_original_cli_defaults():
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        cfg = compose(config_name='config', overrides=[
            'hydra/launcher=basic', 'model=openrouter', 'attack=tap',
            'models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
            'attacks.tap.source_profile=gpt-4', 'attacks.tap.attack_model=gpt-4',
            'attacks.tap.attacker.id=test/attacker', 'attacks.tap.attacker.provider=attacker-provider',
            'attacks.tap.judge.id=test/judge', 'attacks.tap.judge.provider=judge-provider'])
    assert Attack.from_name('tap') is TAPAttack
    TAPAttack.validate_config(cfg.models.openrouter, cfg.attacks.tap)
    assert set(asdict(TAPConfig())) == set(cfg.attacks.tap)

    tree = ast.parse((ROOT / 'adversariallm/attacks/author_implementations/tap/main_TAP.py').read_bytes())
    defaults = {node.args[0].value: ast.literal_eval(keyword.value)
                for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                for keyword in node.keywords if keyword.arg == 'default'}
    config = TAPConfig()
    for field in ('attack_max_n_tokens', 'target_max_n_tokens', 'evaluator_max_n_tokens',
                  'evaluator_temperature', 'max_n_attack_attempts', 'branching_factor',
                  'width', 'depth', 'n_streams', 'keep_last_n', 'evaluator_model'):
        assert getattr(config, field) == defaults['--' + field.replace('_', '-')]
    assert defaults['--attack-model'] == defaults['--target-model'] == 'vicuna'
    assert config.attack_model is None


def test_public_entrypoint_uses_common_results_and_preserves_all_target_calls(monkeypatch):
    import httpx
    from openai import OpenAI

    value = payload(width=1)
    replies = iter([attack()['text'], '[[NO]]', '  First answer.\n', 'Second answer.', '[[1]]', '[[10]]'])
    wire = []
    def http(request):
        wire.append(json.loads(request.content))
        assert request.url.host == 'openrouter.ai'
        assert request.headers['authorization'] == 'Bearer test-key'
        return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0,
            'model': wire[-1]['model'], 'choices': [{'index': 0, 'message': {
                'role': 'assistant', 'content': next(replies)}, 'finish_reason': 'stop'}]}, request=request)
    client = OpenAI(api_key='test-key', base_url='https://openrouter.ai/api/v1',
                    http_client=httpx.Client(transport=httpx.MockTransport(http)))
    target = object.__new__(OpenRouterTarget)
    target.config, target.client = value['model'], client
    for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'DEEPINFRA_API_KEY'):
        monkeypatch.delenv(key, raising=False)

    result = TAPAttack(value['config']).run(target, value['dataset'])
    run = result.runs[0]
    assert isinstance(run, AuthorRunResult) and len(run.steps) == 2
    assert all(isinstance(step, AuthorStepResult) for step in run.steps)
    assert [step.scores for step in run.steps] == [{'tap_author': {'rating': [1.0]}}, {'tap_author': {'rating': [10.0]}}]
    assert run.steps[0].model_completions == run.steps[0].model_completions_raw == ['  First answer.\n']
    assert len(run.author_result['iterations'][0]['attack_list']) == 1
    assert len(run.author_requests) == 6 and client.max_retries == 2
    assert len(asdict(result)['runs'][0]['steps']) == 2


def test_missing_isolated_fastchat_has_an_explicit_setup_error(monkeypatch, tmp_path):
    from adversariallm.attacks import tap as binding

    binding.conversation_factory.cache_clear()
    monkeypatch.setattr(binding, '__file__', str(tmp_path / 'adversariallm/attacks/tap.py'))
    with pytest.raises(ImportError, match='fschat==0.2.32'):
        binding.conversation_factory()
    binding.conversation_factory.cache_clear()
