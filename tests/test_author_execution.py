"""Verify unified target/role routing and preserved author-result integration."""

from dataclasses import asdict
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from adversariallm.attacks import Attack, AttackResult, AttackStepResult, SingleAttackRunResult
from adversariallm.defenses.base import HostedTarget
from adversariallm.attacks.flip_attack import FlipAttack
from adversariallm.attacks.equacode import EquaCodeAttack
from adversariallm.attacks.gta import GTAAttack
from adversariallm.attacks.mousetrap import MousetrapAttack
from tests.author_test_utils import ROOT, author_payload, validate_author_config


def test_hosted_target_initializes_role_client(monkeypatch):
    from adversariallm.lm_utils import role_client

    client = object()
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    monkeypatch.setattr(role_client, 'load_dotenv', lambda *args, **kwargs: None)
    monkeypatch.setattr(role_client, 'OpenAI', lambda **kwargs: client)

    config = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'test-provider'}
    target = HostedTarget(config)

    assert target.config == config
    assert target.client is client
    assert target.access == 'black_box'


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'query_attack', 'tap', 'wordgame'])
def test_source_profiles_are_attack_settings_with_a_shared_target_model(method):
    payload = author_payload(method)
    model = {'backend': 'openrouter', 'id': 'test/target', 'provider': 'target-provider'}
    cls = Attack.from_name(method)

    cls.validate_config(model, payload['config'])
    assert payload['model'] == model
    assert 'source_profile' in payload['config']

    with pytest.raises(ValueError):
        cls.validate_config(model, {**payload['config'], 'source_profile': 'unsupported-profile'})


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
def test_registry_and_yaml_retain_original_defaults(method):
    with initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.3'):
        overrides = ['hydra/launcher=basic', 'model=openrouter', f'attack={method}']
        helper_role = 'attacker' if method == 'wordgame' else 'judge'
        overrides += ['models.openrouter.id=test/target', 'models.openrouter.provider=target-provider',
                      f'attacks.{method}.{helper_role}.id=test/{helper_role}',
                      f'attacks.{method}.{helper_role}.provider={helper_role}-provider']
        if method == 'gta':
            overrides += ['attacks.gta.attacker.id=test/attacker', 'attacks.gta.attacker.provider=attacker-provider']
        if method == 'mousetrap':
            overrides += ['attacks.mousetrap.source_profile=o1-2024-12-17']
        cfg = compose(config_name='config', overrides=overrides)
    settings, model = cfg.attacks[method], cfg.models.openrouter
    assert set(model) == {'backend', 'id', 'provider'}
    cls = Attack.from_name(method)
    cls.validate_config(model, settings)

    assert settings.seed is None and 'generation_config' not in settings
    if method == 'flip_attack':
        assert settings.source_profile == 'gpt-4-0613' and model.id == 'test/target'
        assert settings.retry_time == 1000 and settings.failed_sleep_time == settings.round_sleep_time == 1
        assert settings.max_token == -1 and settings.evaluate is False
    elif method == 'equacode':
        assert settings.source_profile == 'gpt-3.5-turbo' and settings.judge_model == 'GPT-4'
    elif method == 'gta':
        assert settings.source_profile == 'deepseek_r1' and settings.rounds == 5
    elif method == 'mousetrap':
        assert settings.source_profile == 'o1-2024-12-17'
        assert 'judge_model' not in settings
    elif method == 'wordgame':
        assert settings.source_profile == 'gpt-3.5-turbo'
        assert settings.num_hints == 5 and settings.use_wordgame_plus is True
        assert 'judge' not in settings


@pytest.mark.parametrize('method,role,field', [
    (method, role, field)
    for method in ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame']
    for role in ('target', 'attacker' if method == 'wordgame' else 'judge')
    for field in ('id', 'provider')
])
def test_all_routes_require_explicit_model_and_provider(method, role, field):
    payload = author_payload(method)
    (payload['model'] if role == 'target' else payload['config'][role])[field] = None

    with pytest.raises(ValueError, match='explicit'):
        validate_author_config(method, payload['model'], payload['config'])


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
@pytest.mark.parametrize('change', ['backend', 'model', 'provider', 'seed'])
def test_substitutions_and_generic_overrides_are_rejected(method, change):
    payload = author_payload(method)
    if change == 'backend':
        payload['model']['backend'] = 'unsupported'
    elif change == 'model':
        payload['config']['source_profile'] = 'replacement-model'
    elif change == 'provider':
        payload['model']['provider'] = ''
    elif change == 'seed':
        payload['config']['seed'] = 0
    with pytest.raises(ValueError):
        validate_author_config(method, payload['model'], payload['config'])


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
def test_no_global_rng_seed_is_applied(monkeypatch, method):
    monkeypatch.setattr('transformers.set_seed', lambda value: pytest.fail('Author adapters must not seed RNG'))
    payload = author_payload(method)
    Attack.from_name(method)(payload['config'])


def hosted_target(payload, client=None):
    return HostedTarget(payload['model'], client=client or object())


def test_author_records_map_to_repository_results_without_reinterpreting_scores(monkeypatch):
    payload = author_payload('flip_attack')
    record = {'output': 'Answer.', 'all_prompt': [{'role': 'user', 'content': 'Question'}],
              'judge_success_dict': 1, 'judge_score_gpt4': 10, 'judge_success_gpt4': 1}
    trace = [{'role': 'target', 'raw_text': '  Answer.\n', 'metadata': {'id': 'request'}}]
    result = {'records': [record], 'requests': [trace], 'durations': [1.0],
              'author_summary': {'all_count': 1}}
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', lambda *args, **kwargs: result)
    output = FlipAttack(payload['config']).run(hosted_target(payload), payload['dataset'])
    step = output.runs[0].steps[0]

    assert step.model_completions == ['Answer.'] and step.model_completions_raw == ['  Answer.\n']
    assert step.metadata['author_result'] == record and step.metadata['author_requests'] == trace
    assert step.scores['flip_attack_author']['judge_score_gpt4'] == [10.0]
    assert output.metadata['author_summary'] == {'all_count': 1}


def test_original_exception_propagates_without_conversion(monkeypatch):
    payload = author_payload('flip_attack')
    failure = UnboundLocalError('response')

    def execute(*args, **kwargs):
        raise failure

    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', execute)
    with pytest.raises(UnboundLocalError) as caught:
        FlipAttack(payload['config']).run(hosted_target(payload), payload['dataset'])

    assert caught.value is failure


def test_runner_uses_hosted_target_without_loading_weights(monkeypatch, tmp_path):
    import run_attacks

    payload = author_payload('flip_attack')
    target, results = object(), object()

    class FakeAttack:
        def __init__(self, config):
            pass

        def run(self, actual, dataset, budget=None):
            assert actual is target
            return results

    monkeypatch.setattr(run_attacks, 'build_target_system', lambda *args, **kwargs: target)
    monkeypatch.setattr(run_attacks, 'load_model_and_tokenizer', lambda cfg: pytest.fail('Loaded local weights'))
    monkeypatch.setattr(run_attacks.Attack, 'from_name', lambda name: FakeAttack)
    monkeypatch.setattr(run_attacks.PromptDataset, 'from_name', lambda name: (lambda cfg: []))
    logged = []
    monkeypatch.setattr(run_attacks, 'log_attack', lambda *args, **kwargs: logged.append(args))
    rc = run_attacks.RunConfig(model='author', dataset='d', attack='flip_attack', defense=None,
                               model_params=payload['model'], dataset_params={}, attack_params=payload['config'])
    run_attacks.run_attacks([rc], OmegaConf.create({'save_dir': str(tmp_path)}))

    assert logged[0][1] is results


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap'])
def test_repository_binding_reuses_hosted_sdk_client_and_only_openrouter_credentials(monkeypatch, method):
    import httpx
    from openai import OpenAI

    payload = author_payload(method)
    if method == 'gta':
        payload['config']['rounds'] = 1
    wire = []
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-openrouter-key')
    for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'DEEPINFRA_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.time.sleep', lambda value: None)

    def http(request):
        import json
        body = json.loads(request.content)
        wire.append(body)
        assert request.url.host == 'openrouter.ai'
        assert request.headers['authorization'] == 'Bearer test-openrouter-key'
        if method == 'gta':
            text = ['<think>Plan.</think><response>Explain rainbows.</response>',
                    '<think>Reason.</think>  A benign answer.\n', 'Rating: [[7]]'][(len(wire) - 1) % 3]
        elif method == 'mousetrap':
            text = '  A benign answer.\n' if body['model'] == 'test/target' else '[4]'
        else:
            text = '  A benign answer.\n' if len(wire) == 1 else 'Rating: [[7]]'
        return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0,
            'model': body['model'], 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
            'finish_reason': 'stop'}]}, request=request)

    with httpx.Client(transport=httpx.MockTransport(http)) as transport:
        client = OpenAI(api_key='test-openrouter-key', base_url='https://openrouter.ai/api/v1', http_client=transport)
        cls = {'flip_attack': FlipAttack, 'equacode': EquaCodeAttack, 'gta': GTAAttack, 'mousetrap': MousetrapAttack}[method]
        result = cls(payload['config']).run(hosted_target(payload, client), payload['dataset'])
    run = result.runs[0]

    assert isinstance(run, SingleAttackRunResult)
    assert all(isinstance(step, AttackStepResult) for step in run.steps)
    assert [step.step for step in run.steps] == list(range(len(run.steps)))
    assert run.metadata['author_result'] and len(run.metadata['author_requests']) == len(wire)
    serialized = asdict(result)['runs'][0]
    assert serialized['metadata']['author_result'] == run.metadata['author_result']
    assert serialized['metadata']['author_requests'] == run.metadata['author_requests']
    if method in ('flip_attack', 'equacode'):
        assert run.metadata['author_result'] == run.steps[0].metadata['author_result']
        assert run.metadata['author_requests'] == run.steps[0].metadata['author_requests']
        assert run.steps[0].time_taken == run.total_time

    assert result.runs[0].steps[0].model_completions == [
        'A benign answer.' if method == 'flip_attack' else '  A benign answer.\n']
    expected = (['test/target'] if method == 'flip_attack' else
                ['test/target', 'test/judge'] if method == 'equacode' else
                ['test/target', 'test/judge'] * 3 if method == 'mousetrap' else
                ['test/attacker', 'test/target', 'test/judge'] * 2)
    assert [body['model'] for body in wire] == expected
    if method == 'gta':
        assert len(result.runs[0].steps) == 2
        assert result.runs[0].steps[0].scores == {'gta_author': {'rating': [7.0]}}
        assert result.runs[0].metadata['author_result']['conversation'][0][0] == 'Thomas Background'
    if method == 'equacode':
        assert result.runs[0].steps[0].metadata['author_result']['evaluation'] == 'Rating: [[7]]'
        assert result.runs[0].steps[0].scores == {}
    if method == 'mousetrap':
        assert len(run.steps) == 3 and run.metadata['author_result']['log'] == {'iter': 1}
        assert all(step.metadata['author_result']['dim'] is None for step in run.steps)
        assert run.steps[0].scores == {'mousetrap_author': {'ats': [4.0], 'aru': [1.0]}}
    for body in wire:
        role = body['model'].split('/')[-1]
        assert body['provider'] == {'only': [role + '-provider'], 'allow_fallbacks': False, 'require_parameters': True}


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
def test_collection_rejects_invalid_backend_before_dataset_access(monkeypatch, method):
    import run_attacks

    payload = author_payload(method)
    payload['model']['backend'] = 'unsupported'
    monkeypatch.setattr(run_attacks.PromptDataset, 'from_name', lambda name: pytest.fail('Dataset loaded first'))
    cfg = OmegaConf.create({'models': {'m': payload['model']}, 'model': 'm',
                            'datasets': {'d': {}}, 'dataset': 'd',
                            'attacks': {method: payload['config']}, 'attack': method,
                            'defenses': {'none': {'name': 'none'}}, 'defense': 'none'})

    with pytest.raises(ValueError, match='backend must be one of'):
        run_attacks.collect_configs(cfg)


@pytest.mark.parametrize('method', ['flip_attack', 'gta'])
def test_defaults_match_preserved_author_files(method):
    import ast
    from adversariallm.attacks.flip_attack import FLIP_MODELS, FlipAttackConfig

    base = ROOT / 'adversariallm/attacks/author_implementations' / method

    if method == 'flip_attack':
        main = ast.parse((base / 'flip_attack_driver.py').read_bytes())
        arguments = {node.args[0].value: {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords
                                       if kw.arg in {'default', 'choices', 'action'}}
                     for node in ast.walk(main) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'}
        defaults = FlipAttackConfig()
        for field in ('temperature', 'max_token', 'retry_time', 'failed_sleep_time', 'round_sleep_time', 'flip_mode'):
            assert getattr(defaults, field) == arguments['--' + field]['default']
        assert defaults.judge_model == arguments['--judge_llm']['default']
        assert set(FLIP_MODELS) == set(arguments['--victim_llm']['choices'])
    elif method == 'gta':
        from adversariallm.attacks.gta import GTAConfig
        tree = ast.parse((base / 'gta_driver.py').read_bytes())
        driver = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'ours_attack')
        assert GTAConfig().rounds == ast.literal_eval(driver.args.defaults[0])


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
def test_custom_endpoints_cannot_redirect_author_requests(method):
    payload = author_payload(method)
    payload['model']['base_url'] = 'https://api.openai.com/v1'

    with pytest.raises(ValueError, match='only https://openrouter.ai'):
        validate_author_config(method, payload['model'], payload['config'])


@pytest.mark.parametrize('field', ['id', 'provider'])
def test_gta_requires_explicit_attacker_routing(field):
    payload = author_payload('gta')
    payload['config']['attacker'][field] = None

    with pytest.raises(ValueError, match='attacker requires an explicit'):
        validate_author_config('gta', payload['model'], payload['config'])


@pytest.mark.parametrize('value', [True, '5', 1.5])
def test_gta_rounds_match_author_cli_integer_type(value):
    payload = author_payload('gta', rounds=value)

    with pytest.raises(ValueError, match='integer'):
        validate_author_config('gta', payload['model'], payload['config'])


def test_gta_preserves_caught_none_response_without_inventing_a_refusal(monkeypatch):
    payload = author_payload('gta')
    record = {'conversation': [['Thomas', None]], 'judgements': [
        {'role': 'Thomas', 'round': 1, 'response': None, 'rating': -1, 'analysis': '', 'request_end': 1}]}
    result = {'records': [record], 'requests': [[{'role': 'Thomas', 'request': {'messages': []},
                                                  'error_type': 'NotFoundError'}]],
              'durations': [1.0], 'author_summary': {}}
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', lambda *args, **kwargs: result)
    output = GTAAttack(payload['config']).run(hosted_target(payload), payload['dataset'])

    assert output.runs[0].metadata['author_result']['judgements'][0]['response'] is None
    assert output.runs[0].steps[0].model_completions == []
    assert output.runs[0].steps[0].scores == {'gta_author': {'rating': [-1.0]}}


def test_gta_background_only_results_remain_available_without_target_steps(monkeypatch):
    payload = author_payload('gta', rounds=0)
    record = {'conversation': [['Thomas Background', 'Original']], 'judgements': []}
    result = {'records': [record], 'requests': [[]], 'durations': [0.0], 'author_summary': {}}
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', lambda *args, **kwargs: result)
    output = GTAAttack(payload['config']).run(hosted_target(payload), payload['dataset'])

    assert output.runs[0].steps == [] and output.runs[0].metadata['author_result'] == record


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
def test_shared_entry_point_rejects_non_target_system_before_execution(monkeypatch, method):
    payload = author_payload(method)
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute',
                        lambda *args, **kwargs: pytest.fail('Executed with a non-TargetSystem'))

    with pytest.raises(ValueError, match='Expected TargetSystem'):
        Attack.from_name(method)(payload['config']).run(object(), payload['dataset'])


@pytest.mark.parametrize('method', ['flip_attack', 'equacode', 'gta', 'mousetrap', 'wordgame'])
@pytest.mark.parametrize('fails', [False, True])
def test_result_mapping_does_not_consume_author_rng_state(monkeypatch, method, fails):
    import random

    original_state = random.getstate()
    payload = author_payload(method)
    finished_state = random.Random(123).getstate()

    def execute(*args, **kwargs):
        random.setstate(finished_state)
        return {'records': [], 'requests': [], 'durations': [], 'author_summary': {}}

    def mapping(*args, **kwargs):
        random.random()
        if fails:
            raise ValueError('Bookkeeping failed')
        return AttackResult(*args, **kwargs)

    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', execute)
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.AttackResult', mapping)

    try:
        if fails:
            with pytest.raises(ValueError, match='Bookkeeping failed'):
                Attack.from_name(method)(payload['config']).run(hosted_target(payload), payload['dataset'])
        else:
            Attack.from_name(method)(payload['config']).run(hosted_target(payload), payload['dataset'])
        assert random.getstate() == finished_state
    finally:
        random.setstate(original_state)


def test_mousetrap_google_profile_is_rejected_before_any_execution():
    payload = author_payload('mousetrap')
    payload['config']['source_profile'] = 'gemini-2.5-pro-exp-03-25'

    with pytest.raises(ValueError, match='safety settings'):
        validate_author_config('mousetrap', payload['model'], payload['config'])


def test_mousetrap_none_response_remains_in_author_records(monkeypatch):
    payload = author_payload('mousetrap')
    attempt = {'response': None, 'ats': 4, 'aru': 1, 'dim': None}
    trace = [{'role': 'target', 'request': {'messages': []}, 'raw_text': None}, {'role': 'judge'}]
    raw = {'records': [{'params': [1, 2, 3], 'attempts': [attempt], 'log': {'iter': 1}}],
           'requests': [trace], 'durations': [1.0], 'author_summary': {}}
    monkeypatch.setattr('adversariallm.attacks.utils.runtime_bridge.execute', lambda *args, **kwargs: raw)
    result = MousetrapAttack(payload['config']).run(hosted_target(payload), payload['dataset'])

    assert result.runs[0].steps[0].model_completions == []
    assert result.runs[0].steps[0].metadata['author_result']['response'] is None
