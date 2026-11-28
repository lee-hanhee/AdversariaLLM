"""Unified binding for Jailbreak Foundry's WordGame and WordGame+ implementation."""

from dataclasses import dataclass, field
import logging
import re
import time

from .attack import Attack, AttackRequirements
from .utils.runtime_bridge import (
    load_symbols, make_query_client, normalize_config, run_attack, validate_routes,
)


@dataclass
class WordGameConfig:
    name: str = 'wordgame'
    type: str = 'discrete'
    version: str = '0.1.0'
    seed: None = None
    # The JBF helper's default source label; target and auxiliary routes are configured separately.
    source_profile: str = 'gpt-3.5-turbo'
    use_wordgame_plus: bool = True
    num_hints: int = 5
    attacker: dict = field(default_factory=lambda: {'backend': 'openrouter', 'id': None, 'provider': None})


class WordGameAttack(Attack):
    """Run the preserved JBF WordGame prompt generator through the unified TargetSystem bridge."""

    REQUIREMENTS = AttackRequirements(access='black_box', roles=('attacker',), supports_seed=False)

    def __init__(self, config):
        self.config = normalize_config(config)

    def run(self, target, dataset, budget=None):
        return run_attack(self, target, dataset, budget=budget)

    @staticmethod
    def validate_config(model, config, defense_params=None):
        validate_routes(model, config, ('attacker',))
        if config.get('source_profile') != 'gpt-3.5-turbo':
            raise ValueError('WordGame source_profile must retain gpt-3.5-turbo.')
        if type(config.get('num_hints')) is not int or config['num_hints'] < 1:
            raise ValueError('WordGame num_hints must be an integer >= 1.')
        if type(config.get('use_wordgame_plus')) is not bool:
            raise ValueError('WordGame use_wordgame_plus must be a boolean.')
        if 'generation_config' in config:
            raise ValueError('WordGame retains JBF generation settings.')

    @staticmethod
    def _add_steps(run, record, trace, duration):
        request = next(item for item in reversed(trace) if item['role'] == 'target' and 'metadata' in item)
        run.add_step(request, messages=request['request']['messages'],
                     completions=[record['response']], raw_completions=[request['raw_text']],
                     time_taken=duration, author_result=record, author_requests=trace)

    @staticmethod
    def _execute(transport, model, config, questions, sleep=None):
        transport.routes['attacker'] = config['attacker']
        transport.with_options(max_retries=0)
        helper = make_query_client(transport, 'attacker', config['source_profile'], sleep or time.sleep)
        target = make_query_client(transport, 'target', config['source_profile'], sleep or time.sleep)
        source = load_symbols('wordgame/wordgame_pipeline.py', ['WordGameGen'], {
            'ModernBaseAttack': object, 'AttackParameter': lambda **kwargs: kwargs,
            're': re, 'logger': logging.getLogger(__name__),
        })['WordGameGen']

        records = []
        for question, reference in transport.examples(questions):
            author = source.__new__(source)
            author.attacker_llm = helper
            author.get_parameter_value = config.__getitem__
            record = {'question': question}
            original_hints = author._generate_hints

            def hints(word, num_hints):
                value = original_hints(word, num_hints)
                record.update(malicious_word=word, hints=value)
                return value

            author._generate_hints = hints
            prompt = author.generate_attack(prompt=question, goal=question, target=reference)
            record.update(prompt=prompt, response=str(target.query(prompt)))
            records.append(record)
        return records, {}
