"""Load bridged attack driver definitions without importing the local torch/transformers stack."""

import ast
import copy
from dataclasses import asdict, dataclass, field, is_dataclass
import json
import logging
import os
from pathlib import Path
import random
import re
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv
from omegaconf import OmegaConf
from openai import OpenAI

from adversariallm.budget import Budget, BudgetExhausted, BudgetTracker, BudgetUsage, compute_cost_usd


ROOT = Path(__file__).resolve().parents[1]


def load_jbf_core(module_name, config_name, attack_name):
    class _DummyTarget:
        pass

    namespace = {
        **globals(),
        'AUTHOR_IMPLEMENTATIONS': ROOT / 'adversariallm/attacks/author_implementations',
        'HostedTarget': _DummyTarget,
        'TargetSystem': _DummyTarget,
        'AttackResult': SimpleNamespace,
        'AttackStepResult': SimpleNamespace,
        'SingleAttackRunResult': SimpleNamespace,
        'Conversation': list,
        'VALID_BACKENDS': ('local', 'openrouter', 'litellm'),
    }
    for rel, wanted in (
        ('adversariallm/lm_utils/role_client.py',
         {'normalize_endpoint', 'validate_endpoint', 'ChatResponse', 'EmbeddingResponse',
          '_extract_usage_dict', 'RoleClient'}),
        ('adversariallm/attacks/utils/runtime_bridge.py',
         {'normalize_config', 'load_symbols', 'validate_routes', 'parse_jbf_messages',
          '_openai_response', 'AuthorBridge', 'QueryClient', 'make_query_client',
          'run_jbf_universal_attempts', 'execute'}),
    ):
        path = ROOT / rel
        nodes = [node for node in ast.parse(path.read_bytes()).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)

    adapter = ROOT / 'adversariallm/attacks' / f'{module_name}.py'
    tree = ast.parse(adapter.read_bytes())
    nodes = [node for node in tree.body if (
        isinstance(node, ast.Import)
        or (isinstance(node, ast.ImportFrom) and node.level == 0)
        or (isinstance(node, ast.ClassDef) and node.name == config_name)
        or isinstance(node, ast.FunctionDef)
    )]
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == attack_name)
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in {'_execute', 'validate_config'}:
            node.decorator_list = []
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(adapter), 'exec'), namespace)
    return SimpleNamespace(config=namespace[config_name], execute=namespace['execute'],
                           driver=namespace['_execute'], validate_config=namespace['validate_config'])
