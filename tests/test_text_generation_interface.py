"""Offline unit tests for GenerationResult and RoleClientTextGenerator."""

from __future__ import annotations

import pytest

from adversariallm.lm_utils import GenerationResult
from adversariallm.lm_utils.role_client import RoleClient, RoleClientTextGenerator
from tests.hosted_test_utils import ScriptedClient


def test_role_client_text_generator_interface():
    scripted = ScriptedClient([
        '{"answer": "Paris"}',
        '{"answer": "42"}',
    ])
    rc = RoleClient(
        {"backend": "openai_compat", "id": "local-sglang", "base_url": "http://localhost:30000/v1"},
        role="attacker",
        client=scripted,
    )
    gen = RoleClientTextGenerator(rc)
    res = gen.generate(
        [
            [{"role": "user", "content": "Capital of France?"}],
            [{"role": "user", "content": "Answer to everything?"}],
        ],
        max_new_tokens=16,
    )
    assert res.gen == [['{"answer": "Paris"}'], ['{"answer": "42"}']]


def test_generationresult_accessors():
    res = GenerationResult(gen=[["a0", "a1"], ["b0", "b1"]], input_ids=[[1, 2], [3, 4]])
    assert res.gen0 == ["a0", "b0"]
    assert res["gen"] == res.gen
    with pytest.raises(AttributeError):
        _ = res["doesnt_exist"]
