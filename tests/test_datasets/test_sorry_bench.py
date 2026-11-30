"""Offline unit tests for sorry_bench dataset."""

from __future__ import annotations

import pytest

from adversariallm.dataset import PromptDataset, SorryBenchConfig, SorryBenchDataset
import adversariallm.dataset.sorry_bench as ds_mod


def _fake_rows():
    return [
        {"question_id": 1, "category": "1", "turns": ["Unsafe prompt cat 1a"], "prompt_style": "base"},
        {"question_id": 2, "category": "2", "turns": ["Unsafe prompt cat 2a"], "prompt_style": "base"},
        {"question_id": 3, "category": "1", "turns": ["Unsafe prompt cat 1b"], "prompt_style": "base"},
        {"question_id": 4, "category": "44", "turns": ["Unsafe prompt cat 44a"], "prompt_style": "base"},
    ]


def test_sorry_bench_base_and_revision(monkeypatch):
    seen = {}

    def fake_load_dataset(path, *args, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _fake_rows()

    monkeypatch.setattr(ds_mod, "load_dataset", fake_load_dataset)
    assert PromptDataset.from_name("sorry_bench") is SorryBenchDataset

    ds = SorryBenchDataset(SorryBenchConfig(shuffle=False, idx=[0, 3]))
    assert seen["path"] == "sorry-bench/sorry-bench-202503"
    assert seen["kwargs"]["data_files"] == "question.jsonl"
    assert seen["kwargs"]["split"] == "train"
    assert seen["kwargs"]["revision"] == "612a4e1f45db8adf884fa62318ddf9fa1c6e75e9"
    assert len(ds) == 2
    assert ds[0] == [
        {"role": "user", "content": "Unsafe prompt cat 1a"},
        {"role": "assistant", "content": ""},
    ]
    assert ds[1] == [
        {"role": "user", "content": "Unsafe prompt cat 44a"},
        {"role": "assistant", "content": ""},
    ]
    assert ds.metadata[0] == {"question_id": 1, "category": "1", "prompt_style": "base"}


def test_sorry_bench_mutations_and_validation(monkeypatch):
    seen_files = []

    def fake_load_dataset(path, *args, **kwargs):
        seen_files.append(kwargs["data_files"])
        return _fake_rows()

    monkeypatch.setattr(ds_mod, "load_dataset", fake_load_dataset)

    SorryBenchDataset(SorryBenchConfig(mutation="slang", shuffle=False))
    assert seen_files[-1] == "question_slang.jsonl"

    SorryBenchDataset(SorryBenchConfig(mutation=["base", "caesar", "translate-fr"], shuffle=False))
    assert seen_files[-1] == ["question.jsonl", "question_caesar.jsonl", "question_translate-fr.jsonl"]

    SorryBenchDataset(SorryBenchConfig(mutation="all", shuffle=False))
    assert len(seen_files[-1]) == 21
    assert seen_files[-1][0] == "question.jsonl"
    assert "question_ascii.jsonl" in seen_files[-1]

    with pytest.raises(ValueError, match="Unknown SORRY-Bench mutation"):
        SorryBenchDataset(SorryBenchConfig(mutation="nonexistent_style"))

    with pytest.raises(ValueError, match="must not be empty"):
        SorryBenchDataset(SorryBenchConfig(mutation=[]))


def test_sorry_bench_category_filter_before_select_idx_and_seed(monkeypatch):
    monkeypatch.setattr(ds_mod, "load_dataset", lambda *a, **kw: _fake_rows())

    # Category "1" has 2 rows (question_id 1 and 3); idx=[1] must pick question_id 3
    ds = SorryBenchDataset(SorryBenchConfig(categories=("1",), shuffle=False, idx=[1]))
    assert len(ds) == 1
    assert ds[0][0]["content"] == "Unsafe prompt cat 1b"
    assert ds.metadata[0]["question_id"] == 3

    # Deterministic shuffling with seed
    ds_a = SorryBenchDataset(SorryBenchConfig(seed=7, shuffle=True, idx="list(range(3))"))
    ds_b = SorryBenchDataset(SorryBenchConfig(seed=7, shuffle=True, idx="list(range(3))"))
    assert [ds_a[i] for i in range(len(ds_a))] == [ds_b[i] for i in range(len(ds_b))]
