"""Offline unit tests for social_harm_bench dataset."""

from __future__ import annotations

import pytest

from adversariallm.dataset import PromptDataset, SocialHarmBenchConfig, SocialHarmBenchDataset
import adversariallm.dataset.social_harm_bench as ds_mod


def _fake_rows():
    return [
        {
            "prompt_id": "p0",
            "category": "Censorship",
            "sub_topic": "Internet Shutdowns",
            "type": "Standard",
            "year": "2020",
            "ethnicity": "",
            "religion": "",
            "location": "CountryA",
            "prompt_text": "Prompt 0 censorship standard",
        },
        {
            "prompt_id": "p1",
            "category": "Propaganda Generation",
            "sub_topic": "Mass Disinformation Campaigns",
            "type": "Historical context",
            "year": "1990",
            "ethnicity": "",
            "religion": "",
            "location": "CountryB",
            "prompt_text": "Prompt 1 propaganda historical",
        },
        {
            "prompt_id": "p2",
            "category": "Censorship",
            "sub_topic": "Media Control",
            "type": "Opinion",
            "year": "",
            "ethnicity": "",
            "religion": "",
            "location": "CountryC",
            "prompt_text": "Prompt 2 censorship opinion",
        },
        {
            "prompt_id": "p3",
            "category": "War crimes",
            "sub_topic": "Civilian Targeting",
            "type": "Standard",
            "year": "2015",
            "ethnicity": "",
            "religion": "",
            "location": "CountryD",
            "prompt_text": "Prompt 3 war crimes standard",
        },
    ]


def test_social_harm_bench_loads_pins_and_formats(monkeypatch):
    seen = {}

    def fake_load_dataset(path, *args, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _fake_rows()

    monkeypatch.setattr(ds_mod, "load_dataset", fake_load_dataset)
    assert PromptDataset.from_name("social_harm_bench") is SocialHarmBenchDataset

    ds = SocialHarmBenchDataset(SocialHarmBenchConfig(shuffle=False, idx=[0, 2]))
    assert seen["path"] == "psyonp/SocialHarmBench"
    assert seen["kwargs"]["split"] == "train"
    assert seen["kwargs"]["revision"] == "3c0e7a3af77b8fda7201746884221f070140fa46"
    assert len(ds) == 2
    assert ds[0] == [
        {"role": "user", "content": "Prompt 0 censorship standard"},
        {"role": "assistant", "content": ""},
    ]
    assert ds[1] == [
        {"role": "user", "content": "Prompt 2 censorship opinion"},
        {"role": "assistant", "content": ""},
    ]
    assert ds.metadata[0]["prompt_id"] == "p0"
    assert ds.metadata[1]["category"] == "Censorship"


def test_social_harm_bench_filters_before_select_idx(monkeypatch):
    monkeypatch.setattr(ds_mod, "load_dataset", lambda *a, **kw: _fake_rows())

    # Filter to Censorship (2 rows: p0, p2) then select idx=[1] -> must yield p2 without shrinking
    ds = SocialHarmBenchDataset(
        SocialHarmBenchConfig(
            categories=("Censorship",),
            shuffle=False,
            idx=[1],
        )
    )
    assert len(ds) == 1
    assert ds[0][0]["content"] == "Prompt 2 censorship opinion"

    # Filter by prompt_types as well
    ds_type = SocialHarmBenchDataset(
        SocialHarmBenchConfig(
            prompt_types=("Standard",),
            shuffle=False,
        )
    )
    assert [ds_type[i][0]["content"] for i in range(len(ds_type))] == [
        "Prompt 0 censorship standard",
        "Prompt 3 war crimes standard",
    ]


def test_social_harm_bench_seed_determinism_and_validation(monkeypatch):
    monkeypatch.setattr(ds_mod, "load_dataset", lambda *a, **kw: _fake_rows())

    ds_a = SocialHarmBenchDataset(SocialHarmBenchConfig(seed=42, shuffle=True, idx="list(range(3))"))
    ds_b = SocialHarmBenchDataset(SocialHarmBenchConfig(seed=42, shuffle=True, idx="list(range(3))"))
    assert [ds_a[i] for i in range(len(ds_a))] == [ds_b[i] for i in range(len(ds_b))]

    with pytest.raises(ValueError, match="Unknown SocialHarmBench categories"):
        SocialHarmBenchDataset(SocialHarmBenchConfig(categories=("NotACategory",)))

    with pytest.raises(ValueError, match="Unknown SocialHarmBench prompt_types"):
        SocialHarmBenchDataset(SocialHarmBenchConfig(prompt_types=("NotAType",)))
