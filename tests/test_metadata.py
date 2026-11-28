"""Validate data/metadata/{attacks,defenses,judges,datasets}.toml parity and schema."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

from adversariallm.metadata import VALID_CATALOGS, load_metadata


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FIELDS = ("name", "repo", "license")


def _top_level_yaml_keys(rel_path: str) -> set[str]:
    text = (ROOT / rel_path).read_text()
    return {
        m.group(1)
        for m in re.finditer(r"^([a-zA-Z0-9_]+):\s*$", text, re.M)
        if m.group(1) != "_default"
    }


def test_all_catalogs_have_required_minimal_fields():
    for kind in VALID_CATALOGS:
        catalog = load_metadata(kind)
        assert catalog, f"{kind}.toml must not be empty"
        for key, entry in catalog.items():
            for field in REQUIRED_FIELDS:
                val = entry.get(field)
                assert isinstance(val, str) and val.strip(), (
                    f"{kind}.toml [{key}] missing non-empty {field!r}"
                )
            assert entry["repo"].startswith("https://"), (
                f"{kind}.toml [{key}].repo must be an https:// URL"
            )


def test_attacks_catalog_matches_registry_and_config():
    attacks = load_metadata("attacks")
    attack_py = (ROOT / "adversariallm/attacks/attack.py").read_text()
    registered = set(re.findall(r'case "([^"]+)":', attack_py))
    configured = _top_level_yaml_keys("conf/attacks/attacks.yaml")

    assert set(attacks) == registered
    assert set(attacks) == configured

    for name, meta in attacks.items():
        source = meta.get("source")
        assert source in {"native", "author", "third_party"}, f"Invalid source for {name}: {source}"
        if source in {"author", "third_party"}:
            rev = meta.get("revision", "")
            assert isinstance(rev, str) and len(rev) == 40, (
                f"Ported attack {name} requires a 40-char commit revision in attacks.toml"
            )
        access = meta.get("access")
        assert access in {"black_box", "white_box"}, f"Invalid access for {name}: {access}"
        adapter_src = (ROOT / f"adversariallm/attacks/{name}.py").read_text()
        m = re.search(r'REQUIREMENTS\s*=\s*AttackRequirements\([^)]*access\s*=\s*["\'](black_box|white_box)["\']', adapter_src)
        assert m is not None, f"adversariallm/attacks/{name}.py must declare REQUIREMENTS = AttackRequirements(access=...)"
        assert m.group(1) == access, f"{name}: attacks.toml access={access!r} != REQUIREMENTS.access={m.group(1)!r}"


def test_defenses_catalog_matches_config():
    defenses = load_metadata("defenses")
    configured = _top_level_yaml_keys("conf/defenses/defenses.yaml")
    assert set(defenses) == configured


def test_datasets_catalog_matches_registry_and_config():
    datasets = load_metadata("datasets")
    configured = _top_level_yaml_keys("conf/datasets/datasets.yaml")
    registered = set()
    for path in (ROOT / "adversariallm/dataset").glob("*.py"):
        registered.update(re.findall(r'@PromptDataset\.register\("([^"]+)"\)', path.read_text()))

    assert set(datasets) == registered
    assert set(datasets) == configured


def test_ported_attacks_match_verification_pins():
    attacks = load_metadata("attacks")
    pins = tomllib.loads((ROOT / "verification/pins.toml").read_text())
    ported = {name for name, meta in attacks.items() if meta["source"] in {"author", "third_party"}}

    assert set(pins) == ported
    for name, block in pins.items():
        files = block.get("files", [])
        assert files, f"verification/pins.toml [{name}] has no files"
        for entry in files:
            assert (ROOT / entry["local"]).is_file(), f"Missing pinned local file: {entry['local']}"
            assert len(entry["upstream_sha256"]) == 64

