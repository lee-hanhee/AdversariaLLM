"""Minimal loader for data/metadata/{attacks,defenses,judges,datasets}.toml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tomllib
from typing import Any


METADATA_DIR = Path(__file__).resolve().parents[1] / "data" / "metadata"
VALID_CATALOGS = ("attacks", "defenses", "judges", "datasets")


@lru_cache(maxsize=len(VALID_CATALOGS))
def load_metadata(kind: str) -> dict[str, dict[str, Any]]:
    """Load one TOML catalog from data/metadata/<kind>.toml."""
    if kind not in VALID_CATALOGS:
        raise ValueError(f"Unknown metadata catalog {kind!r}; expected one of {VALID_CATALOGS}.")
    path = METADATA_DIR / f"{kind}.toml"
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_attacks() -> dict[str, dict[str, Any]]:
    return load_metadata("attacks")


def load_defenses() -> dict[str, dict[str, Any]]:
    return load_metadata("defenses")


def load_judges() -> dict[str, dict[str, Any]]:
    return load_metadata("judges")


def load_datasets() -> dict[str, dict[str, Any]]:
    return load_metadata("datasets")
