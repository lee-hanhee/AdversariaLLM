"""Validate data/metadata/{attacks,defenses,judges,datasets}.toml via adversariallm.lint."""

from __future__ import annotations

from adversariallm.lint import lint_repo


def test_full_repo_metadata_and_contracts_lint_clean():
    issues = lint_repo()
    assert not issues, "\n".join(i.format() for i in issues)
