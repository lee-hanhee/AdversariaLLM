"""Tests for verification/verify_source.py driven by attacks.toml + verification/pins.toml."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "verification/verify_source.py"
spec = importlib.util.spec_from_file_location("shared_source_verification", SCRIPT)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    originals: dict[str, bytes] = {}

    def fake_download(_repo, _revision, upstream_path, _dest):
        return originals[upstream_path]

    monkeypatch.setattr(verifier, "download_source", fake_download)

    def make(name: str, *, prefix: bool = False):
        body = b'VALUE = "rainbows"\n'
        original = body + b'\nif __name__ == "__main__":\n    print(VALUE)\n' if prefix else body
        marker = 'if __name__ == "__main__":'
        expected = original.split(marker.encode(), 1)[0] if prefix else original
        runtime = b'"""Attribution."""\n\n' + expected if prefix else original

        upstream = f"src/{name}.py"
        local = f"{name}.py"
        originals[upstream] = original
        (tmp_path / local).write_bytes(runtime)

        meta = {"repo": "https://github.com/example/repo", "revision": "a" * 40}
        pin = {
            "upstream": upstream,
            "local": local,
            "upstream_sha256": hashlib.sha256(original).hexdigest(),
        }
        if prefix:
            pin["stop_before"] = marker
            pin["prepend_docstring"] = True
        return meta, [pin]

    return tmp_path, originals, make


def test_exact_and_prefix_extraction_pass_and_show_diff(sandbox):
    root, _, make = sandbox
    meta_a, pins_a = make("alpha", prefix=False)
    assert verifier.verify_attack("alpha", meta_a, pins_a, show_diff=True, root=root) == [""]

    meta_b, pins_b = make("beta", prefix=True)
    diffs = verifier.verify_attack("beta", meta_b, pins_b, show_diff=True, root=root)
    assert len(diffs) == 1
    assert '+"""Attribution."""' in diffs[0]
    assert '-if __name__ == "__main__":' in diffs[0]


def test_changed_upstream_reference_is_rejected(sandbox):
    root, originals, make = sandbox
    meta, pins = make("alpha")
    originals[pins[0]["upstream"]] = b"Changed upstream\n"
    with pytest.raises(ValueError, match="Official source hash mismatch"):
        verifier.verify_attack("alpha", meta, pins, root=root)


@pytest.mark.parametrize("tampering", ["body", "whitespace", "extra_code", "missing_header"])
def test_tampering_is_rejected(sandbox, tampering):
    root, _, make = sandbox
    meta, pins = make("beta", prefix=True)
    local_file = root / pins[0]["local"]
    runtime = local_file.read_bytes()
    if tampering == "body":
        runtime = runtime.replace(b"rainbows", b"clouds")
    elif tampering == "whitespace":
        runtime = runtime.replace(b"VALUE =", b"VALUE  =")
    elif tampering == "extra_code":
        runtime = runtime.replace(b"VALUE =", b"ADDED = True\nVALUE =")
    else:
        runtime = runtime.split(b"\n\n", 1)[1]
    local_file.write_bytes(runtime)

    with pytest.raises(ValueError, match="Original bytes changed|Extra syntax|Expected an attribution"):
        verifier.verify_attack("beta", meta, pins, root=root)


@pytest.mark.parametrize("issue", ["unknown_field", "missing_marker", "duplicate_local"])
def test_invalid_pin_rules_fail(sandbox, issue):
    root, _, make = sandbox
    meta, pins = make("beta", prefix=True)
    if issue == "unknown_field":
        pins[0]["rewrite_imports"] = True
    elif issue == "missing_marker":
        pins[0]["stop_before"] = "missing marker"
    else:
        pins.append(dict(pins[0]))

    with pytest.raises(ValueError):
        verifier.verify_attack("beta", meta, pins, root=root)


def test_official_repo_uses_git_show_at_pinned_revision(sandbox, monkeypatch):
    root, originals, make = sandbox
    meta, pins = make("alpha")
    expected_bytes = originals[pins[0]["upstream"]]
    calls = []

    def fake_show(cmd):
        calls.append(cmd)
        return expected_bytes

    monkeypatch.setattr(verifier.subprocess, "check_output", fake_show)
    verifier.verify_attack("alpha", meta, pins, official_repo=Path("/clone"), root=root)
    assert calls == [["git", "-C", "/clone", "show", f"{'a' * 40}:src/alpha.py"]]

    monkeypatch.setattr(verifier.subprocess, "check_output", lambda _cmd: b"different")
    with pytest.raises(ValueError, match="Official source hash mismatch"):
        verifier.verify_attack("alpha", meta, pins, official_repo=Path("/clone"), root=root)


def test_checks_stay_active_under_python_optimize(sandbox):
    root, _, make = sandbox
    meta, pins = make("alpha")
    (root / pins[0]["local"]).write_bytes(b"tampered\n")
    code = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('v', {str(SCRIPT)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.download_source = lambda *a: b'VALUE = \"rainbows\"\\n'\n"
        f"m.verify_attack('alpha', {meta!r}, {pins!r}, root=m.Path({str(root)!r}))\n"
    )
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert proc.returncode != 0 and "Original bytes changed" in proc.stderr


def test_notebook_cell_extraction_and_validation(sandbox):
    root, originals, _ = sandbox
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ['VALUE = "rainbows"\n']},
            {"cell_type": "markdown", "source": ["Description"]},
            {"cell_type": "code", "source": "SECOND = 2"},
        ]
    }
    raw = json.dumps(notebook).encode()
    originals["nb.ipynb"] = raw
    (root / "nb.py").write_bytes(b'"""Attribution."""\n\nVALUE = "rainbows"\n\n\nSECOND = 2')

    meta = {"repo": "https://github.com/example/repo", "revision": "b" * 40}
    pin = {
        "upstream": "nb.ipynb",
        "local": "nb.py",
        "upstream_sha256": hashlib.sha256(raw).hexdigest(),
        "notebook_cells": [0, 2],
        "prepend_docstring": True,
    }
    verifier.verify_attack("nb", meta, [pin], root=root)

    for bad in ([], [True], [-1], [3], [1], [2, 0], [0, 0], "0"):
        with pytest.raises(ValueError):
            verifier.verify_attack("nb", meta, [{**pin, "notebook_cells": bad}], root=root)
