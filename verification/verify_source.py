"""Verify pinned upstream sources against local vendored attack and defense implementations.

Reads repo URL and pinned revision from data/metadata/{attacks,defenses}.toml and
upstream-to-local file mappings from verification/{pins,defense_pins}.toml.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import tomllib
from urllib.parse import quote, urlparse
from urllib.request import urlretrieve


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ALLOWED_PIN_KEYS = {"upstream", "local", "upstream_sha256", "prepend_docstring", "stop_before", "notebook_cells"}
KIND_PATHS: dict[str, tuple[str, str]] = {
    "attack": ("data/metadata/attacks.toml", "verification/pins.toml"),
    "defense": ("data/metadata/defenses.toml", "verification/defense_pins.toml"),
}


def require(condition: bool, message: str) -> None:
    """Keep checks active even when Python runs with -O."""
    if not condition:
        raise ValueError(message)


def load_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_catalog_and_pins(kind: str = "attack", root: Path | None = None) -> tuple[dict, dict]:
    if kind not in KIND_PATHS:
        raise ValueError(f"Unsupported verification kind {kind!r}; expected one of {tuple(KIND_PATHS)}.")
    r = root or ROOT
    meta_rel, pins_rel = KIND_PATHS[kind]
    return load_toml(r / meta_rel), load_toml(r / pins_rel)


def load_attacks_and_pins(root: Path | None = None) -> tuple[dict, dict]:
    return load_catalog_and_pins("attack", root=root)


def download_source(repo: str, revision: str, upstream_path: str, destination: Path) -> bytes:
    """Download one file from a pinned GitHub commit."""
    parsed = urlparse(repo)
    parts = parsed.path.strip("/").removesuffix(".git").split("/")
    require(parsed.netloc == "github.com" and len(parts) == 2, f"Unsupported repository URL: {repo}")
    url = f"https://raw.githubusercontent.com/{parts[0]}/{parts[1]}/{revision}/{quote(upstream_path, safe='/')}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, destination)
    return destination.read_bytes()


def fetch_upstream(repo: str, revision: str, upstream_path: str, official_repo: Path | None, tmpdir: Path) -> bytes:
    if official_repo:
        return subprocess.check_output(["git", "-C", str(official_repo), "show", f"{revision}:{upstream_path}"])
    return download_source(repo, revision, upstream_path, tmpdir / upstream_path)


def extract_expected(original: bytes, pin: dict) -> tuple[bytes, bytes]:
    """Return (comparison_base, expected_body) for a pin rule."""
    comparison = original
    if "notebook_cells" in pin:
        cells = json.loads(original)["cells"]
        indices = pin["notebook_cells"]
        require(isinstance(indices, list) and bool(indices), "Expected notebook cell indices")
        require(all(type(i) is int and 0 <= i < len(cells) for i in indices), "Invalid notebook cell index")
        require(indices == sorted(set(indices)), "Notebook cells must be unique and ordered")
        require(all(cells[i]["cell_type"] == "code" for i in indices), "Expected code cells")
        sources = [cells[i]["source"] for i in indices]
        require(
            all(isinstance(s, str) or (isinstance(s, list) and all(isinstance(ln, str) for ln in s)) for s in sources),
            "Invalid notebook source",
        )
        comparison = "\n\n".join("".join(s) for s in sources).encode()

    expected = comparison
    if "stop_before" in pin:
        marker = pin["stop_before"].encode()
        require(bool(marker) and expected.count(marker) == 1, f"Extraction marker must occur once: {pin['upstream']}")
        expected = expected.split(marker, 1)[0]
    return comparison, expected


def verify_method(
    name: str,
    meta: dict,
    files: list[dict],
    *,
    official_repo: Path | None = None,
    show_diff: bool = False,
    root: Path | None = None,
) -> list[str]:
    """Verify all pinned files for a single attack or defense; return unified diffs if show_diff=True."""
    r = root or ROOT
    repo = meta["repo"]
    revision = meta["revision"]
    require(bool(files), f"No pinned files declared for {name}")

    seen_local: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    diffs: list[str] = []

    with tempfile.TemporaryDirectory(prefix="adversariallm-source-") as tmp:
        tmpdir = Path(tmp)
        fetched_cache: dict[str, bytes] = {}
        for pin in files:
            extra_keys = set(pin) - ALLOWED_PIN_KEYS
            require(not extra_keys, f"Unsupported pin fields for {name}: {sorted(extra_keys)}")
            upstream = pin["upstream"]
            local_path = pin["local"]
            require(local_path not in seen_local, f"Duplicate local path: {local_path}")
            require((upstream, local_path) not in seen_pairs, f"Duplicate pin pair: {upstream} -> {local_path}")
            seen_local.add(local_path)
            seen_pairs.add((upstream, local_path))

            if upstream not in fetched_cache:
                fetched_cache[upstream] = fetch_upstream(repo, revision, upstream, official_repo, tmpdir)
            original = fetched_cache[upstream]
            require(
                hashlib.sha256(original).hexdigest() == pin["upstream_sha256"],
                f"Official source hash mismatch: {upstream}",
            )

            runtime = (r / local_path).read_bytes()
            comparison, expected = extract_expected(original, pin)

            if pin.get("prepend_docstring", False):
                require(runtime.endswith(expected), f"Original bytes changed: {local_path}")
                tree = ast.parse(runtime)
                require(
                    bool(tree.body)
                    and isinstance(tree.body[0], ast.Expr)
                    and isinstance(tree.body[0].value, ast.Constant)
                    and isinstance(tree.body[0].value.value, str),
                    f"Expected an attribution docstring: {local_path}",
                )
                tree.body.pop(0)
                require(ast.dump(tree) == ast.dump(ast.parse(expected)), f"Extra syntax: {local_path}")
            else:
                require(runtime == expected, f"Original bytes changed: {local_path}")

            if show_diff:
                diff = "".join(
                    difflib.unified_diff(
                        comparison.decode().splitlines(keepends=True),
                        runtime.decode().splitlines(keepends=True),
                        fromfile=f"{upstream}@{revision[:10]}",
                        tofile=local_path,
                    )
                )
                diffs.append(diff)

    return diffs


verify_attack = verify_method


def print_pin_snippet(name: str, meta: dict, mappings: list[str], official_repo: Path) -> str:
    """Compute SHA-256s from an official clone and format a pins.toml stanza."""
    revision = meta["revision"]
    lines = []
    for item in mappings:
        require("=" in item, f"Expected UPSTREAM=LOCAL mapping, got: {item}")
        upstream, local_path = item.split("=", 1)
        data = subprocess.check_output(["git", "-C", str(official_repo), "show", f"{revision}:{upstream}"])
        sha = hashlib.sha256(data).hexdigest()
        lines.extend([
            f"[[{name}.files]]",
            f"upstream = {json.dumps(upstream)}",
            f"local = {json.dumps(local_path)}",
            f"upstream_sha256 = {json.dumps(sha)}",
            "prepend_docstring = true",
            "",
        ])
    return "\n".join(lines)


def main(argv: list[str] | None = None, *, root: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", nargs="?", help="Method key from metadata TOML; omit to check all pins")
    parser.add_argument(
        "--kind",
        choices=tuple(KIND_PATHS),
        default=None,
        help="Catalog kind to verify (defaults to 'attack' when a method is given, or both when omitted)",
    )
    parser.add_argument("--official-repo", type=Path, help="Local upstream git clone for offline verification")
    parser.add_argument("--show-diff", action="store_true", help="Print unified diff between upstream and local files")
    parser.add_argument(
        "--pin",
        action="append",
        metavar="UPSTREAM=LOCAL",
        help="Generate pins stanza for a method using --official-repo (repeatable)",
    )
    args = parser.parse_args(argv)

    if (args.official_repo or args.pin) and not args.method:
        parser.error("--official-repo and --pin require selecting a method")

    if args.pin:
        if not args.official_repo:
            parser.error("--pin requires --official-repo")
        kind = args.kind or "attack"
        catalog, _ = load_catalog_and_pins(kind, root=root)
        meta_rel = KIND_PATHS[kind][0]
        if args.method not in catalog:
            parser.error(f"Add [{args.method}] with repo and revision to {meta_rel} first.")
        print(print_pin_snippet(args.method, catalog[args.method], args.pin, args.official_repo))
        return

    if args.method:
        kinds = [args.kind or "attack"]
    else:
        kinds = [args.kind] if args.kind else list(KIND_PATHS)

    tasks: list[tuple[str, str, dict, dict]] = []
    for kind in kinds:
        catalog, pins = load_catalog_and_pins(kind, root=root)
        names = [args.method] if args.method else sorted(pins)
        for name in names:
            tasks.append((kind, name, catalog, pins))

    if not tasks:
        if args.kind:
            print(f"No pinned {args.kind}s found in {KIND_PATHS[args.kind][1]}.")
            return
        parser.error("No pinned methods found.")

    try:
        for kind, name, catalog, pins in tasks:
            meta_rel, pins_rel = KIND_PATHS[kind]
            require(name in catalog, f"{kind.title()} missing from {meta_rel}: {name}")
            require(name in pins, f"{kind.title()} missing from {pins_rel}: {name}")
            diffs = verify_method(
                name,
                catalog[name],
                pins[name].get("files", []),
                official_repo=args.official_repo,
                show_diff=args.show_diff,
                root=root,
            )
            print(f"{name}: pinned source and extraction checks passed.")
            if args.show_diff:
                for diff in diffs:
                    if diff:
                        print(diff, end="")
    except (ValueError, KeyError, OSError, SyntaxError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
