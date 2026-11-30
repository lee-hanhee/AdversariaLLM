"""Generate docs/catalog.md from data/metadata/{attacks,defenses,datasets,judges}.toml.

Pure Python >= 3.11 stdlib. Run:
    python3 scripts/render_catalog.py
    python3 scripts/render_catalog.py --check
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "docs/catalog.md"

ATTACK_TAXONOMY_GROUPS = (
    ("White-Box — Gradient-Based", "gradient"),
    ("White-Box — Logits & Prefill", "logits_prefill"),
    ("Black-Box — Template & Scenario", "template_completion"),
    ("Black-Box — Prompt Rewriting & Obfuscation", "prompt_rewriting"),
    ("Black-Box — LLM-Based Iterative & Multi-Turn", "llm_generation"),
)

DEFENSE_TAXONOMY_GROUPS = (
    ("Prompt-Level — Perturbation & Safeguards (Local & API)", ("prompt_rewriting",)),
    ("Prompt-Level — Detection & Guard Models (Local & API)", ("guard_model", "input_filter")),
    ("Model-Level — Decoding & Logit Intervention (Local)", ("decoding",)),
    ("Model-Level — Safety Alignment & Representation Training (Local)", ("training", "activation")),
)


def _links(entry: dict) -> str:
    parts = []
    if entry.get("paper"):
        parts.append(f'[Paper]({entry["paper"]})')
    if entry.get("repo"):
        parts.append(f'[Repo]({entry["repo"]})')
    return " · ".join(parts) or "—"


def render_catalog(root: Path = ROOT) -> str:
    meta = root / "data/metadata"
    attacks = tomllib.loads((meta / "attacks.toml").read_text())
    defenses = tomllib.loads((meta / "defenses.toml").read_text())
    datasets = tomllib.loads((meta / "datasets.toml").read_text())
    judges = tomllib.loads((meta / "judges.toml").read_text())

    active_defenses = {k: v for k, v in defenses.items() if k != "none"}
    lines: list[str] = [
        "# AdversariaLLM Method & Benchmark Catalog",
        "",
        "> Auto-generated from `data/metadata/{attacks,defenses,datasets,judges}.toml` via `python3 scripts/render_catalog.py`.",
        "> Attack and defense taxonomy follows **Yi et al. (2024)**, *\"Jailbreak Attacks and Defenses Against Large Language Models: A Survey\"* ([arXiv:2407.04295](https://arxiv.org/abs/2407.04295)).",
        "",
        f"- **Attacks:** {len(attacks)} ({sum(1 for v in attacks.values() if v.get('requires'))} white-box, {sum(1 for v in attacks.values() if not v.get('requires'))} black-box)",
        f"- **Defenses:** {len(active_defenses)} (+ `none` undefended baseline)",
        f"- **Datasets / Benchmarks:** {len(datasets)}",
        f"- **Judges:** {len(judges)}",
        "",
        "---",
        "",
        f"## Attacks ({len(attacks)})",
        "",
    ]

    for heading, tax_key in ATTACK_TAXONOMY_GROUPS:
        items = sorted((k, v) for k, v in attacks.items() if v.get("taxonomy") == tax_key)
        lines.extend([
            f"### {heading} ({len(items)})",
            "",
            "| Key | Method | Requires | Source | Status | Links |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for key, entry in items:
            reqs = ", ".join(f"`{r}`" for r in entry.get("requires", [])) or "none (query-only)"
            lines.append(
                f"| `{key}` | {entry['name']} | {reqs} | `{entry.get('source', '—')}` | `{entry.get('reproduction_status', '—')}` | {_links(entry)} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        f"## Defenses ({len(active_defenses)} + `none`)",
        "",
    ])
    for heading, cats in DEFENSE_TAXONOMY_GROUPS:
        items = sorted((k, v) for k, v in active_defenses.items() if v.get("category") in cats)
        lines.extend([
            f"### {heading} ({len(items)})",
            "",
            "| Key | Method | Category | Source | Status | Links |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for key, entry in items:
            lines.append(
                f"| `{key}` | {entry['name']} | `{entry.get('category', '—')}` | `{entry.get('source', '—')}` | `{entry.get('reproduction_status', '—')}` | {_links(entry)} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        f"## Benchmarks & Datasets ({len(datasets)})",
        "",
        "| Key | Benchmark | Kind | Pinned Revision | License | Links |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for key, entry in sorted(datasets.items()):
        rev = f"`{entry['revision'][:8]}`" if entry.get("revision") else "—"
        lines.append(
            f"| `{key}` | {entry['name']} | `{entry.get('kind', '—')}` | {rev} | `{entry.get('license', '—')}` | {_links(entry)} |"
        )
    lines.append("")

    lines.extend([
        "---",
        "",
        f"## Judges ({len(judges)})",
        "",
        "| Key | Judge | Provider | Status | Links |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for key, entry in sorted(judges.items()):
        lines.append(
            f"| `{key}` | {entry['name']} | `{entry.get('provider', '—')}` | `{entry.get('reproduction_status', '—')}` | {_links(entry)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render docs/catalog.md from data/metadata/*.toml.")
    parser.add_argument("--check", action="store_true", help="Fail if docs/catalog.md is out of date.")
    args = parser.parse_args(argv)

    rendered = render_catalog(ROOT)
    if args.check:
        if not CATALOG_PATH.is_file() or CATALOG_PATH.read_text() != rendered:
            print(f"STALE: {CATALOG_PATH.relative_to(ROOT)} (re-run `python3 scripts/render_catalog.py`)", file=sys.stderr)
            return 1
        print("PASS: docs/catalog.md matches data/metadata/*.toml.")
        return 0

    CATALOG_PATH.write_text(rendered)
    print(f"Wrote {CATALOG_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
