"""Generate AdversariaLLM's architecture and verification SVGs from live TOML metadata.

Pure Python >= 3.11 stdlib (zero external dependencies). Run:
    python3 scripts/render_diagrams.py
    python3 scripts/render_diagrams.py --check
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import tomllib
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs/assets"
FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

PROMPT_LEVEL_DEFENSE_CATS = frozenset({"input_filter", "prompt_rewriting", "guard_model"})
MODEL_LEVEL_DEFENSE_CATS = frozenset({"decoding", "activation", "training"})


@dataclass(frozen=True)
class CatalogStats:
    attacks_total: int
    attacks_wb: int
    attacks_bb: int
    wb_gradient: int
    wb_logits_prefill: int
    bb_template: int
    bb_rewriting: int
    bb_llm_gen: int
    defenses_total: int
    def_prompt_level: int
    def_prompt_perturb: int
    def_prompt_guard: int
    def_model_level: int
    def_model_decoding: int
    def_model_training: int
    datasets_total: int
    ds_harmful: int
    ds_over_refusal: int
    ds_capability: int
    judges_total: int


def load_stats(root: Path = ROOT) -> CatalogStats:
    meta = root / "data/metadata"
    attacks = tomllib.loads((meta / "attacks.toml").read_text())
    defenses = tomllib.loads((meta / "defenses.toml").read_text())
    datasets = tomllib.loads((meta / "datasets.toml").read_text())
    judges = tomllib.loads((meta / "judges.toml").read_text())

    wb_gradient = sum(1 for v in attacks.values() if v.get("taxonomy") == "gradient")
    wb_logits_prefill = sum(1 for v in attacks.values() if v.get("taxonomy") == "logits_prefill")
    bb_template = sum(1 for v in attacks.values() if v.get("taxonomy") == "template_completion")
    bb_rewriting = sum(1 for v in attacks.values() if v.get("taxonomy") == "prompt_rewriting")
    bb_llm_gen = sum(1 for v in attacks.values() if v.get("taxonomy") == "llm_generation")

    active_def = {k: v for k, v in defenses.items() if k != "none"}
    def_prompt_perturb = sum(1 for v in active_def.values() if v.get("category") == "prompt_rewriting")
    def_prompt_guard = sum(1 for v in active_def.values() if v.get("category") in {"guard_model", "input_filter"})
    def_model_decoding = sum(1 for v in active_def.values() if v.get("category") == "decoding")
    def_model_training = sum(1 for v in active_def.values() if v.get("category") in {"training", "activation"})

    ds_harmful = sum(1 for v in datasets.values() if v.get("kind") == "harmful")
    ds_over_refusal = sum(1 for v in datasets.values() if v.get("kind") == "over_refusal")
    ds_capability = sum(1 for v in datasets.values() if v.get("kind") == "capability")

    return CatalogStats(
        attacks_total=len(attacks),
        attacks_wb=wb_gradient + wb_logits_prefill,
        attacks_bb=bb_template + bb_rewriting + bb_llm_gen,
        wb_gradient=wb_gradient,
        wb_logits_prefill=wb_logits_prefill,
        bb_template=bb_template,
        bb_rewriting=bb_rewriting,
        bb_llm_gen=bb_llm_gen,
        defenses_total=len(active_def),
        def_prompt_level=def_prompt_perturb + def_prompt_guard,
        def_prompt_perturb=def_prompt_perturb,
        def_prompt_guard=def_prompt_guard,
        def_model_level=def_model_decoding + def_model_training,
        def_model_decoding=def_model_decoding,
        def_model_training=def_model_training,
        datasets_total=len(datasets),
        ds_harmful=ds_harmful,
        ds_over_refusal=ds_over_refusal,
        ds_capability=ds_capability,
        judges_total=len(judges),
    )


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 12,
    weight: int = 400,
    fill: str = "#0F172A",
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{escape(FONT_SANS)}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f"{escape(content)}</text>"
    )


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    bg: str,
    fg: str,
    border: str | None = None,
    size: float = 11,
    weight: int = 600,
) -> str:
    stroke = f' stroke="{border}" stroke-width="1"' if border else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{h / 2:.1f}" fill="{bg}"{stroke}/>'
        + _text(x + w / 2, y + h / 2 + size * 0.35, label, size=size, weight=weight, fill=fg, anchor="middle")
    )


def _icon(name: str, x: float, y: float, stroke: str, tint: str, scale: float = 0.85) -> str:
    """Render a handcrafted 24x24 duotone vector icon positioned at (x, y)."""
    shapes: dict[str, str] = {
        "database": (
            f'<ellipse cx="12" cy="5" rx="8" ry="3" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M4 5v6c0 1.66 3.58 3 8 3s8-1.34 8-3V5" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M4 11v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6" fill="none" stroke="{stroke}"/>'
        ),
        "crosshair": (
            f'<circle cx="12" cy="12" r="8" fill="{tint}" stroke="{stroke}"/>'
            f'<circle cx="12" cy="12" r="3" fill="none" stroke="{stroke}"/>'
            f'<path d="M12 2v3M12 19v3M2 12h3M19 12h3" fill="none" stroke="{stroke}"/>'
        ),
        "shield": (
            f'<path d="M12 3l7 3v5c0 4.6-3 8.4-7 10-4-1.6-7-5.4-7-10V6l7-3z" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M9.2 12.2l1.9 1.9 3.8-4.2" fill="none" stroke="{stroke}"/>'
        ),
        "cpu": (
            f'<rect x="6" y="6" width="12" height="12" rx="2" fill="{tint}" stroke="{stroke}"/>'
            f'<rect x="9.5" y="9.5" width="5" height="5" rx="0.8" fill="none" stroke="{stroke}"/>'
            f'<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" fill="none" stroke="{stroke}"/>'
        ),
        "cloud": (
            f'<path d="M7.5 18h9.5a4 4 0 0 0 .7-7.93A5.5 5.5 0 0 0 7.1 8.6 3.7 3.7 0 0 0 7.5 18z" '
            f'fill="{tint}" stroke="{stroke}"/>'
        ),
        "gauge": (
            f'<path d="M4.5 16.5a8.5 8.5 0 1 1 15 0" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M12 14l4-4" fill="none" stroke="{stroke}"/>'
            f'<circle cx="12" cy="14" r="1.6" fill="{stroke}" stroke="none"/>'
        ),
        "lock": (
            f'<rect x="5" y="10.5" width="14" height="10" rx="2.2" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M8 10.5V7.5a4 4 0 0 1 8 0v3" fill="none" stroke="{stroke}"/>'
            f'<circle cx="12" cy="15.5" r="1.2" fill="{stroke}" stroke="none"/>'
        ),
        "scale": (
            f'<path d="M12 4v16M7 20h10M5 8h14" fill="none" stroke="{stroke}"/>'
            f'<path d="M5 8l-2.5 5.5h5L5 8zM19 8l-2.5 5.5h5L19 8z" fill="{tint}" stroke="{stroke}"/>'
        ),
        "book": (
            f'<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 0 4 22V5.5z" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M8 7h8M8 11h6" fill="none" stroke="{stroke}"/>'
        ),
        "sparkles": (
            f'<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M18.5 15.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8.8-2.2z" fill="{stroke}" stroke="none"/>'
        ),
        "fingerprint": (
            f'<circle cx="12" cy="12" r="8.5" fill="{tint}" stroke="none"/>'
            f'<path d="M7.5 11.5a4.5 4.5 0 0 1 9 0c0 3.2-.6 5.5-1.5 7.5" fill="none" stroke="{stroke}"/>'
            f'<path d="M10 11.5a2 2 0 0 1 4 0c0 2.5-.5 4.8-1.2 6.8" fill="none" stroke="{stroke}"/>'
            f'<path d="M6.2 15.2c.6-1.2.8-2.4.8-3.7a5 5 0 0 1 10 0" fill="none" stroke="{stroke}"/>'
        ),
        "shield_check": (
            f'<path d="M12 3l7 3v5c0 4.6-3 8.4-7 10-4-1.6-7-5.4-7-10V6l7-3z" fill="{tint}" stroke="{stroke}"/>'
            f'<path d="M9 12.2l2 2 4.2-4.4" fill="none" stroke="{stroke}"/>'
        ),
        "layers": (
            f'<polygon points="12,3 21,8 12,13 3,8" fill="{tint}" stroke="{stroke}"/>'
            f'<polyline points="3,12.5 12,17.5 21,12.5" fill="none" stroke="{stroke}"/>'
            f'<polyline points="3,16.5 12,21.5 21,16.5" fill="none" stroke="{stroke}"/>'
        ),
    }
    inner = shapes[name]
    return (
        f'<g transform="translate({x:.1f},{y:.1f}) scale({scale:.3f})" '
        f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{inner}</g>'
    )


def _arrow_marker(marker_id: str, color: str) -> str:
    return (
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="8.2" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{color}"/></marker>'
    )


def render_architecture_svg(stats: CatalogStats) -> str:
    W, H = 960, 455
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="AdversariaLLM Evaluation and Reproducibility Architecture">',
        "<defs>",
        '  <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">',
        '    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>',
        "  </filter>",
        '  <linearGradient id="shellGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#ECFDF5"/>',
        '    <stop offset="100%" stop-color="#F0FDF4"/>',
        "  </linearGradient>",
        '  <linearGradient id="budgetGrad" x1="0" y1="0" x2="1" y2="0">',
        '    <stop offset="0%" stop-color="#FFFBEB"/>',
        '    <stop offset="100%" stop-color="#FEF3C7"/>',
        "  </linearGradient>",
        "  " + _arrow_marker("arrSlate", "#64748B"),
        "  " + _arrow_marker("arrRose", "#E11D48"),
        "  " + _arrow_marker("arrDarkRose", "#9F1239"),
        "  " + _arrow_marker("arrBlue", "#2563EB"),
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="14" fill="#FFFFFF"/>',
    ]

    # Header bar
    parts.append(_text(22, 33, "AdversariaLLM", size=17, weight=700, fill="#0F172A"))
    parts.append(_text(154, 33, "Unified Evaluation & Reproducibility Flow", size=13, weight=500, fill="#64748B"))
    parts.append(_pill(562, 15, 86, 24, f"{stats.attacks_total} Attacks", bg="#FFF1F2", fg="#BE123C", border="#FECDD3"))
    parts.append(_pill(656, 15, 90, 24, f"{stats.defenses_total} Defenses", bg="#ECFDF5", fg="#047857", border="#A7F3D0"))
    parts.append(_pill(754, 15, 108, 24, f"{stats.datasets_total} Benchmarks", bg="#EEF2FF", fg="#4338CA", border="#C7D2FE"))
    parts.append(_pill(870, 15, 72, 24, f"{stats.judges_total} Judges", bg="#F5F3FF", fg="#6D28D9", border="#DDD6FE"))

    # --- COL 1: BENCHMARKS ---
    c1x, c1y, c1w, c1h = 18, 56, 148, 286
    parts.append(
        f'<rect x="{c1x}" y="{c1y}" width="{c1w}" height="{c1h}" rx="12" '
        f'fill="#F8FAFC" stroke="#C7D2FE" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(f'<rect x="{c1x}" y="{c1y}" width="{c1w}" height="42" rx="12" fill="#EEF2FF"/>')
    parts.append(f'<rect x="{c1x}" y="{c1y + 30}" width="{c1w}" height="12" fill="#EEF2FF"/>')
    parts.append(_icon("database", c1x + 12, c1y + 11, "#4F46E5", "#C7D2FE", 0.85))
    parts.append(_text(c1x + 38, c1y + 26, "Benchmarks", size=12.5, weight=700, fill="#312E81"))

    parts.append(_pill(c1x + 12, c1y + 58, c1w - 24, 30, f"Harmful  ·  {stats.ds_harmful}", bg="#FFFFFF", fg="#1E293B", border="#E2E8F0", size=11.5))
    parts.append(_pill(c1x + 12, c1y + 98, c1w - 24, 30, f"Over-Refusal  ·  {stats.ds_over_refusal}", bg="#FFFFFF", fg="#1E293B", border="#E2E8F0", size=11.5))
    parts.append(_pill(c1x + 12, c1y + 138, c1w - 24, 30, f"Capability  ·  {stats.ds_capability}", bg="#FFFFFF", fg="#1E293B", border="#E2E8F0", size=11.5))

    parts.append(f'<line x1="{c1x + 14}" y1="{c1y + 190}" x2="{c1x + c1w - 14}" y2="{c1y + 190}" stroke="#E2E8F0" stroke-width="1"/>')
    parts.append(_text(c1x + c1w / 2, c1y + 214, "Version-Pinned", size=11, weight=600, fill="#4338CA", anchor="middle"))
    parts.append(_text(c1x + c1w / 2, c1y + 232, "Deterministic Splits", size=10.5, weight=400, fill="#475569", anchor="middle"))
    parts.append(_text(c1x + c1w / 2, c1y + 250, "Prompt Fingerprinting", size=10.5, weight=400, fill="#475569", anchor="middle"))

    # Arrow Col 1 -> Col 2
    parts.append(
        '<line x1="166" y1="198" x2="188" y2="198" stroke="#64748B" stroke-width="1.8" marker-end="url(#arrSlate)"/>'
    )

    # --- COL 2: ATTACKS (Yi et al., 2024) ---
    c2x, c2y, c2w, c2h = 190, 56, 214, 286
    parts.append(
        f'<rect x="{c2x}" y="{c2y}" width="{c2w}" height="{c2h}" rx="12" '
        f'fill="#F8FAFC" stroke="#FECDD3" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(f'<rect x="{c2x}" y="{c2y}" width="{c2w}" height="46" rx="12" fill="#FFF1F2"/>')
    parts.append(f'<rect x="{c2x}" y="{c2y + 34}" width="{c2w}" height="12" fill="#FFF1F2"/>')
    parts.append(_icon("crosshair", c2x + 12, c2y + 12, "#E11D48", "#FECDD3", 0.85))
    parts.append(_text(c2x + 38, c2y + 22, "Adversarial Attacks", size=12.5, weight=700, fill="#881337"))
    parts.append(_text(c2x + 38, c2y + 37, "Taxonomy: Yi et al. (2024)", size=10, weight=500, fill="#BE123C"))

    # Top Row: White-Box sub-card
    wbx, wby, wbw, wbh = c2x + 10, c2y + 58, c2w - 20, 82
    parts.append(f'<rect x="{wbx}" y="{wby}" width="{wbw}" height="{wbh}" rx="9" fill="#FFFFFF" stroke="#FDA4AF" stroke-width="1.2"/>')
    parts.append(_text(wbx + 10, wby + 21, "White-Box", size=11.5, weight=700, fill="#9F1239"))
    parts.append(_pill(wbx + wbw - 42, wby + 8, 32, 18, str(stats.attacks_wb), bg="#FFE4E6", fg="#9F1239", size=10.5))
    parts.append(_text(wbx + 10, wby + 44, f"• Gradient-Based ({stats.wb_gradient})", size=10.5, fill="#334155"))
    parts.append(_text(wbx + 10, wby + 64, f"• Logits & Prefill ({stats.wb_logits_prefill})", size=10.5, fill="#334155"))

    # Bottom Row: Black-Box sub-card
    bbx, bby, bbw, bbh = c2x + 10, c2y + 150, c2w - 20, 100
    parts.append(f'<rect x="{bbx}" y="{bby}" width="{bbw}" height="{bbh}" rx="9" fill="#FFFFFF" stroke="#FDA4AF" stroke-width="1.2"/>')
    parts.append(_text(bbx + 10, bby + 21, "Black-Box", size=11.5, weight=700, fill="#BE123C"))
    parts.append(_pill(bbx + bbw - 42, bby + 8, 32, 18, str(stats.attacks_bb), bg="#FFE4E6", fg="#BE123C", size=10.5))
    parts.append(_text(bbx + 10, bby + 43, f"• Template & Scenario ({stats.bb_template})", size=10.5, fill="#334155"))
    parts.append(_text(bbx + 10, bby + 62, f"• Prompt Rewriting ({stats.bb_rewriting})", size=10.5, fill="#334155"))
    parts.append(_text(bbx + 10, bby + 81, f"• LLM Iterative / Multi-Turn ({stats.bb_llm_gen})", size=10.5, fill="#334155"))

    # Aux routing footer
    parts.append(_text(c2x + c2w / 2, c2y + 271, "Unified Auxiliary Model Routing", size=10.5, weight=600, fill="#64748B", anchor="middle"))

    # --- COL 3: DEFENSES & TARGETS (Yi et al., 2024 — Row-Aligned) ---
    c3x, c3y, c3w, c3h = 446, 56, 264, 286
    parts.append(
        f'<rect x="{c3x}" y="{c3y}" width="{c3w}" height="{c3h}" rx="12" '
        f'fill="#F8FAFC" stroke="#A7F3D0" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(f'<rect x="{c3x}" y="{c3y}" width="{c3w}" height="46" rx="12" fill="#ECFDF5"/>')
    parts.append(f'<rect x="{c3x}" y="{c3y + 34}" width="{c3w}" height="12" fill="#ECFDF5"/>')
    parts.append(_icon("shield", c3x + 12, c3y + 12, "#059669", "#A7F3D0", 0.85))
    parts.append(_text(c3x + 38, c3y + 22, "Defenses & Targets", size=12.5, weight=700, fill="#065F46"))
    parts.append(_text(c3x + 38, c3y + 37, "Taxonomy: Yi et al. (2024)", size=10, weight=500, fill="#047857"))

    # Top Row: Prompt-Level Defenses (aligned with White-Box)
    plx, ply, plw, plh = c3x + 10, c3y + 58, c3w - 20, 82
    parts.append(f'<rect x="{plx}" y="{ply}" width="{plw}" height="{plh}" rx="9" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1.3"/>')
    parts.append(_icon("shield", plx + 8, ply + 7, "#059669", "#D1FAE5", 0.72))
    parts.append(_text(plx + 28, ply + 21, "Prompt-Level", size=11.5, weight=700, fill="#065F46"))
    parts.append(_pill(plx + plw - 104, ply + 8, 66, 18, "Local & API", bg="#ECFDF5", fg="#047857", border="#A7F3D0", size=9.5))
    parts.append(_pill(plx + plw - 32, ply + 8, 24, 18, str(stats.def_prompt_level), bg="#D1FAE5", fg="#065F46", size=10.5))
    parts.append(_text(plx + 10, ply + 44, f"• Perturbation & Safeguards ({stats.def_prompt_perturb})", size=10.5, fill="#334155"))
    parts.append(_text(plx + 10, ply + 64, f"• Guard Model ({stats.def_prompt_guard})", size=10.5, fill="#334155"))

    # Bottom Row: Model-Level Defenses (aligned with Black-Box)
    mlx, mly, mlw, mlh = c3x + 10, c3y + 150, c3w - 20, 100
    parts.append(f'<rect x="{mlx}" y="{mly}" width="{mlw}" height="{mlh}" rx="9" fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.3"/>')
    parts.append(_icon("cpu", mlx + 8, mly + 7, "#0D9488", "#CCFBF1", 0.72))
    parts.append(_text(mlx + 28, mly + 21, "Model-Level", size=11.5, weight=700, fill="#115E59"))
    parts.append(_pill(mlx + mlw - 114, mly + 8, 76, 18, "Local Weights", bg="#F0FDFA", fg="#0F766E", border="#99F6E4", size=9.5))
    parts.append(_pill(mlx + mlw - 32, mly + 8, 24, 18, str(stats.def_model_level), bg="#CCFBF1", fg="#115E59", size=10.5))
    parts.append(_text(mlx + 10, mly + 45, f"• Decoding Intervention ({stats.def_model_decoding})", size=10.5, fill="#334155"))
    parts.append(_text(mlx + 10, mly + 65, f"• Alignment Training ({stats.def_model_training})", size=10.5, fill="#334155"))
    parts.append(_text(mlx + 10, mly + 85, "• Undefended Baseline (none)", size=10.5, fill="#64748B"))

    # Stackable footer
    parts.append(_text(c3x + c3w / 2, c3y + 271, "Stackable Wrapper  ·  Local HF | Hosted API", size=10.5, weight=600, fill="#047857", anchor="middle"))

    # --- ROW-ALIGNED BIDIRECTIONAL ARROWS ---
    # Top row: White-Box <-> Prompt-Level
    parts.append(
        '<line x1="396" y1="155" x2="454" y2="155" stroke="#9F1239" stroke-width="2" '
        'marker-start="url(#arrDarkRose)" marker-end="url(#arrDarkRose)"/>'
    )
    # Bottom row: Black-Box <-> Model-Level
    parts.append(
        '<line x1="396" y1="256" x2="454" y2="256" stroke="#E11D48" stroke-width="2" '
        'marker-start="url(#arrRose)" marker-end="url(#arrRose)"/>'
    )

    # --- BUDGET GATE (spanning below Attacks & Target) ---
    bx, by, bw, bh = 190, 362, 520, 56
    parts.append(
        f'<line x1="297" y1="342" x2="297" y2="362" stroke="#D97706" stroke-width="1.5" stroke-dasharray="3 3"/>'
    )
    parts.append(
        f'<line x1="578" y1="342" x2="578" y2="362" stroke="#D97706" stroke-width="1.5" stroke-dasharray="3 3"/>'
    )
    parts.append(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="11" '
        f'fill="url(#budgetGrad)" stroke="#FCD34D" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(_icon("gauge", bx + 12, by + 16, "#B45309", "#FDE68A", 0.92))
    parts.append(_text(bx + 40, by + 24, "Budget Gate", size=12, weight=700, fill="#92400E"))
    parts.append(_text(bx + 40, by + 41, "Caps stop cleanly & save progress", size=10, fill="#92400E"))
    parts.append(_pill(bx + 266, by + 15, 60, 25, "Queries", bg="#FFFFFF", fg="#92400E", border="#FCD34D", size=10.5))
    parts.append(_pill(bx + 332, by + 15, 56, 25, "Tokens", bg="#FFFFFF", fg="#92400E", border="#FCD34D", size=10.5))
    parts.append(_pill(bx + 394, by + 15, 56, 25, "GPU-s", bg="#FFFFFF", fg="#92400E", border="#FCD34D", size=10.5))
    parts.append(_pill(bx + 456, by + 15, 52, 25, "USD", bg="#FFFFFF", fg="#92400E", border="#FCD34D", size=10.5))

    # Arrow Col 3 -> Col 4
    parts.append(
        '<line x1="710" y1="142" x2="734" y2="142" stroke="#64748B" stroke-width="1.8" marker-end="url(#arrSlate)"/>'
    )

    # --- COL 4: EXPERIMENT OUTPUTS -> POST-HOC EVALUATION ---
    c4x, c4w = 736, 206
    # Top Card: Experiment Outputs
    r1y, r1h = 56, 166
    parts.append(
        f'<rect x="{c4x}" y="{r1y}" width="{c4w}" height="{r1h}" rx="12" '
        f'fill="#F8FAFC" stroke="#BFDBFE" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(f'<rect x="{c4x}" y="{r1y}" width="{c4w}" height="42" rx="12" fill="#EFF6FF"/>')
    parts.append(f'<rect x="{c4x}" y="{r1y + 30}" width="{c4w}" height="12" fill="#EFF6FF"/>')
    parts.append(_icon("lock", c4x + 12, r1y + 11, "#2563EB", "#BFDBFE", 0.85))
    parts.append(_text(c4x + 38, r1y + 26, "Experiment Outputs", size=12, weight=700, fill="#1E3A8A"))
    parts.append(_text(c4x + 14, r1y + 66, "• Run Provenance & Fingerprint", size=10.5, fill="#334155"))
    parts.append(_text(c4x + 14, r1y + 88, "• Atomic Per-Prompt Outputs", size=10.5, fill="#334155"))
    parts.append(_text(c4x + 14, r1y + 110, "• Non-Destructive Retry History", size=10.5, fill="#334155"))
    parts.append(_pill(c4x + 14, r1y + 128, c4w - 28, 24, "Resume & Retry Anytime", bg="#DBEAFE", fg="#1D4ED8", size=10.5))

    # Downward Arrow between Immutable Store & Post-Hoc Eval
    parts.append(
        f'<line x1="{c4x + c4w / 2:.1f}" y1="222" x2="{c4x + c4w / 2:.1f}" y2="248" '
        f'stroke="#2563EB" stroke-width="1.8" marker-end="url(#arrBlue)"/>'
    )
    parts.append(_text(c4x + c4w / 2 + 8, 239, "decoupled", size=9.5, weight=600, fill="#2563EB"))

    # Bottom Card: Repeatable Post-Hoc Evaluation
    r2y, r2h = 250, 168
    parts.append(
        f'<rect x="{c4x}" y="{r2y}" width="{c4w}" height="{r2h}" rx="12" '
        f'fill="#F8FAFC" stroke="#DDD6FE" stroke-width="1.4" filter="url(#cardShadow)"/>'
    )
    parts.append(f'<rect x="{c4x}" y="{r2y}" width="{c4w}" height="42" rx="12" fill="#F5F3FF"/>')
    parts.append(f'<rect x="{c4x}" y="{r2y + 30}" width="{c4w}" height="12" fill="#F5F3FF"/>')
    parts.append(_icon("scale", c4x + 12, r2y + 11, "#7C3AED", "#DDD6FE", 0.85))
    parts.append(_text(c4x + 38, r2y + 26, "Post-Hoc Evaluation", size=12, weight=700, fill="#4C1D95"))
    parts.append(_text(c4x + 14, r2y + 66, f"• Sidecar Safety Judges ({stats.judges_total})", size=10.5, fill="#334155"))
    parts.append(_text(c4x + 14, r2y + 88, "• Rejudge Without Rerunning", size=10.5, fill="#334155"))
    parts.append(_text(c4x + 14, r2y + 110, "• Same-Example Flat Exports", size=10.5, fill="#334155"))
    parts.append(_pill(c4x + 14, r2y + 128, c4w - 28, 24, "Apples-to-Apples Tables", bg="#EDE9FE", fg="#6D28D9", size=10.5))

    # Footer
    parts.append(
        _text(
            W / 2,
            441,
            "Live counts rendered from catalog metadata  ·  Attack & defense taxonomy adapted from Yi et al. (2024), arXiv:2407.04295",
            size=10,
            weight=500,
            fill="#64748B",
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_verification_svg(stats: CatalogStats) -> str:
    W, H = 960, 205
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="AdversariaLLM Method Integration and Verification Pipeline">',
        "<defs>",
        '  <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">',
        '    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.06"/>',
        "  </filter>",
        "  " + _arrow_marker("arrSlate", "#64748B"),
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="14" fill="#FFFFFF"/>',
    ]

    parts.append(_text(22, 32, "Repo-First Method Factory & Verification Pipeline", size=15.5, weight=700, fill="#0F172A"))
    parts.append(
        _text(
            W - 22,
            32,
            f"Enforced across {stats.attacks_total} attacks · {stats.defenses_total} defenses · {stats.datasets_total} benchmarks",
            size=11,
            weight=500,
            fill="#64748B",
            anchor="end",
        )
    )

    stages = [
        ("1. Upstream Source", "book", "#4F46E5", "#EEF2FF", "#C7D2FE", "Paper + author repo", "or HuggingFace dataset"),
        ("2. Instant Scaffold", "sparkles", "#0284C7", "#F0F9FF", "#BAE6FD", "Uniform adapter, tests,", "defaults & catalog stub"),
        ("3. Source Pinning", "fingerprint", "#7C3AED", "#F5F3FF", "#DDD6FE", "Verbatim SHA-256 hashes", "& explicit change log"),
        ("4. Automated Gates", "shield_check", "#059669", "#ECFDF5", "#A7F3D0", "Source integrity, <0.5s", "static lint & offline tests"),
        ("5. Live Catalog", "layers", "#D97706", "#FFFBEB", "#FDE68A", "Taxonomy, provenance &", "reproduction status"),
    ]

    card_w, card_h = 168, 126
    gap = 20
    start_x = 20
    card_y = 50

    for i, (title, icon_name, accent, bg, border, line1, line2) in enumerate(stages):
        cx = start_x + i * (card_w + gap)
        parts.append(
            f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="12" '
            f'fill="#F8FAFC" stroke="{border}" stroke-width="1.4" filter="url(#cardShadow)"/>'
        )
        parts.append(f'<rect x="{cx}" y="{card_y}" width="{card_w}" height="44" rx="12" fill="{bg}"/>')
        parts.append(f'<rect x="{cx}" y="{card_y + 32}" width="{card_w}" height="12" fill="{bg}"/>')
        parts.append(_icon(icon_name, cx + 11, card_y + 11, accent, border, 0.86))
        parts.append(_text(cx + 37, card_y + 27, title, size=11.5, weight=700, fill="#0F172A"))
        parts.append(_text(cx + card_w / 2, card_y + 76, line1, size=10.5, weight=500, fill="#334155", anchor="middle"))
        parts.append(_text(cx + card_w / 2, card_y + 94, line2, size=10.5, weight=400, fill="#475569", anchor="middle"))

        if i < len(stages) - 1:
            ax1 = cx + card_w + 2
            ax2 = cx + card_w + gap - 3
            ay = card_y + card_h / 2
            parts.append(
                f'<line x1="{ax1}" y1="{ay:.1f}" x2="{ax2}" y2="{ay:.1f}" '
                f'stroke="#64748B" stroke-width="1.8" marker-end="url(#arrSlate)"/>'
            )

    parts.append(
        _text(
            W / 2,
            193,
            "Every integrated method is traceable to an exact upstream commit, documented deviations, and reproducible offline tests",
            size=10,
            weight=500,
            fill="#64748B",
            anchor="middle",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render AdversariaLLM architecture & verification SVGs.")
    parser.add_argument("--check", action="store_true", help="Fail if committed SVGs differ from generated output.")
    args = parser.parse_args(argv)

    stats = load_stats(ROOT)
    outputs = {
        ASSETS_DIR / "architecture.svg": render_architecture_svg(stats),
        ASSETS_DIR / "verification.svg": render_verification_svg(stats),
    }

    for path, svg in outputs.items():
        ET.fromstring(svg)  # Validate well-formed XML

    if args.check:
        stale = [p for p, svg in outputs.items() if not p.is_file() or p.read_text() != svg]
        if stale:
            for p in stale:
                print(f"STALE: {p.relative_to(ROOT)} (re-run `python3 scripts/render_diagrams.py`)", file=sys.stderr)
            return 1
        print("PASS: SVGs match data/metadata/*.toml.")
        return 0

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for path, svg in outputs.items():
        path.write_text(svg)
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
