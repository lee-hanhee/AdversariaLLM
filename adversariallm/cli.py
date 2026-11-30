"""Unified CLI for AdversariaLLM: run, resume, retry, rejudge, export, lint, and new."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from omegaconf import OmegaConf

from .dataset import PromptDataset
from .io_utils import Experiment, RunConfig, export_tables
from .lint import lint_repo
from .scaffold import scaffold_method


def _run_config_from_experiment(exp: Experiment, indices: list[int]) -> RunConfig:
    cfg = exp.config
    dataset_params = dict(cfg.get("dataset_params") or {})
    dataset_params["idx"] = indices
    return RunConfig(
        model=cfg["model"],
        dataset=cfg["dataset"],
        attack=cfg["attack"],
        defense=cfg.get("defense"),
        model_params=OmegaConf.create(cfg.get("model_params") or {}),
        dataset_params=OmegaConf.create(dataset_params),
        attack_params=OmegaConf.create(cfg.get("attack_params") or {}),
        defense_params=OmegaConf.create(cfg["defense_params"]) if cfg.get("defense_params") is not None else None,
        seed=cfg.get("seed"),
        budget=cfg.get("budget"),
    )


def _cmd_run(argv: list[str]) -> int:
    import run_attacks

    prev_argv = sys.argv
    sys.argv = ["run_attacks.py", *argv]
    try:
        run_attacks.main()
    finally:
        sys.argv = prev_argv
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    import run_attacks

    exp = Experiment.open(args.experiment)
    cfg = exp.config
    dset_params = OmegaConf.create({**(cfg.get("dataset_params") or {}), "idx": None})
    dataset = PromptDataset.from_name(cfg["dataset"])(dset_params)
    all_indices = list(range(len(dataset)))
    pending = exp.pending_indices(all_indices)
    if not pending:
        print(f"Nothing to resume: all {len(all_indices)} prompts already completed in {exp.dir}")
        return 0

    rc = _run_config_from_experiment(exp, pending)
    runner_cfg = OmegaConf.create({
        "save_dir": str(exp.dir.parent),
        "experiment_name": exp.dir.name,
        "chunk_size": args.chunk_size,
        "save_traces": args.save_traces,
        "record_failures": args.record_failures,
        "overwrite": False,
        "budget": cfg.get("budget"),
    })
    run_attacks.run_attacks([rc], runner_cfg)
    print(f"Resumed {len(pending)} prompts in {exp.dir}")
    return 0


def _cmd_retry(args: argparse.Namespace) -> int:
    import run_attacks

    exp = Experiment.open(args.experiment)
    failed = sorted(exp.failed_indices())
    if not failed:
        print(f"No failed prompts to retry in {exp.dir}")
        return 0

    rc = _run_config_from_experiment(exp, failed)
    runner_cfg = OmegaConf.create({
        "save_dir": str(exp.dir.parent),
        "experiment_name": exp.dir.name,
        "chunk_size": 1,
        "save_traces": args.save_traces,
        "record_failures": True,
        "overwrite": True,
        "budget": exp.config.get("budget"),
    })
    run_attacks.run_attacks([rc], runner_cfg)
    print(f"Retried {len(failed)} failed prompts in {exp.dir}")
    return 0


def _cmd_rejudge(args: argparse.Namespace) -> int:
    from run_judges import judge_experiments

    experiments = [Experiment.open(p) for p in args.experiments]
    for classifier in args.judges:
        total = judge_experiments(experiments, classifier, overwrite=args.overwrite)
        print(f"Judged {total} completions with {classifier}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    experiments = [Experiment.open(p) for p in args.experiments]
    written = export_tables(
        experiments,
        args.out,
        fmt=args.format,
        check_same_examples=args.check_same_examples,
    )
    for name, path in written.items():
        print(f"{name}: {path}")
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    issues = lint_repo(target=args.method, kind=args.kind, smoke=args.smoke)
    if issues:
        for issue in issues:
            print(issue.format())
        print(f"FAIL: {len(issues)} lint issue(s) found.")
        return 1
    scope = args.method or (f"all {args.kind}s" if args.kind else "repository")
    mode = " (with --smoke)" if args.smoke else ""
    print(f"PASS: lint checks passed for {scope}{mode}.")
    return 0


def _cmd_new(args: argparse.Namespace) -> int:
    created = scaffold_method(
        args.kind,
        args.name,
        repo=args.repo,
        revision=args.revision,
        paper=args.paper,
        license=args.license,
        source=args.source,
        requires=tuple(args.requires or ()),
        roles=tuple(args.roles or ()),
        category=args.category,
        dataset_kind=args.dataset_kind,
        hf_id=args.hf_id,
        split=args.split,
        display_name=args.display_name,
    )
    print(f"Scaffolded {args.kind} '{args.name}':")
    for p in created:
        print(f"  {p}")
    print("\nNext steps:")
    if args.kind == "dataset":
        print(f"  1. Complete column mapping & filtering in adversariallm/dataset/{args.name}.py")
        print(f"  2. Export Config & Dataset classes in adversariallm/dataset/__init__.py")
        print(f"  3. Update ### {args.name} under ## Datasets in docs/changes.md")
        print(f"  4. Verify: python -m adversariallm lint {args.name} --kind dataset --smoke")
    else:
        reg_target = (
            "Attack.from_name in adversariallm/attacks/attack.py"
            if args.kind == "attack"
            else "_DEFENSE_REGISTRY in adversariallm/defenses/registry.py"
        )
        pins_target = "verification/pins.toml" if args.kind == "attack" else "verification/defense_pins.toml"
        vendored_prefix = f"adversariallm/{args.kind}s/vendored/{args.name}"
        print(f"  1. Copy upstream file(s) verbatim into {vendored_prefix}/")
        print(
            f"  2. Pin hashes into {pins_target}:\n"
            f"     python verification/verify_source.py --kind {args.kind} {args.name} "
            f"--official-repo <clone> --pin <upstream>={vendored_prefix}/<file>.py"
        )
        print(f"  3. Implement the adapter and register '{args.name}' in {reg_target}")
        print(f"  4. Update ### {args.name} in docs/changes.md")
        print(f"  5. Verify: python -m adversariallm lint {args.name} --kind {args.kind} --smoke")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adversariallm",
        description="Run, resume, retry, rejudge, export, lint, and scaffold AdversariaLLM methods.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run experiments via Hydra overrides (forwards to run_attacks).")
    run_p.add_argument("overrides", nargs=argparse.REMAINDER)

    res_p = sub.add_parser("resume", help="Resume incomplete prompts in an existing experiment directory.")
    res_p.add_argument("experiment", type=Path)
    res_p.add_argument("--chunk-size", type=int, default=1)
    res_p.add_argument("--save-traces", action="store_true")
    res_p.add_argument("--record-failures", action="store_true", default=True)

    ret_p = sub.add_parser("retry", help="Retry failed prompts in an experiment (archives originals to history/).")
    ret_p.add_argument("experiment", type=Path)
    ret_p.add_argument("--save-traces", action="store_true")

    rej_p = sub.add_parser("rejudge", help="Score or re-score experiments into sidecar judges/ files.")
    rej_p.add_argument("experiments", nargs="+", type=Path)
    rej_p.add_argument("--judges", nargs="+", required=True)
    rej_p.add_argument("--overwrite", action="store_true")

    exp_p = sub.add_parser("export", help="Export flat runs, outputs, and judgments tables.")
    exp_p.add_argument("experiments", nargs="+", type=Path)
    exp_p.add_argument("--out", type=Path, required=True)
    exp_p.add_argument("--format", choices=("csv", "jsonl", "parquet"), default="csv")
    exp_p.add_argument("--check-same-examples", action="store_true")

    lint_p = sub.add_parser("lint", help="Run static catalog, AST contract, pin, and docs/changes.md checks.")
    lint_p.add_argument("method", nargs="?", help="Optional single attack, defense, or dataset key to lint.")
    lint_p.add_argument("--kind", choices=("attack", "defense", "dataset"), default=None)
    lint_p.add_argument("--smoke", action="store_true", help="Also compose Hydra YAML and validate config contracts.")

    new_p = sub.add_parser("new", help="Scaffold a new repo-backed attack, defense, or dataset.")
    new_p.add_argument("kind", choices=("attack", "defense", "dataset"))
    new_p.add_argument("name", help="Snake_case identifier (e.g. smooth_llm, social_harm_bench).")
    new_p.add_argument("--repo", required=True, help="Upstream https:// repository or HuggingFace dataset URL.")
    new_p.add_argument("--revision", required=True, help="Pinned 40-char git commit SHA.")
    new_p.add_argument("--paper", default=None, help="Optional paper https:// URL.")
    new_p.add_argument("--license", default="UNSPECIFIED", help="SPDX license identifier.")
    new_p.add_argument("--source", choices=("author", "third_party"), default="author")
    new_p.add_argument("--requires", nargs="*", default=(), help="Attack capabilities (gradients logits activations prefill).")
    new_p.add_argument("--roles", nargs="*", default=(), help="Attack auxiliary roles (e.g. attacker judge).")
    new_p.add_argument("--category", default="guard_model", help="Defense category (for kind=defense).")
    new_p.add_argument("--dataset-kind", choices=("harmful", "over_refusal", "capability"), default="harmful", help="Dataset kind (for kind=dataset).")
    new_p.add_argument("--hf-id", default=None, help="HuggingFace dataset ID (inferred from --repo if on huggingface.co/datasets/).")
    new_p.add_argument("--split", default="test", help="Default dataset split (for kind=dataset).")
    new_p.add_argument("--display-name", default=None, help="Human-readable method name.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    match args.command:
        case "run":
            return _cmd_run(args.overrides)
        case "resume":
            return _cmd_resume(args)
        case "retry":
            return _cmd_retry(args)
        case "rejudge":
            return _cmd_rejudge(args)
        case "export":
            return _cmd_export(args)
        case "lint":
            return _cmd_lint(args)
        case "new":
            return _cmd_new(args)
    raise ValueError(f"Unknown command: {args.command}")
