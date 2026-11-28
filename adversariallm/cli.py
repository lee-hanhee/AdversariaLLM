"""Unified CLI for AdversariaLLM: run, resume, retry, rejudge, and export."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from omegaconf import OmegaConf

from .dataset import PromptDataset
from .io_utils import Experiment, RunConfig, export_tables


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adversariallm",
        description="Run, resume, retry, rejudge, and export reproducible AdversariaLLM experiments.",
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
    raise ValueError(f"Unknown command: {args.command}")
