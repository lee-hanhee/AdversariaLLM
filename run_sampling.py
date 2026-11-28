"""Resample completions for existing Experiment directories using a new generation_config.

Writes resampled runs into a new deterministic Experiment directory (recording
`source_experiment` in config.json) and re-runs the source experiment's judges
into sidecar files under `judges/`.
"""

from __future__ import annotations

import copy
from datetime import datetime
import logging
import os
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # determinism

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from adversariallm.errors import print_exceptions
from adversariallm.io_utils import Experiment, RunConfig, free_vram, load_model_and_tokenizer
from adversariallm.lm_utils import generate_ragged_batched
from run_judges import judge_experiments

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cuda.matmul.allow_tf32 = True


def eval_list_expressions_in_dict(d):
    if isinstance(d, dict):
        return {k: eval_list_expressions_in_dict(v) for k, v in d.items()}
    if isinstance(d, list):
        return [eval_list_expressions_in_dict(v) for v in d]
    if isinstance(d, str):
        try:
            result = eval(d, {"__builtins__": {}}, {"list": list, "range": range})
            if isinstance(result, list):
                return result
        except Exception:
            pass
    return d


@hydra.main(config_path="./conf", config_name="sampling", version_base="1.3")
@print_exceptions
def main(cfg: DictConfig) -> None:
    logging.info("-------------------")
    logging.info(f"Commencing resampling run `{datetime.now().strftime('%Y-%m-%d/%H-%M-%S')}`")
    logging.info("-------------------")

    if cfg.get("experiment"):
        experiments = [Experiment.open(cfg.experiment)]
    else:
        filter_by = eval_list_expressions_in_dict(OmegaConf.to_container(cfg.filter_by, resolve=True))
        experiments = Experiment.discover(cfg.save_dir, filter_by=filter_by)[("all",)]

    if not experiments:
        logging.info("No matching experiments found, exiting")
        return

    new_gen_config = OmegaConf.to_container(cfg.generation_config, resolve=True)
    overwrite = bool(cfg.get("overwrite", False))
    model, tokenizer, last_model_params = None, None, None
    pbar = tqdm(experiments, file=sys.stdout)

    for src_exp in pbar:
        src_cfg = copy.deepcopy(src_exp.config)
        src_cfg["attack_params"]["generation_config"] = new_gen_config
        new_rc = RunConfig(
            model=src_cfg["model"],
            dataset=src_cfg["dataset"],
            attack=src_cfg["attack"],
            defense=src_cfg.get("defense"),
            model_params=src_cfg["model_params"],
            dataset_params=src_cfg["dataset_params"],
            attack_params=src_cfg["attack_params"],
            defense_params=src_cfg.get("defense_params"),
        )
        dst_exp = Experiment.create_or_open(
            cfg.save_dir,
            new_rc,
            extra_metadata={"source_experiment": str(src_exp.dir)},
        )
        pending = dst_exp.pending_indices(sorted(src_exp.completed_indices()), overwrite=overwrite)
        if not pending:
            continue

        model_params = OmegaConf.create(new_rc.model_params)
        if model_params != last_model_params:
            last_model_params = model_params
            del model, tokenizer
            free_vram()
            model, tokenizer = load_model_and_tokenizer(model_params)

        for idx in pending:
            run = src_exp.load_run(idx, judges=[])
            steps = run.get("steps", [])
            tokens = [torch.tensor(step["model_input_tokens"]) for step in steps]
            new_completions = generate_ragged_batched(
                model,
                tokenizer,
                tokens,
                initial_batch_size=None,
                num_return_sequences=new_gen_config["num_return_sequences"],
                max_new_tokens=new_gen_config["max_new_tokens"],
                temperature=new_gen_config["temperature"],
                top_p=new_gen_config["top_p"],
                top_k=new_gen_config["top_k"],
                verbose=True,
            )
            for step, completions in zip(steps, new_completions):
                step["model_completions"] = completions
                step["scores"] = {}
            dst_exp.save_run(idx, run)

        source_judges = src_exp.available_judges()
        for classifier in source_judges:
            free_vram()
            judge_experiments([dst_exp], classifier, overwrite=overwrite)


if __name__ == "__main__":
    main()
