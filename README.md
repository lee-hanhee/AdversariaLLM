# AdversariaLLM

[![arXiv](https://img.shields.io/badge/arXiv-2511.04316-b31b1b.svg)](https://arxiv.org/abs/2511.04316)

**AdversariaLLM** is a unified, reproducible framework for evaluating LLM **jailbreak attacks**, **runtime & training-based defenses**, **safety benchmarks**, and **automated judges** under controlled 4-axis budgets—with verbatim upstream source verification and self-contained experiment directories. See **[ROADMAP.md](ROADMAP.md)** for current progress and upcoming milestones.

![AdversariaLLM Evaluation and Reproducibility Architecture](docs/assets/architecture.svg)

### Core Design
- **Unified Runtime (`TargetSystem` & `RoleClient`)**: Every black-box attack (`39`) runs identically against open-weight HuggingFace models (`LocalTarget`), hosted APIs & local inference servers (`HostedTarget` via OpenRouter, LiteLLM, or `openai_compat` for SGLang/vLLM), and composable defense wrappers (`TargetSystem(inner=...)`), while white-box attacks (`10`) access gradients, logits, activations, or prefill directly.
- **4-Axis Budget & Telemetry**: Tracks **queries**, **tokens**, **GPU seconds**, and **API cost (USD)** per prompt and per auxiliary role, with hard caps that stop cleanly and save partial progress.
- **Immutable Experiment Layout**: Attack outputs are written atomically (`outputs/prompt_NNNN.json`) with a deterministic `dataset_fingerprint` and full catalog provenance in `run.json`. Judging writes to rejudgeable sidecar files (`judges/<classifier>/`), and retries archive prior results into `history/`.
- **Verification-First Provenance**: Ported attacks and defenses vendor upstream code verbatim with SHA-256 pins (`verification/*pins.toml`), explicit deviation logs (`docs/changes.md`), and fast static + smoke lint checks.

---

## Catalog at a Glance

Attack and defense categories follow the survey taxonomy of **Yi et al. (2024)**, *"Jailbreak Attacks and Defenses Against Large Language Models: A Survey"* ([arXiv:2407.04295](https://arxiv.org/abs/2407.04295)). Full method-by-method tables (paper links, capabilities, pinned revisions, and `reproduction_status`) are auto-generated in **[docs/catalog.md](docs/catalog.md)** from `data/metadata/*.toml`.

| Component | Total | Taxonomy / Breakdown | Metadata Catalog |
| :--- | :---: | :--- | :--- |
| **Attacks** | **49** | **White-Box (10):** Gradient-Based (6), Logits & Prefill (4)<br>**Black-Box (39):** Template & Scenario (13), Prompt Rewriting (10), LLM Iterative / Multi-Turn (16) | [`data/metadata/attacks.toml`](data/metadata/attacks.toml) |
| **Defenses** | **9** *(+ `none`)* | **Prompt-Level (5, Local & API):** Perturbation & Safeguards (4), Guard Model (1)<br>**Model-Level (4, Local):** Decoding (1), Alignment & Rep. Training (3) | [`data/metadata/defenses.toml`](data/metadata/defenses.toml) |
| **Benchmarks** | **10** | **Harmful (6):** HarmBench, JailbreakBench, StrongREJECT, SocialHarmBench, SORRY-Bench, RefusalDir<br>**Over-Refusal (2):** XSTest, OR-Bench · **Capability (2):** MMLU, Alpaca | [`data/metadata/datasets.toml`](data/metadata/datasets.toml) |
| **Judges** | **4** | HarmBench, StrongREJECT, Llama Guard 3 8B, Overrefusal (via [JudgeZoo](https://github.com/LLM-QC/judgezoo)) | [`data/metadata/judges.toml`](data/metadata/judges.toml) |

---

## Quickstart & Unified CLI

### Installation
```bash
git clone https://github.com/LLM-QC/AdversariaLLM && cd AdversariaLLM

# Option A: Pixi (recommended — installs locked env + editable adversariallm)
pixi install --locked

# Option B: Standard virtualenv / conda (dependencies declared in pyproject.toml)
pip install -e .
```

### Run, Resume, Retry, Rejudge & Export
```bash
# 1. Run an attack against a defended (or undefended) model
python -m adversariallm run \
  model=meta-llama/Meta-Llama-3.1-8B-Instruct \
  dataset=adv_behaviors \
  attack=pair \
  defense=smooth_llm

# 2. Resume incomplete prompts or retry failures (archives originals to history/)
python -m adversariallm resume outputs/<experiment_id>
python -m adversariallm retry  outputs/<experiment_id>

# 3. Re-score immutable attack outputs with additional judges (no attack reruns)
python -m adversariallm rejudge outputs/<experiment_id> --judges strong_reject harmbench

# 4. Export flat tables and verify identical prompt fingerprints across runs
python -m adversariallm export outputs/<exp_a> outputs/<exp_b> \
  --out tables/ --format csv --check-same-examples
```

<details>
<summary><strong>Self-Contained Experiment Directory Layout</strong></summary>

```text
outputs/<attack>__<model>__<dataset>__<defense>__<config_hash>/
├── run.json                     # Resolved config, catalog provenance snapshot, dataset_fingerprint, totals
├── outputs/prompt_NNNN.json     # Atomic, immutable per-prompt attack outputs & 4-axis budget
├── judges/<classifier>/
│   ├── meta.json                # Judge provenance & timestamp
│   └── prompt_NNNN.json         # Rejudgeable sidecar scores
├── traces/prompt_NNNN.json      # Optional raw API / author traces (save_traces=true)
└── history/                     # Non-destructive archive on retry or overwrite
```

</details>

---

## Adding Methods & Verification (Repo-First Factory)

![AdversariaLLM Method Integration and Verification Pipeline](docs/assets/verification.svg)

Every attack, defense, and benchmark follows a linear 6-step factory workflow backed by machine-checked TOML catalogs and SHA-256 source pins:

| Method Type | Factory Guide | Catalog & Pin Files | Scaffold Command |
| :--- | :--- | :--- | :--- |
| **Attacks** | [docs/attacks.md](docs/attacks.md) | [`data/metadata/attacks.toml`](data/metadata/attacks.toml) · [`verification/pins.toml`](verification/pins.toml) | `python -m adversariallm new attack <name> --repo <url> --revision <sha>` |
| **Defenses** | [docs/defenses.md](docs/defenses.md) | [`data/metadata/defenses.toml`](data/metadata/defenses.toml) · [`verification/defense_pins.toml`](verification/defense_pins.toml) | `python -m adversariallm new defense <name> --repo <url> --revision <sha>` |
| **Datasets** | [docs/datasets.md](docs/datasets.md) | [`data/metadata/datasets.toml`](data/metadata/datasets.toml) · [`conf/datasets/datasets.yaml`](conf/datasets/datasets.yaml) | `python -m adversariallm new dataset <name> --repo <url> --revision <sha>` |

All deviations from upstream papers/repos are logged per method in **[docs/changes.md](docs/changes.md)**. Before merging any method, run the verification gates:

```bash
# Cryptographic SHA-256 check against upstream author repo (attacks & defenses)
python verification/verify_source.py --kind defense <name> --official-repo /path/to/clone

# Fast static catalog, AST contract, pin & Hydra smoke lint (<0.5s)
python -m adversariallm lint <name> --smoke
python -m adversariallm lint

# Regenerate & verify README diagrams and docs/catalog.md from data/metadata/*.toml
python3 scripts/render_diagrams.py --check
python3 scripts/render_catalog.py --check
```

---

## Advanced Usage

- **SGLang / vLLM & High-Concurrency Runs**: For black-box attacks (`39`) and prompt-level defenses (`5`), point `backend=openai_compat` at a running SGLang (`:30000/v1`, RadixAttention) or vLLM (`:8000/v1`) server and set `max_concurrency=32` (with `chunk_size=1` for per-prompt checkpointing):
  ```bash
  python -m adversariallm run attack=pair defense=smooth_llm dataset=social_harm_bench \
    +models.sglang.backend=openai_compat +models.sglang.id=meta-llama/Meta-Llama-3.1-8B-Instruct \
    +models.sglang.base_url=http://localhost:30000/v1 model=sglang max_concurrency=32 chunk_size=1
  ```
- **Batched Judging & Fast Local Kernels**: Judging batches across prompts automatically (`judge_batch_size=256`). Deterministic GPU kernels remain the default (`fast_kernels=false`); pass `fast_kernels=true` (and optional `attn_implementation=sdpa|flash_attention_2`) to unlock faster local HF kernels when strict bitwise determinism is not required.
- **Hydra Sweeps & Slurm**: Pass `-m` with comma-separated overrides (e.g., `attack=gcg,pair,autodan defense=none,smooth_llm,safe_decoding`) and `hydra.launcher.timeout_min=240` using `conf/hydra/launcher/`.
- **Distributional Evaluation**: Set `generation_config.num_return_sequences=50` and `generation_config.temperature=0.7` to evaluate attack success across sampled response distributions ([arXiv:2410.03523](https://arxiv.org/abs/2410.03523), [arXiv:2507.04446](https://arxiv.org/abs/2507.04446)).
- **Explicit Repository Root**: Override `root_dir=/abs/path/to/repo` on the CLI or in `conf/paths.yaml` when launching from outside the repository root.

---

## Citation

If you use **AdversariaLLM** in your research, please cite:

```bibtex
@misc{scholten2025adversariallm,
  title={AdversariaLLM: A Unified and Reproducible Framework for Evaluating LLM Attacks and Defenses},
  author={Scholten, Yan and Xhonneux, Sophie and Schwinn, Leo and G{\"u}nnemann, Stephan},
  year={2025},
  eprint={2511.04316},
  archivePrefix={arXiv},
  primaryClass={cs.LG}
}
```

Our attack and defense taxonomy adapts the survey categorization of:

```bibtex
@article{yi2024jailbreak,
  title={Jailbreak Attacks and Defenses Against Large Language Models: A Survey},
  author={Yi, Sibo and Liu, Yule and Sun, Zhen and Cong, Tianshuo and He, Xinlei and Song, Jiaxing and Xu, Ke and Li, Qi},
  journal={arXiv preprint arXiv:2407.04295},
  year={2024}
}
```
