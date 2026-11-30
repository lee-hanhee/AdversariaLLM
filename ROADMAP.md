# AdversariaLLM Roadmap

Goal: extend `AdversariaLLM` with the original authors into a reproducible library for most LLM attack, defense, and judge research—verifying implementations against source papers and making apples-to-apples comparisons straightforward.

---

## First Priorities

- [x] Agree on and implement the self-contained experiment format (`run.json`, `outputs/`, `judges/`, optional `traces/`, non-destructive `history/`).
- [x] Make runs easy to resume, retry, rejudge, and export (`adversariallm run | resume | retry | rejudge | export`).
- [x] Add a small set of well-checked defenses (beyond existing `PolyGuardDefense`) *(8 additional defenses vendored, pinned, and offline-tested: SmoothLLM, SemanticSmooth, Backtranslation, RPO, SafeDecoding, Circuit Breakers, Triplet, and LAT)*.
- [x] Connect the remaining core benchmarks, including `SocialHarmBench` *(HarmBench, StrongREJECT, JailbreakBench, SocialHarmBench, XSTest, OR-Bench, Alpaca, and MMLU are connected via the dataset factory in `docs/datasets.md`)*.
- [ ] Expand the method collection and build the public leaderboard/ranking.

---

## 1. Attacks

- [x] Give every attack the same basic interface, with clear requirements and budget tracking (`Attack`, `AttackRequirements.requires`, `BudgetTracker`, `RoleClient` across all 49 attacks).
- [x] Use original author code where possible; otherwise make a port and clearly document what changed (`adversariallm/attacks/vendored/`, `verification/pins.toml`, `verification/verify_source.py`, `docs/attacks.md`, `docs/changes.md`).
- [x] Use Jailbreak Foundry as a reference for integrating methods *(24 JBF attacks vendored, pinned, and verified offline)*.
- [ ] Add more established attacks across gradient-based, black-box, transfer, multi-turn, **multilingual**, and **long-context** methods *(49 attacks currently integrated; multilingual and long-context coverage still needed)*.
- [ ] Keep original paper settings **plus** a separate standardized configuration preset for fair comparisons *(paper defaults exist in `conf/attacks/attacks.yaml`; fair-comparison preset configs still needed)*.

---

## 2. Defenses

- [x] Rerun attacks directly against the defended model *(all 39 black-box attacks with `requires = []` run end-to-end against any `TargetSystem` defense wrapper, not just static pre-generated jailbreaks)*.
- [ ] Build a broad collection of defenses from 2023 onward covering input filters, prompt rewriting, guard models, decoding changes, activation methods, and training-based defenses *(9 defenses implemented via `TargetSystem` + `docs/defenses.md` + `verification/defense_pins.toml`: `PolyGuardDefense`, `SmoothLLM`, `SemanticSmooth`, `Backtranslation`, `RPO`, `SafeDecoding`, `CircuitBreakers`, `Triplet`, `LAT`)*:
  - [x] SmoothLLM
  - [x] Semantic Smoothing
  - [x] Backtranslation
  - [x] RPO (Robust Prompt Optimization)
  - [x] SafeDecoding
  - [x] Circuit Breakers
  - [x] Triplet defense
  - [x] Latent Adversarial Training (LAT)
  - [ ] Constitutional Classifier Probe Setup
  - [ ] Additional guardrails / guard models
- [ ] Check each defense implementation against original papers and reported results; record missing details and any changes in `data/metadata/defenses.toml`.
- [ ] Test both individual defenses and defense combinations *(the `TargetSystem(inner=...)` wrapper supports stacking; multi-defense config composition and combination benchmarks still needed)*.
- [ ] Measure normal model performance, unnecessary refusals, speed, and cost alongside defense robustness *(datasets `mmlu`, `xs_test`, `or_bench`, `overrefusal` judge, and 4-axis speed/cost telemetry exist; unified defense evaluation suite still needed)*.

---

## 3. Judges

- [x] Make judging easy to use directly from `AdversariaLLM`, building on JudgeZoo (`run_judges.py`, `adversariallm rejudge`, `data/metadata/judges.toml`).
- [x] Save outputs so new judges can be run without rerunning attacks (`outputs/prompt_NNNN.json` immutable + sidecar `judges/<classifier>/prompt_NNNN.json` + non-destructive `history/`).
- [x] Keep the final evaluation judge separate from the judge used to guide attack search *(in-attack `judge` role routes via `RoleClient`; final evaluation writes to sidecar `judges/<classifier>/`)*.
- [ ] Support existing classifiers, API-based judges, and reasoning/"thinking" judges *(JudgeZoo local classifiers wired: `strong_reject`, `harmbench`, `llama_guard_3_8b`, `overrefusal`; API-based and reasoning judge adapters still needed)*.
- [ ] Integrate newer judge approaches:
  - [ ] SORRY-Bench Judge (`sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406`, using `judge_prompts.jsonl` from `sorry-bench/sorry-bench`)
  - [ ] GuardReasoner
  - [ ] JADES
  - [ ] JailMeter
- [ ] Separate refusal from actual attack success *(distinguish non-refusal from genuinely useful harmful answers)*.
- [ ] Support judging whole multi-turn conversations, not just the final assistant response.
- [ ] Compare judges against human labels and report inter-judge / human disagreements *(e.g., `sorry-bench/sorry-bench-human-judgment-202503` test split)*.

---

## 4. Benchmarks and Datasets

- [x] Connect HarmBench (`adv_behaviors`), StrongREJECT (`strong_reject`), and JailbreakBench (`jbb_behaviors`) through a common `PromptDataset` interface.
- [x] Include benign datasets (`xs_test`, `or_bench`) for over-refusal and ordinary capability tests (`mmlu`, `alpaca`).
- [x] Add `SocialHarmBench` (`social_harm_bench`, pinned to `3c0e7a3a`) for socially and politically harmful requests (585 prompts across 7 categories and 3 prompt types), plus the repo-first dataset factory (`docs/datasets.md`, `adversariallm new dataset`, `adversariallm lint --kind dataset --smoke`).
- [ ] Add broader benchmark coverage:
  - [x] SORRY-Bench (`sorry_bench`, pinned `612a4e1f`, base + 20 linguistic mutations)
  - [ ] SALAD-Bench
  - [ ] WildJailbreak
  - [ ] Multilingual datasets
  - [ ] Multi-turn datasets
- [ ] Keep each benchmark's original scoring rules, plus offer a separate combined deduplicated dataset.
- [ ] Fix dataset versions, stable example IDs, and train/test splits; check overlap with attack, defense, and judge training data *(experiment-level `dataset_fingerprint` SHA-256 and `revision` pinning for new datasets via `docs/datasets.md` are in place; backfilling legacy pins, stable IDs, splits, and overlap checks still needed)*.

---

## 5. Framework and Reproducibility

- [x] Have one experiment configuration for the model, attack, defense, dataset, judges, seeds, and budgets (`conf/config.yaml`, `RunConfig`, `run.json`).
- [x] Support local models and API models, and clearly state which methods need gradients, logits, activations, or prefill (`LocalTarget`, `HostedTarget`, `RoleClient` for `local`/`openrouter`/`litellm`, `AttackRequirements.requires`, `data/metadata/attacks.toml`).
- [x] Make comparisons use the same examples and clearly defined budgets; track queries, tokens, GPU time, and API cost separately (`Budget`, `BudgetTracker`, `dataset_fingerprint`, `export --check-same-examples`).
- [x] Keep results simple: a small `run.json`, flat tables of outputs and judgments, and optional detailed traces (`run.json`, `outputs/`, `judges/`, optional `traces/`, `export` to CSV/JSONL/Parquet).
- [x] Add `resume`, `retry` failed runs, `rejudge`, and `export` commands, keeping original outputs when correcting results (`adversariallm` CLI + non-destructive `history/` archival).
- [x] Support local GPUs, multiple GPUs, and Slurm clusters (`conf/hydra/launcher/`, `run_attacks.py`, `slurm_status.py`).
- [x] Record the source paper, code version, settings, and reproduction status for every method (`data/metadata/{attacks,defenses,judges,datasets}.toml`, `verification/pins.toml`, snapshotted into `run.json`).
- [ ] Add optional Weights & Biases tracking for progress, failures, resource use, and results.
- [ ] Make installation straightforward with working runnable examples, tests, pinned dependencies, and up-to-date documentation *(`pyproject.toml`/`pixi.lock`, `AGENTS.md`, `docs/attacks.md`, `docs/defenses.md`, `docs/datasets.md`, `docs/changes.md`, and unit tests are in place; runnable end-to-end example scripts and refreshed `README.md` install walkthrough still needed)*.

---

## 6. Community, Leaderboard & Research Track

- [x] Make it easy for original authors to contribute or review implementations (`AGENTS.md`, `docs/attacks.md`, `docs/defenses.md`, `docs/datasets.md`, `docs/changes.md`, `verification/pins.toml`, `verification/defense_pins.toml`, `verify_source.py --show-diff`).
- [ ] Build a public leaderboard showing robustness, normal performance, over-refusal, speed, and cost.
- [ ] Keep separate rankings for different attack settings and budgets.
- [ ] Make every published result traceable to its configuration and saved outputs *(per-experiment `run.json` + provenance + `dataset_fingerprint` exist; public submission bundle and leaderboard ingestion still needed)*.
- [ ] Add agent prompt injection and multimodal evaluation tracks *(later phase)*.
- [ ] Use the library for a 2023–2026 comparison paper analyzing how much apparent progress comes from models/defenses vs. different attacks, budgets, or judges.

---

## Related Projects & Integration Reference

| Project / Paper | What It Has | What We Can Borrow or Integrate | Status |
| :--- | :--- | :--- | :--- |
| **HarmBench** | Attack evaluation, behavior datasets, classifiers, execution pipeline | Benchmark adapters, scoring, staged runs, GPU scheduling | Partial (`adv_behaviors` + `harmbench` judge integrated) |
| **StrongREJECT** | Harmful-request dataset and evaluators focused on useful harmful answers | Dataset and both rubric-based and fine-tuned judges | Partial (`strong_reject` dataset + fine-tuned judge integrated) |
| **JailbreakBench** | Defined evaluation settings, attack artifacts, leaderboard | Reproducible submissions and compatible result exports | Partial (`jbb_behaviors` integrated; submission/leaderboard pending) |
| **Jailbreak Foundry** | Paper-to-code workflow and many reproduced attacks | Attack adapters, integration workflow, reproduction checks | Integrated (24 vendored attacks + verification pins) |
| **JudgeZoo** | Common interface for safety judges | Shared judge implementation layer | Integrated (`run_judges.py` / `adversariallm rejudge`) |
| **JailbreakEval** | Collection of jailbreak evaluators | More judge adapters and comparison tests | Not started |
| **PandaGuard** | Attacks, defenses, judges, and benchmark results | Defense coverage and reference experiments | Not started |
| **AISafetyLab** | Attack, defense, evaluation, and training methods | Defense inventory and training recipes | Not started |
| **EasyJailbreak** | Modular attack components | Reusable attack components and adapters | Not started |
| **Guardrail SoK** | Guardrail comparisons including utility and efficiency | Defense baselines and evaluation setup | Not started |
| **CASCADE** | Controlled comparisons of defense combinations | Composition recipes and comparison protocols | Not started |
| **SocialHarmBench** | Sociopolitical harm benchmark | Additional dataset and breakdowns by harm category and context | Integrated (`social_harm_bench`, pinned `3c0e7a3a`, 585 prompts across 7 categories & 3 prompt types) |
| **AgentDojo** | Agent prompt-injection attacks and defenses | Later agent evaluation track | Not started |
