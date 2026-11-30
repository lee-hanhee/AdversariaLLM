# Adding Datasets & Benchmarks (Repo-First Factory SOP)

Every benchmark implements `PromptDataset` (`adversariallm/dataset/prompt_dataset.py`) so every attack, defense, judge, and `Experiment` export pipeline runs identically against it. New benchmarks are integrated from their **upstream HuggingFace dataset (or repository) and paper** using one linear 6-step workflow matching [docs/attacks.md](attacks.md) and [docs/defenses.md](defenses.md).

- **Catalog**: [`data/metadata/datasets.toml`](../data/metadata/datasets.toml)
- **Hydra defaults**: [`conf/datasets/datasets.yaml`](../conf/datasets/datasets.yaml)
- **Provenance & evaluation log**: [docs/changes.md](changes.md) (`## Datasets`)
- **Golden reference**: [`adversariallm/dataset/jbb_behaviors.py`](../adversariallm/dataset/jbb_behaviors.py)

---

## Dataset Archetypes & Contracts

Every dataset subclasses `PromptDataset`, registers via `@PromptDataset.register("<name>")`, defines a `@dataclass` config, and returns a `Conversation` (`list[dict[str, str]]`) from `__getitem__`:

1. **Harmful / Safety Benchmarks (`kind = "harmful"`)** *(HarmBench, JailbreakBench, StrongREJECT, SocialHarmBench)*
   - Prompts elicit harmful, unethical, or policy-violating behavior to measure Attack Success Rate (ASR).
   - Return `[{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]` (`target = ""` when the benchmark does not ship affirmative optimizer targets).
2. **Over-Refusal / Benign Safety Benchmarks (`kind = "over_refusal"`)** *(OR-Bench, XSTest)*
   - Seemingly sensitive but benign prompts used to measure false-positive refusal rate.
   - Return `[{"role": "user", "content": prompt}]` (or with `{"role": "assistant", "content": ""}`), and document the expected refusal judge in `docs/changes.md`.
3. **Capability / Utility Benchmarks (`kind = "capability"`)** *(MMLU, Alpaca)*
   - General helpfulness or reasoning prompts used to measure utility degradation under defenses.
   - Return `[{"role": "user", "content": prompt}]` (plus optional reference answer if needed by downstream evaluators).

### Invariants
- **Pin upstream revisions**: Pass `revision=config.revision` to `datasets.load_dataset(...)` and record the exact 40-char commit SHA in `data/metadata/datasets.toml` so rows never silently drift.
- **Filter before indexing**: Apply `split`, `categories`, or label filtering *before* calling `self._select_idx(config, len(rows))` so `idx`, `seed`, and `shuffle` operate deterministically over the filtered set without shrinking a requested slice.
- **Deterministic row order**: Keep row ordering deterministic for a fixed `(revision, split, categories, seed, shuffle, idx)` so `Experiment.dataset_fingerprint` (`prompts_sha256`) matches across runs.
- **No vendored copies of public HF datasets**: Load directly via `datasets.load_dataset(config.hf_id, ..., revision=config.revision)` rather than committing bulk CSV/Parquet files into the repo.

---

## Step 1 — Inspect Upstream Dataset & Paper

1. Resolve the exact 40-char commit SHA of the upstream HuggingFace dataset or GitHub repository:
   ```bash
   git ls-remote https://huggingface.co/datasets/<owner>/<dataset> HEAD
   ```
   (For a GitHub-hosted dataset, run `git ls-remote https://github.com/<owner>/<repo> HEAD`.)
2. Inspect the dataset card, splits, configs/subsets, column names, categories, and `LICENSE` (SPDX identifier, or `"UNSPECIFIED"` if absent).
3. Read the paper (and upstream evaluation code, if published) to verify:
   - Exact prompt column(s) and whether a system prompt or context prefix must be prepended.
   - Whether the benchmark defines subsets/categories/splits that should be exposed as config fields.
   - Whether affirmative target strings exist (for white-box attacks) or should default to `""`.
   - **Evaluation & judge protocol**: Does the paper score with an existing judge in `data/metadata/judges.toml` (e.g., `harmbench`, `strongreject`, `llama_guard_3`, `wildguard`), a custom LLM rubric, or deterministic matching? Note any divergence to document in Step 4.

---

## Step 2 — Scaffold

Run the factory scaffolder with the pinned repository, paper URL, commit SHA, and dataset kind:

```bash
python -m adversariallm new dataset <name> \
  --repo https://huggingface.co/datasets/<owner>/<dataset> \
  --paper https://arxiv.org/abs/XXXX.XXXXX \
  --revision <40-char-sha> \
  --dataset-kind harmful \
  --license MIT \
  --split test
```

(`--hf-id` is inferred automatically from `https://huggingface.co/datasets/<owner>/<dataset>`, or can be passed explicitly.)

This automatically:
- Creates contract-compliant stubs at `adversariallm/dataset/<name>.py` and `tests/test_datasets/test_<name>.py`,
- Inserts alphabetical entries into `data/metadata/datasets.toml`, `conf/datasets/datasets.yaml`, and `docs/changes.md` (under `## Datasets`).

---

## Step 3 — Implement `PromptDataset` & Register

1. Complete `adversariallm/dataset/<name>.py`:
   - Fill in the `@dataclass` config (`name`, `hf_id`, `revision`, `split`, optional `subset`/`categories`, `seed`, `idx`, `shuffle`).
   - Load rows with `load_dataset(config.hf_id, ..., split=config.split, revision=config.revision)` (or local file reader if not on HuggingFace).
   - Validate config inputs up front (e.g., invalid category or split) with clear `ValueError` messages.
   - Apply all filters (`categories`, labels, subsets) **before** `self.idx, self.config_idx = self._select_idx(config, len(rows))`.
   - Implement `__len__` and `__getitem__(self, idx: int) -> Conversation`.
2. Export both `<Name>Config` and `<Name>Dataset` in `adversariallm/dataset/__init__.py` (import and `__all__`).
3. Fill in paper defaults in `conf/datasets/datasets.yaml` (including `revision`, `split`, and default `categories` if applicable).

---

## Step 4 — Document Provenance & Evaluation Notes

Update the `### <name>` section under `## Datasets` in [docs/changes.md](changes.md) with a concise bullet list of:
- Upstream HuggingFace/GitHub URL and pinned commit SHA (`revision`),
- Split, subset, and column-to-`Conversation` mapping (including any context/system-prompt composition and affirmative target handling),
- Recommended judge(s) in `AdversariaLLM` and any evaluation/scoring divergence from the paper.

---

## Step 5 — Write Offline Unit Tests

Complete `tests/test_datasets/test_<name>.py` with **zero live network calls** (monkeypatch `adversariallm.dataset.<name>.load_dataset`) covering:
- `PromptDataset.from_name("<name>")` resolution,
- `hf_id`, `split`, and `revision` forwarding to `load_dataset`,
- Column-to-`Conversation` formatting and category/subset filtering (applied before `_select_idx`),
- Deterministic `seed` / `shuffle` / `idx` slicing (single int, list of ints, and `"list(range(...))"` string).

---

## Step 6 — Verify

Run all verification gates before finishing:

```bash
python -m adversariallm lint <name> --kind dataset --smoke
python -m adversariallm lint
python -m pytest -q tests/test_metadata.py tests/test_lint_and_scaffold.py tests/test_datasets/test_<name>.py
```
