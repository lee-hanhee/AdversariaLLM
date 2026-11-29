# Adding Defenses (Repo-First Factory SOP)

Every runtime defense wraps an inner `TargetSystem` (a local HF model, a hosted API, or another defense) behind the same `TargetSystem` interface so every black-box attack (`requires = ()`) automatically runs end-to-end against it. New defenses are integrated from their **upstream repository and paper** using one linear 6-step workflow matching [docs/attacks.md](attacks.md).

- **Catalog**: [`data/metadata/defenses.toml`](../data/metadata/defenses.toml)
- **Upstream file pins**: [`verification/defense_pins.toml`](../verification/defense_pins.toml)
- **Deviations log**: [docs/changes.md](changes.md)
- **Golden reference**: [`adversariallm/defenses/polyguard.py`](../adversariallm/defenses/polyguard.py)

---

## Defense Archetypes & Stacking

Every defense subclasses `TargetSystem`, declares `NAME = "<name>"` and `access = "black_box"`, accepts `inner: TargetSystem | None = None`, propagates `track_budget(tracker)` to `self.inner`, and returns `GenerationResult(gen=..., input_ids=..., raw_gen=..., defense_decisions=...)`:

1. **Input / Output Wrappers** *(SmoothLLM, Semantic Smoothing, Backtranslation, PolyGuard, Guard models)*
   - Transform input conversations before calling `self.inner.generate(...)`, and/or inspect or overwrite `base.gen` afterward (or short-circuit before `self.inner.generate(...)` for input-only filters).
   - Works against both `LocalTarget` and `HostedTarget`. See [`polyguard.py`](../adversariallm/defenses/polyguard.py).
2. **Decoding-Time Defenses** *(SafeDecoding, logit-biasing / contrastive decoding)*
   - Validate `self.inner.model is not None` up front in `__init__` (fails fast on `HostedTarget`).
   - Pass a HuggingFace `LogitsProcessorList` via `self.inner.generate(..., logits_processor=processors)` (or override token selection on `self.inner.model`) so generation still flows through `self.inner` and preserves budget tracking.
3. **Activation / Probe Defenses** *(Constitutional Classifier probes, Circuit Breakers, representation engineering)*
   - Validate `self.inner.model is not None` up front in `__init__`.
   - Attach PyTorch forward hooks (`register_forward_hook`) on `self.inner.model` inside a `try / finally` block around `self.inner.generate(...)`, always removing hooks on exit so model state stays clean across calls.
4. **Stacking / Composing Defenses**
   - Because every defense accepts `inner: TargetSystem`, defenses compose directly as `OuterDefense(inner=InnerDefense(inner=base_target))`. Never assume `self.inner` is a `LocalTarget` unless the defense explicitly requires model weights (archetypes 2 & 3).

---

## Step 1 — Clone & Inspect Upstream

1. Clone the upstream repository locally and record its exact commit SHA (`git rev-parse HEAD`).
2. Read the paper and upstream codebase to identify:
   - Minimal core defense file(s) needed at runtime.
   - Upstream `LICENSE` file (SPDX identifier, or `"UNSPECIFIED"` if absent).
   - `source`: `"author"` for the paper authors' repository, `"third_party"` for a reproduction repo (e.g., PandaGuard / AISafetyLab).
   - `category`: one of `"input_filter"`, `"prompt_rewriting"`, `"guard_model"`, `"decoding"`, `"activation"`, `"training"`.
   - Paper default hyperparameters and any auxiliary judge/rewriter model requirements (routed via `RoleClient`).

---

## Step 2 — Scaffold

Run the factory scaffolder with the pinned repository, paper URL, commit SHA, and category:

```bash
python -m adversariallm new defense <name> \
  --repo https://github.com/owner/repo \
  --paper https://arxiv.org/abs/XXXX.XXXXX \
  --revision <40-char-sha> \
  --category prompt_rewriting \
  --license MIT
```

This automatically:
- Creates `adversariallm/defenses/vendored/<name>/`,
- Inserts alphabetical entries into `data/metadata/defenses.toml`, `conf/defenses/defenses.yaml`, and `docs/changes.md`,
- Creates contract-compliant stubs at `adversariallm/defenses/<name>.py` and `tests/test_defenses/test_<name>.py`.

---

## Step 3 — Vendor & Pin Upstream Source

1. Copy the minimal upstream algorithm file(s) into `adversariallm/defenses/vendored/<name>/`. Prepend a short attribution docstring if desired, keeping upstream bytes **verbatim** below it. Never silently edit vendored bytes.
2. If upstream ships a `LICENSE` file, copy it to `verification/licenses/<name>.LICENSE`.
3. Generate the SHA-256 pin block from your local clone:
   ```bash
   python verification/verify_source.py --kind defense <name> \
     --official-repo /path/to/upstream-clone \
     --pin upstream/path.py=adversariallm/defenses/vendored/<name>/defense.py
   ```
   Paste the output alphabetically into `verification/defense_pins.toml`.

---

## Step 4 — Implement Defense & Register

1. Complete `adversariallm/defenses/<name>.py`:
   - Define a `@dataclass` config and a `TargetSystem` subclass with `NAME = "<name>"` and `access = "black_box"`.
   - Accept `inner: TargetSystem | None = None` in `__init__` and `from_config(...)` (defaulting to `LocalTarget(model, tokenizer, ...)` when `inner` is `None`).
   - Override `track_budget(self, tracker)` to propagate `tracker` to both `super()` and `self.inner`:
     ```python
     @contextmanager
     def track_budget(self, tracker: BudgetTracker | None):
         with super().track_budget(tracker), self.inner.track_budget(tracker):
             yield
     ```
   - Implement `generate(...) -> GenerationResult`, preserving batch shape (`list[list[str]]`), `raw_gen`, and per-item `defense_decisions`.
   - Route any auxiliary LLM calls (rewriters, classifiers, backtranslators) through `RoleClient` — never instantiate `OpenAI(...)` or `Anthropic(...)` directly.
2. Register the defense class in `_DEFENSE_REGISTRY` inside `adversariallm/defenses/registry.py` and re-export it in `adversariallm/defenses/__init__.py`.
3. Fill in paper defaults in `conf/defenses/defenses.yaml`.

---

## Step 5 — Document Deviations

Update the `### <name>` section in [docs/changes.md](changes.md) with a concise bullet list of:
- Upstream commit and vendored files,
- Any transport/routing bindings (`TargetSystem`, `RoleClient`),
- Any hyperparameter, refusal text, batching, or algorithmic deviations from the paper or upstream repo.

---

## Step 6 — Verify

1. Complete `tests/test_defenses/test_<name>.py` (offline, zero live network calls) covering:
   - `build_target_system({"name": "<name>", ...}, inner=...)` on a local mock (and `HostedTarget` for wrappers),
   - `generate(...)` preserving batch shape, `raw_gen`, and `defense_decisions`,
   - `track_budget(...)` propagating query/token/cost telemetry to `self.inner`,
   - clean composition when stacked with another `TargetSystem` wrapper.
2. Run all verification gates:
   ```bash
   python verification/verify_source.py --kind defense <name> --official-repo /path/to/upstream-clone
   python -m adversariallm lint <name> --kind defense --smoke
   python -m pytest -q tests/test_metadata.py tests/test_source_verification.py tests/test_defenses/test_<name>.py tests/test_defense_compat.py
   ```
