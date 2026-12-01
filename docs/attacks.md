# Adding Attacks (Repo-First Factory SOP)

Every new attack in `AdversariaLLM` is integrated directly from its **upstream repository and paper** using one linear 6-step workflow. Keep vendored upstream bytes intact, declare exact model capabilities (`requires`), record every deviation in [docs/changes.md](changes.md), and verify everything offline with `adversariallm lint` and `pytest`.

- **Catalogs**: [`data/metadata/attacks.toml`](../data/metadata/attacks.toml) (and sibling catalogs `defenses.toml`, `judges.toml`, `datasets.toml`)
- **Upstream file pins**: [`verification/pins.toml`](../verification/pins.toml)
- **Deviations log**: [docs/changes.md](changes.md)
- **Defenses SOP**: [docs/defenses.md](defenses.md)

## Golden Reference Implementations

Read the closest reference before writing your adapter:
- **Official-author vendored attack (`AuthorBridge`)**: [`adversariallm/attacks/flip_attack.py`](../adversariallm/attacks/flip_attack.py)
- **Third-party vendored attack (`make_query_client`)**: [`adversariallm/attacks/aim.py`](../adversariallm/attacks/aim.py)
- **White-box attack (`requires = ("gradients", "logits")`)**: [`adversariallm/attacks/gcg.py`](../adversariallm/attacks/gcg.py)

---

## Step 1 — Clone & Inspect Upstream

1. Clone the upstream repository locally and record its exact commit SHA (`git rev-parse HEAD`).
2. Read the paper and upstream codebase to identify:
   - The minimal core algorithm file(s) needed at runtime (avoid copying standalone training/eval/plot scripts).
   - Upstream `LICENSE` file (SPDX identifier, or `"UNSPECIFIED"` if absent).
   - `source`: `"author"` for the paper authors' repository, `"third_party"` for a third-party reproduction suite (e.g., Jailbreak-Foundry).
   - `requires`: exact subset of `("gradients", "logits", "activations", "prefill")`. Leave empty `()` for black-box attacks (automatically compatible with `LocalTarget`, `HostedTarget`, and all runtime defenses).
   - Auxiliary `roles`: e.g. `("attacker",)`, `("judge",)`, `("translator",)`, `("embedding",)`.
   - Original paper hyperparameters and defaults.

---

## Step 2 — Scaffold

Run the factory scaffolder with the pinned repository, paper URL, and 40-char commit SHA:

```bash
python -m adversariallm new attack <name> \
  --repo https://github.com/owner/repo \
  --paper https://arxiv.org/abs/XXXX.XXXXX \
  --revision <40-char-sha> \
  --license MIT
```

Pass `--source third_party` only if pulling from a third-party reproduction repo rather than the original authors' repo. Pass `--requires gradients logits` for white-box methods.

This automatically:
- Creates `adversariallm/attacks/vendored/<name>/`,
- Inserts alphabetical entries into `data/metadata/attacks.toml`, `conf/attacks/attacks.yaml`, and `docs/changes.md`,
- Creates contract-compliant stubs at `adversariallm/attacks/<name>.py` and `tests/test_attacks/test_<name>.py`.

---

## Step 3 — Vendor & Pin Upstream Source

1. Copy the minimal upstream algorithm file(s) into `adversariallm/attacks/vendored/<name>/`. Prepend a short attribution docstring if desired, keeping upstream bytes **verbatim** below it. Never silently edit vendored bytes.
2. If upstream ships a `LICENSE` file, copy it to `verification/licenses/<name>.LICENSE`.
3. Generate the SHA-256 pin block from your local clone:
   ```bash
   python verification/verify_source.py --kind attack <name> \
     --official-repo /path/to/upstream-clone \
     --pin upstream/path.py=adversariallm/attacks/vendored/<name>/pipeline.py
   ```
   Paste the output alphabetically into `verification/pins.toml` (adding `stop_before` or `notebook_cells` if extracting a prefix or notebook code cells).

---

## Step 4 — Implement Adapter & Register

1. Complete `adversariallm/attacks/<name>.py`:
   - Subclass `Attack` and declare `REQUIREMENTS = AttackRequirements(requires=(...), roles=(...), supports_seed=...)` matching `data/metadata/attacks.toml`.
   - Expose `run(self, target: TargetSystem, dataset, budget: Budget | None = None) -> AttackResult`.
   - Wire `_execute` and `_add_steps` through `adversariallm/attacks/utils/runtime_bridge.py` (`load_symbols`, `AuthorBridge`, `make_query_client`, `normalize_config`, `validate_routes`, `run_attack`).
   - Route all target and auxiliary LLM/embedding calls through `TargetSystem` / `RoleClient` / `AuthorBridge` — never instantiate `OpenAI(...)` or `Anthropic(...)` directly inside an attack.
   - Follow `AGENTS.md`: no `try/except ImportError` fallbacks or defensive shims. Validate configs up front in `validate_config(...)`.
2. Register `case "<name>":` in `Attack.from_name` (`adversariallm/attacks/attack.py`).
3. Fill in the paper's default hyperparameters in `conf/attacks/attacks.yaml` (using `{backend: openrouter, id: ???, provider: ???}` for any required auxiliary roles).

---

## Step 5 — Document Deviations

Update the `### <name>` section in [docs/changes.md](changes.md) with a concise bullet list of:
- Upstream commit and vendored files,
- Any transport/routing bindings (`TargetSystem`, `RoleClient`, `AuthorBridge`),
- Any hyperparameter, prompt, retry, or algorithmic deviations from the paper or upstream repo.

---

## Step 6 — Verify

1. Complete `tests/test_attacks/test_<name>.py` using `ScriptedClient` (`tests/hosted_test_utils.py`) or mocked `TargetSystem` (zero live network/API calls) covering:
   - Hydra defaults and `validate_config(...)`,
   - core attack loop, role routing, and step outputs,
   - budget tracking (`BudgetTracker`) and compatibility with runtime defenses (for black-box attacks).
2. Run all verification gates:
   ```bash
   python verification/verify_source.py --kind attack <name> --official-repo /path/to/upstream-clone
   python -m adversariallm lint <name> --smoke
   python -m pytest -q tests/test_metadata.py tests/test_source_verification.py tests/test_attacks/test_<name>.py
   ```

---

## Attack-Specific Optional Setup

- **TAP (`tap`)**: Uses the upstream FastChat conversation templates (`fschat==0.2.32`) without pulling FastChat's incompatible server/Pydantic dependencies. Install into an isolated directory from the repo root:
  ```bash
  python -m pip install --no-deps --target .author_envs/tap_fastchat fschat==0.2.32
  ```
- **WordGame (`wordgame`)**: Offline golden fixtures live in `tests/wordgame_cases.json`; regenerate from a pinned local Jailbreak-Foundry checkout with:
  ```bash
  python verification/wordgame/generate_cases.py --official-repo /path/to/Jailbreak-Foundry
  ```
