# AGENTS.md

Engineering rules and architecture contracts for working in `AdversariaLLM`.

## 1. Python & Environment

- Target **Python >= 3.11** (declared in `pyproject.toml`). Use stdlib `tomllib`, PEP 604 unions (`X | Y`), and `match/case` directly.
- Never add version-compatibility shims (`try: import tomllib except ImportError: ...`, `hasattr(torch._dynamo.config, ...)`). Users conform to the declared environment.

## 2. Code Style: Non-Defensive, Core Business Logic Only

- **No defensive fallbacks**: Do not add `try/except ImportError` fallbacks, silent fallback routes, dual-schema legacy readers, or `hasattr` guards for attributes guaranteed by our own interfaces.
- **Validate once at boundaries, fail fast**: Check configs and endpoints up front (`Attack.validate_config`, `validate_endpoint`) with clear `ValueError` messages; do not repeat checks deep inside inner loops.
- **No unnecessary bloat**: Keep modules flat, short, and focused on core business logic. Prefer plain dataclasses and functions over deep class hierarchies or thin pass-through wrappers.
- **Keep upstream vendored code intact**: Do not silently edit vendored algorithm files. If an upstream algorithm cannot be bridged verbatim, write a clean native port and document every deviation explicitly in `data/metadata/attacks.toml` (`reproduction_notes`).

## 3. Unified Architecture Contracts

1. **Attacks (`adversariallm/attacks/`)**:
   - Every attack subclasses `Attack`, registers in `Attack.from_name`, and declares:
     ```python
     REQUIREMENTS = AttackRequirements(
         requires=(),          # subset of ("gradients", "logits", "activations", "prefill")
         roles=(),             # e.g. ("attacker", "judge", "translator", "embedding")
         supports_seed=True,
     )
     ```
   - `REQUIREMENTS.access` is derived (`"white_box"` iff `requires` is non-empty, else `"black_box"`).
   - Every attack exposes `run(self, target: TargetSystem, dataset, budget: Budget | None = None) -> AttackResult`.
   - Every black-box attack (`requires=()`) MUST run against `LocalTarget`, `HostedTarget`, and runtime defenses (`PolyGuardDefense`).

2. **Targets & Defenses (`adversariallm/defenses/`)**:
   - All targets implement `TargetSystem` (`LocalTarget`, `HostedTarget`, or a defense wrapper taking `inner: TargetSystem`).
   - Defenses wrap `inner: TargetSystem`, declare `access = "black_box"`, propagate `track_budget(tracker)` to `self.inner`, and return `GenerationResult` with `raw_gen` and `defense_decisions`.

3. **Auxiliary Roles (`adversariallm/lm_utils/role_client.py`)**:
   - Every target and auxiliary role uses `{backend: "local" | "openrouter" | "litellm", id: str, provider?: str}`.
   - Route auxiliary LLM/embedding calls through `RoleClient` (or `AuthorBridge` for vendored attacks). Do not instantiate ad-hoc OpenAI/LiteLLM/Anthropic clients inside individual attacks.

4. **Budgets & Telemetry (`adversariallm/budget.py`)**:
   - Track **queries**, **tokens** (prompt + completion), **GPU time** (`gpu_seconds`), and **API cost** (`api_cost_usd`) separately per prompt and per role.
   - Any configured cap (`max_cost_usd`, `max_queries`, `max_tokens`, `max_gpu_seconds`) raises `BudgetExhausted` before the next call; attacks stop cleanly and save all completed partial steps.

5. **Experiments & Reproducibility (`adversariallm/io_utils/experiment.py`)**:
   - Self-contained directory per run: `run.json` (config, provenance snapshot, `dataset_fingerprint`, aggregate summary), `outputs/prompt_NNNN.json`, sidecar `judges/<classifier>/prompt_NNNN.json`, optional `traces/prompt_NNNN.json`, optional `embeddings/`, and `history/` for non-destructive archival on retry/overwrite.
   - Always write JSON atomically (`atomic_write_json` via temp file + `os.replace`). Never overwrite or delete original outputs without archiving to `history/` first.
   - Keep `slurm_status.py` log phrases intact (`"Attack logged to ..."`, `"Skipping ... because it already exists"`).

## 4. Adding Methods (Test-Enforced Gates)

- **Adding an attack** (native or vendored): follow [docs/porting.md](docs/porting.md). Vendored upstream files live under `adversariallm/attacks/vendored/<attack>/` and are pinned in `verification/pins.toml`.
- **Adding a defense**: follow [docs/adding_defenses.md](docs/adding_defenses.md).
- Every method MUST have an entry in `data/metadata/{attacks,defenses,judges,datasets}.toml` with `name`, `repo`, `license`, `reproduction_status`, and (for attacks) `requires` matching `AttackRequirements.requires`.

## 5. Testing Discipline

- Unit tests MUST NOT make live network/API calls; use `ScriptedClient` (`tests/hosted_test_utils.py`) or `httpx.MockTransport`.
- Always run `tests/test_metadata.py`, `tests/test_source_verification.py`, `tests/test_experiment_format.py`, and `tests/test_budget_and_interface.py` after framework or catalog edits.
- Prune stale or dead test harnesses immediately rather than leaving skipped/broken tests behind.
