# Adding & Porting Attacks

Every attack—whether **native** or **vendored** from upstream code—follows one concrete 4-gate checklist. Keep vendored upstream bytes intact, keep metadata minimal, declare exact model capabilities, and verify behavior with offline mocked tests.

---

## Gate 1 — Metadata (`data/metadata/attacks.toml`)

Add an entry in alphabetical order:

```toml
[my_attack]
name = "MyAttack"
repo = "https://github.com/owner/repo"
paper = "https://arxiv.org/abs/XXXX.XXXXX"   # omit if no paper URL
license = "MIT"                              # SPDX ID or "UNSPECIFIED"
source = "author"                            # "native" | "author" | "third_party"
revision = "<40-char-commit-sha>"            # required for author / third_party
requires = []                                # subset of ["gradients", "logits", "activations", "prefill"]
reproduction_status = "smoke_tested"         # "reproduced" | "smoke_tested" | "ported_unverified" | "native_baseline"
# reproduction_notes = "..."                 # optional: document any intentional deviations
```

- `requires = []` marks a pure black-box attack (automatically compatible with local models, hosted APIs, and all runtime defenses).
- If upstream ships a `LICENSE` file, copy it to `verification/licenses/<attack>.LICENSE`.

---

## Gate 2 — Vendored Source Pin (`verification/pins.toml`, ported attacks only)

Skip this gate for `source = "native"`.

1. Copy the required upstream file(s) into `adversariallm/attacks/vendored/<attack>/`, prepending a short attribution docstring if needed. Keep upstream bytes verbatim below the docstring.
2. Generate the pin block from a local clone of the upstream repo:
   ```bash
   python verification/verify_source.py my_attack \
     --official-repo /path/to/upstream-clone \
     --pin upstream/path.py=adversariallm/attacks/vendored/my_attack/pipeline.py
   ```
   Paste the output into `verification/pins.toml` (adding `stop_before` or `notebook_cells` if extracting a prefix or notebook code cells).
3. Verify source identity and inspect diffs on demand:
   ```bash
   python verification/verify_source.py my_attack --official-repo /path/to/upstream-clone
   python verification/verify_source.py my_attack --show-diff --official-repo /path/to/upstream-clone
   ```

---

## Gate 3 — Unified Adapter & Hydra Config

1. Implement `adversariallm/attacks/<attack>.py` subclassing `Attack`:
   - Declare `REQUIREMENTS = AttackRequirements(requires=(...), roles=(...), supports_seed=...)` matching `data/metadata/attacks.toml` (`tests/test_metadata.py` enforces exact 1:1 parity).
   - Expose `run(self, target: TargetSystem, dataset, budget: Budget | None = None) -> AttackResult`.
   - For vendored attacks, wire `_execute` and `_add_steps` through `adversariallm/attacks/utils/runtime_bridge.py` (`AuthorBridge`, `make_query_client`, `run_attack`).
   - For native attacks, route target calls through `target.generate(...)` (and `target.loss(...)` only when `target.access == "white_box"`), route auxiliary roles through `RoleClient`, and catch `BudgetExhausted` cleanly to save partial steps.
2. Register the attack in `Attack.from_name` (`adversariallm/attacks/attack.py`).
3. Add default Hydra parameters to `conf/attacks/attacks.yaml` (using `{backend: openrouter|litellm|local, id: ..., provider: ...}` for any auxiliary roles).

---

## Gate 4 — Offline Behavioral Verification

1. Add `tests/test_attacks/test_<attack>.py` using `ScriptedClient` (`tests/hosted_test_utils.py`) or mocked `TargetSystem` (no live API calls) verifying:
   - config validation and Hydra defaults,
   - role routing and core attack loop behavior,
   - budget tracking / serialization into the experiment format.
2. Run all verification gates:
   ```bash
   python -m pytest -q tests/test_metadata.py tests/test_source_verification.py tests/test_attacks/test_<attack>.py
   python verification/verify_source.py my_attack   # for vendored attacks
   ```

> See [docs/adding_defenses.md](adding_defenses.md) for adding runtime defenses.
