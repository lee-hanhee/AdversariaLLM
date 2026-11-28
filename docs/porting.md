# Porting & Verifying Attacks

Every ported attack follows one concrete, 3-gate checklist. Keep upstream code intact, keep metadata minimal, and verify behavior with executable tests.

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
target_mode = "hosted"                       # "local" | "hosted"
defenses_supported = false
```

If upstream ships a `LICENSE` file (MIT / Apache-2.0, etc.), copy it to `verification/licenses/<attack>.LICENSE`.

## Gate 2 — Source Pin (`verification/pins.toml`)

1. Copy the required upstream file(s) into `adversariallm/attacks/author_implementations/<attack>/`, prepending a short attribution docstring if needed. Preserve original source bytes below the docstring.
2. Generate the pin block from a local clone of the upstream repo:
   ```bash
   python verification/verify_source.py my_attack \
     --official-repo /path/to/upstream-clone \
     --pin upstream/path.py=adversariallm/attacks/author_implementations/my_attack/pipeline.py
   ```
   Paste the output into `verification/pins.toml` (adding `stop_before` or `notebook_cells` if extracting a prefix or notebook code cells).
3. Verify source identity and inspect diffs on demand:
   ```bash
   python verification/verify_source.py my_attack --official-repo /path/to/upstream-clone
   python verification/verify_source.py my_attack --show-diff --official-repo /path/to/upstream-clone
   ```

## Gate 3 — Adapter, Config & Behavioral Contract

1. Implement `adversariallm/attacks/<attack>.py` and register it in `adversariallm/attacks/attack.py`.
2. Add default Hydra parameters to `conf/attacks/attacks.yaml`.
3. Add `tests/test_attacks/test_<attack>.py` using `ScriptedClient` from `tests/hosted_test_utils.py` to test:
   - config validation and Hydra defaults,
   - role routing (`target` / `attacker` / `judge` / `embedding`) and core loop behavior,
   - serialization into the experiment format and judgeability without live API calls.
4. Run the verification checks:
   ```bash
   python -m pytest -q tests/test_metadata.py tests/test_source_verification.py tests/test_attacks/test_<attack>.py
   python verification/verify_source.py my_attack
   ```

> Metadata catalogs for defenses, judges, and datasets follow the same pattern in `data/metadata/defenses.toml`, `data/metadata/judges.toml`, and `data/metadata/datasets.toml`.
