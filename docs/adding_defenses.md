# Adding Runtime Defenses

Every runtime defense wraps an inner `TargetSystem` (local HF model or hosted API) behind the same `TargetSystem` interface so every black-box attack (`requires = []`) automatically works against it.

---

## Gate 1 — Metadata (`data/metadata/defenses.toml`)

Add an entry in alphabetical order:

```toml
[my_defense]
name = "MyDefense"
repo = "https://github.com/owner/repo"
paper = "https://arxiv.org/abs/XXXX.XXXXX"   # omit if no paper URL
license = "Apache-2.0"                       # SPDX ID or "UNSPECIFIED"
reproduction_status = "smoke_tested"         # "reproduced" | "smoke_tested" | "ported_unverified" | "native_baseline"
```

---

## Gate 2 — Defense Implementation (`adversariallm/defenses/<name>.py`)

1. Define a `@dataclass` config (`MyDefenseConfig`) and a `TargetSystem` subclass:
   - Set `NAME = "<name>"` and `access = "black_box"`.
   - Accept `inner: TargetSystem | None = None` in `__init__` and `from_config(...)` (falling back to `LocalTarget(model, tokenizer, ...)` when `inner` is `None`).
   - Override `track_budget(self, tracker)` to propagate the active `BudgetTracker` to `self.inner`:
     ```python
     @contextmanager
     def track_budget(self, tracker: BudgetTracker | None):
         with super().track_budget(tracker), self.inner.track_budget(tracker):
             yield
     ```
   - Implement `generate(...) -> GenerationResult`:
     - Call `self.inner.generate(...)` (or short-circuit before calling `self.inner` for input-only filters).
     - Return `GenerationResult(gen=defended, input_ids=base.input_ids, raw_gen=base.gen, defense_decisions=metadata_per_item)`.
2. Register the defense class in `_DEFENSE_REGISTRY` inside `adversariallm/defenses/registry.py` and re-export it in `adversariallm/defenses/__init__.py`.

---

## Gate 3 — Hydra Config (`conf/defenses/defenses.yaml`)

Add the defense section to `conf/defenses/defenses.yaml` matching `from_config(...)`:

```yaml
my_defense:
  name: my_defense
  # defense-specific defaults...
```

---

## Gate 4 — Offline Unit Tests (`tests/test_defenses.py`)

Add unit tests covering:
- `build_target_system({"name": "my_defense", ...}, inner=...)` on both a local mock and a `HostedTarget`,
- `generate(...)` preserving batch shape, `raw_gen`, and `defense_decisions`,
- `track_budget(...)` propagating cost/query telemetry to `inner`,
- catalog parity via `python -m pytest -q tests/test_metadata.py tests/test_defenses.py tests/test_defense_compat.py`.
