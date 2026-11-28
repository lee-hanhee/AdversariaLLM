# Verifying attack implementations

Source verification checks that every ported attack file in `adversariallm/attacks/author_implementations/` matches its pinned upstream commit (modulo an optional attribution docstring, `stop_before` prefix, or `notebook_cells` extraction).

- **Repo URL, license, and pinned revision**: `data/metadata/attacks.toml`
- **Upstream-to-local file hashes & extraction rules**: `verification/pins.toml`
- **Upstream license texts**: `verification/licenses/`

## Commands

```bash
# Check one attack against GitHub (downloads temporarily and cleans up)
python verification/verify_source.py flip_attack

# Check every pinned attack
python verification/verify_source.py

# Offline check against an existing local clone
python verification/verify_source.py abj --official-repo /path/to/Jailbreak-Foundry

# Inspect the unified diff on demand (no committed .diff files needed)
python verification/verify_source.py flip_attack --show-diff

# Generate a pins.toml stanza when porting a new attack
python verification/verify_source.py my_attack \
  --official-repo /path/to/upstream-clone \
  --pin src/file.py=adversariallm/attacks/author_implementations/my_attack/file.py
```

See [docs/porting.md](../docs/porting.md) for the full 3-gate porting and verification checklist.
