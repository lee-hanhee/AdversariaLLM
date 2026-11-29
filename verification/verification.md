# Verifying vendored implementations

Source verification checks that every vendored file in `adversariallm/attacks/vendored/` and `adversariallm/defenses/vendored/` matches its pinned upstream commit (modulo an optional attribution docstring, `stop_before` prefix, or `notebook_cells` extraction).

- **Repo URL, license, and pinned revision**: `data/metadata/attacks.toml`, `data/metadata/defenses.toml`
- **Upstream-to-local file hashes & extraction rules**: `verification/pins.toml`, `verification/defense_pins.toml`
- **Upstream license texts**: `verification/licenses/`

## Commands

```bash
# Check one attack against GitHub (downloads temporarily and cleans up)
python verification/verify_source.py flip_attack

# Check one defense against GitHub
python verification/verify_source.py --kind defense smooth_llm

# Check every pinned attack and defense
python verification/verify_source.py

# Offline check against an existing local clone
python verification/verify_source.py abj --official-repo /path/to/Jailbreak-Foundry

# Inspect the unified diff on demand (no committed .diff files needed)
python verification/verify_source.py flip_attack --show-diff

# Generate a pins stanza when integrating a new attack or defense
python verification/verify_source.py --kind attack my_attack \
  --official-repo /path/to/upstream-clone \
  --pin src/file.py=adversariallm/attacks/vendored/my_attack/file.py

python verification/verify_source.py --kind defense my_defense \
  --official-repo /path/to/upstream-clone \
  --pin src/defense.py=adversariallm/defenses/vendored/my_defense/defense.py
```

See [docs/attacks.md](../docs/attacks.md) and [docs/defenses.md](../docs/defenses.md) for the full 6-step factory checklists.
