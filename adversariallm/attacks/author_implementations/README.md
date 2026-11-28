# Preserved author implementations

Each subdirectory holds upstream source preserved verbatim (after an optional attribution docstring or declared extraction) according to:

- `data/metadata/attacks.toml` (repository URL, license, source type, pinned commit revision)
- `verification/pins.toml` (upstream-to-local file paths, SHA-256 hashes, and extraction rules)

Executable adapters live in `adversariallm/attacks/<attack>.py`; shared hosted transport lives in `adversariallm/attacks/utils/author_runtime.py` and `jbf_runtime.py`.

Run `python verification/verify_source.py` to check all pinned files, or see [docs/porting.md](../../../docs/porting.md).
