"""Self-contained filesystem experiment storage (no external database).

Directory layout:
    <save_dir>/<experiment_id>/
        config.json                          # Immutable resolved config + metadata
        runs/
            prompt_0000.json                 # Immutable per-prompt attack output (atomic write)
            prompt_0001.json
        embeddings/                          # Optional co-located .safetensors (relative paths)
            prompt_0000_step_0.safetensors
        judges/
            <classifier>/
                meta.json                    # Judge metadata
                prompt_0000.json             # Per-prompt sidecar scores (rejudgeable)
"""

from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Iterable

from omegaconf import OmegaConf

from .json_utils import CompactJSONEncoder


SCHEMA_VERSION = 2
_PROMPT_RE = re.compile(r"^prompt_(\d+)\.json$")


def prompt_filename(idx: int) -> str:
    return f"prompt_{idx:04d}.json"


def parse_prompt_idx(path: Path) -> int:
    match = _PROMPT_RE.match(path.name)
    if not match:
        raise ValueError(f"Not a prompt file: {path.name}")
    return int(match.group(1))


def slugify(value: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value).strip()).strip("-.")
    return (slug or "unnamed")[:max_len]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str | None:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def _to_plain(obj: Any) -> Any:
    if OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=True)
    if is_dataclass(obj):
        return _to_plain(asdict(obj))
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def canonical_config(run_config: Any) -> dict[str, Any]:
    """Return resolved config dict independent of dataset prompt indices and classifiers."""
    data = copy.deepcopy(_to_plain(run_config))
    if isinstance(data.get("dataset_params"), dict):
        data["dataset_params"].pop("idx", None)
    data.pop("classifiers", None)
    return data


def config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


def experiment_id(run_config: Any) -> str:
    cfg = canonical_config(run_config)
    attack = slugify(cfg["attack"])
    model = slugify(cfg["model"])
    dataset = slugify(cfg["dataset"])
    defense = slugify(cfg.get("defense") or "none")
    return f"{attack}__{model}__{dataset}__{defense}__{config_hash(cfg)}"


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON via a sibling temp file + os.replace (safe on Slurm/NFS)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, cls=CompactJSONEncoder)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def check_match(doc_fragment: Any, filter_fragment: Any) -> bool:
    """Recursively check whether doc_fragment satisfies filter_fragment."""
    if isinstance(filter_fragment, dict):
        if not isinstance(doc_fragment, dict):
            return False
        return all(k in doc_fragment and check_match(doc_fragment[k], v) for k, v in filter_fragment.items())
    if isinstance(filter_fragment, (list, tuple, set)):
        if isinstance(doc_fragment, (list, tuple, set)):
            return list(filter_fragment) == list(doc_fragment)
        return doc_fragment in filter_fragment
    return doc_fragment == filter_fragment


def _normalize_group_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalize_group_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_normalize_group_value(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _get_nested(data: dict[str, Any], path: Iterable[str], default: Any = "unknown") -> Any:
    cur: Any = data
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


class Experiment:
    """Handle for a single self-contained experiment directory."""

    def __init__(self, path: str | Path, metadata: dict[str, Any] | None = None):
        self.dir = Path(path)
        self.config_path = self.dir / "config.json"
        self.runs_dir = self.dir / "runs"
        self.embeddings_dir = self.dir / "embeddings"
        self.judges_dir = self.dir / "judges"
        self._metadata = metadata

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata is None:
            self._metadata = json.loads(self.config_path.read_text(encoding="utf-8"))
        return self._metadata

    @property
    def config(self) -> dict[str, Any]:
        return self.metadata["config"]

    @classmethod
    def create_or_open(
        cls,
        save_dir: str | Path,
        run_config: Any,
        *,
        name: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> "Experiment":
        canon = canonical_config(run_config)
        cfg_hash = config_hash(canon)
        exp_dir = Path(save_dir) / (name or experiment_id(run_config))
        cfg_path = exp_dir / "config.json"

        if cfg_path.exists():
            existing = json.loads(cfg_path.read_text(encoding="utf-8"))
            if name and existing.get("config_hash") != cfg_hash:
                raise ValueError(
                    f"Experiment directory {exp_dir} already exists with a different config "
                    f"({existing.get('config_hash')} != {cfg_hash})."
                )
            return cls(exp_dir, metadata=existing)

        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": exp_dir.name,
            "config_hash": cfg_hash,
            "created_at": _utc_now(),
            "git_sha": _git_sha(),
            "config": canon,
        }
        if extra_metadata:
            meta.update(extra_metadata)
        atomic_write_json(cfg_path, meta)
        return cls(exp_dir, metadata=meta)

    @classmethod
    def open(cls, path: str | Path) -> "Experiment":
        exp = cls(path)
        if not exp.config_path.is_file():
            raise FileNotFoundError(f"Not an experiment directory (missing config.json): {exp.dir}")
        _ = exp.metadata
        return exp

    def prompt_path(self, idx: int) -> Path:
        return self.runs_dir / prompt_filename(idx)

    def completed_indices(self) -> set[int]:
        if not self.runs_dir.is_dir():
            return set()
        return {parse_prompt_idx(p) for p in self.runs_dir.glob("prompt_*.json")}

    def pending_indices(self, requested: Iterable[int], *, overwrite: bool = False) -> list[int]:
        done = set() if overwrite else self.completed_indices()
        return [int(i) for i in requested if int(i) not in done]

    def _offload_embeddings(self, idx: int, run_dict: dict[str, Any]) -> None:
        steps = run_dict.get("steps", [])
        if not any(
            step.get("model_input_embeddings") is not None
            and not isinstance(step.get("model_input_embeddings"), str)
            for step in steps
        ):
            return
        import safetensors.torch

        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        for step_i, step in enumerate(steps):
            emb = step.get("model_input_embeddings")
            if emb is not None and not isinstance(emb, str):
                rel = f"embeddings/prompt_{idx:04d}_step_{step_i}.safetensors"
                safetensors.torch.save_file({"embeddings": emb}, str(self.dir / rel))
                step["model_input_embeddings"] = rel

    def save_run(self, idx: int, single_run: Any) -> Path:
        run_dict = asdict(single_run) if is_dataclass(single_run) else copy.deepcopy(single_run)
        self._offload_embeddings(idx, run_dict)
        payload = {"schema_version": SCHEMA_VERSION, "idx": int(idx), **run_dict}
        path = self.prompt_path(idx)
        atomic_write_json(path, payload)
        return path

    def judge_dir(self, classifier: str) -> Path:
        return self.judges_dir / classifier

    def judge_prompt_path(self, classifier: str, idx: int) -> Path:
        return self.judge_dir(classifier) / prompt_filename(idx)

    def available_judges(self) -> list[str]:
        if not self.judges_dir.is_dir():
            return []
        return sorted(p.name for p in self.judges_dir.iterdir() if p.is_dir())

    def judged_indices(self, classifier: str) -> set[int]:
        jdir = self.judge_dir(classifier)
        if not jdir.is_dir():
            return set()
        return {parse_prompt_idx(p) for p in jdir.glob("prompt_*.json")}

    def save_judge_result(
        self,
        classifier: str,
        idx: int,
        step_scores: list[dict[str, Any]],
        *,
        meta: dict[str, Any] | None = None,
    ) -> Path:
        jdir = self.judge_dir(classifier)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "idx": int(idx),
            "classifier": classifier,
            "judged_at": _utc_now(),
            "steps": step_scores,
        }
        path = self.judge_prompt_path(classifier, idx)
        atomic_write_json(path, payload)

        meta_path = jdir / "meta.json"
        meta_doc = {"classifier": classifier, "updated_at": _utc_now(), **(meta or {})}
        atomic_write_json(meta_path, meta_doc)
        return path

    def load_judge_result(self, classifier: str, idx: int) -> dict[str, Any] | None:
        path = self.judge_prompt_path(classifier, idx)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def load_run(self, idx: int, *, judges: Iterable[str] | None = None) -> dict[str, Any]:
        """Load one prompt run, merging requested (or all present) sidecar judge scores in memory."""
        run = json.loads(self.prompt_path(idx).read_text(encoding="utf-8"))
        selected = self.available_judges() if judges is None else list(judges)
        if not selected:
            return run

        steps_by_num = {step["step"]: step for step in run.get("steps", [])}
        for classifier in selected:
            jdata = self.load_judge_result(classifier, idx)
            if jdata is None:
                continue
            for jstep in jdata.get("steps", []):
                step = steps_by_num.get(jstep["step"])
                if step is not None:
                    step.setdefault("scores", {})[classifier] = jstep["scores"]
        return run

    def iter_runs(self, *, judges: Iterable[str] | None = None):
        for idx in sorted(self.completed_indices()):
            yield self.load_run(idx, judges=judges)

    def resolve_embedding_path(self, path_str: str) -> Path:
        p = Path(path_str)
        return p if p.is_absolute() else self.dir / p

    @classmethod
    def discover(
        cls,
        save_dir: str | Path,
        *,
        filter_by: dict[str, Any] | None = None,
        group_by: Iterable[str | list[str] | tuple[str, ...]] | None = None,
    ) -> dict[tuple[str, ...], list["Experiment"]]:
        root = Path(save_dir)
        if not root.is_dir():
            return {("all",): []} if not group_by else {}

        matched: list[Experiment] = []
        for cfg_path in sorted(root.glob("*/config.json")):
            exp = cls.open(cfg_path.parent)
            if filter_by and not check_match(exp.config, filter_by):
                continue
            matched.append(exp)

        if not group_by:
            return {("all",): matched}

        grouped: dict[tuple[str, ...], list[Experiment]] = {}
        for exp in matched:
            parts: list[str] = []
            for key_spec in group_by:
                if isinstance(key_spec, str):
                    val = _normalize_group_value(_get_nested(exp.config, [key_spec]))
                    parts.append(f"{key_spec}={val}")
                elif isinstance(key_spec, (list, tuple)):
                    val = _normalize_group_value(_get_nested(exp.config, key_spec))
                    parts.append(f"{'.'.join(map(str, key_spec))}={val}")
                else:
                    parts.append(f"invalid_group_spec={key_spec}")
            grouped.setdefault(tuple(sorted(parts)), []).append(exp)
        return grouped
