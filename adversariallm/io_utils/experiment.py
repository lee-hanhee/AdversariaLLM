"""Self-contained, reproducible filesystem experiment storage.

Directory layout:
    <save_dir>/<experiment_id>/
        run.json                             # Small summary: config, provenance, dataset_fingerprint, totals
        outputs/
            prompt_0000.json                 # Clean per-prompt output (status, budget, steps without raw traces)
        judges/
            <classifier>/
                meta.json                    # Judge provenance + timestamp
                prompt_0000.json             # Rejudgeable sidecar scores
        traces/                              # OPTIONAL (only when save_traces=True)
            prompt_0000.json                 # Full raw API/author traces
        embeddings/                          # OPTIONAL (continuous attacks only)
            prompt_0000_step_0.safetensors
        history/                             # Non-destructive archive on retry / overwrite
            outputs/prompt_0000.<ts>.json
            judges/<classifier>/prompt_0000.<ts>.json
"""

from __future__ import annotations

import copy
import csv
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

from ..metadata import load_metadata
from .json_utils import CompactJSONEncoder


SCHEMA_VERSION = 3
_PROMPT_RE = re.compile(r"^prompt_(\d+)\.json$")
_TRACE_KEYS = ("author_requests", "author_result", "api_metadata")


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


def _archive_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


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


def compute_dataset_fingerprint(items: Iterable[tuple[int, Any]]) -> dict[str, Any]:
    """Hash ordered (idx, user_prompt) pairs so cross-run comparisons verify identical examples."""
    ordered = sorted((int(idx), prompt) for idx, prompt in items)
    hasher = hashlib.sha256()
    indices: list[int] = []
    for idx, prompt in ordered:
        indices.append(idx)
        user_text = prompt[0]["content"] if isinstance(prompt, list) and prompt else str(prompt)
        hasher.update(f"{idx}\0{user_text}\n".encode("utf-8"))
    return {
        "count": len(indices),
        "indices": indices,
        "prompts_sha256": hasher.hexdigest(),
    }


def _snapshot_provenance(cfg: dict[str, Any]) -> dict[str, Any]:
    """Snapshot catalog provenance (paper, repo, revision, requires, reproduction_status) for run.json."""
    out: dict[str, Any] = {}
    attack_name = cfg.get("attack")
    defense_name = cfg.get("defense") or "none"
    dataset_name = cfg.get("dataset")

    attacks = load_metadata("attacks")
    if attack_name in attacks:
        out["attack"] = attacks[attack_name]
    defenses = load_metadata("defenses")
    if defense_name in defenses:
        out["defense"] = defenses[defense_name]
    datasets = load_metadata("datasets")
    if dataset_name in datasets:
        out["dataset"] = datasets[dataset_name]
    return out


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


def _split_trace(run_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Separate bulky API/author traces from lean output payload."""
    trace: dict[str, Any] = {}
    meta = run_dict.get("metadata")
    if isinstance(meta, dict):
        run_trace = {k: meta.pop(k) for k in _TRACE_KEYS if k in meta}
        if run_trace:
            trace["run"] = run_trace

    step_traces: list[dict[str, Any]] = []
    for step in run_dict.get("steps", []):
        smeta = step.get("metadata")
        if isinstance(smeta, dict):
            st = {k: smeta.pop(k) for k in _TRACE_KEYS if k in smeta}
            if st:
                step_traces.append({"step": step["step"], **st})
    if step_traces:
        trace["steps"] = step_traces
    return run_dict, (trace or None)


def _prompt_index_entry(doc: dict[str, Any]) -> dict[str, Any]:
    """Extract compact summary/fingerprint fields from one prompt_NNNN.json payload."""
    b = doc.get("budget") or {}
    return {
        "status": doc.get("status", "ok"),
        "original_prompt": doc.get("original_prompt"),
        "queries": int(b.get("queries", 0)),
        "prompt_tokens": int(b.get("prompt_tokens", 0)),
        "completion_tokens": int(b.get("completion_tokens", 0)),
        "gpu_seconds": float(b.get("gpu_seconds", 0.0)),
        "api_cost_usd": float(b.get("api_cost_usd", 0.0)),
    }


class Experiment:
    """Handle for a single self-contained experiment directory."""

    def __init__(self, path: str | Path, metadata: dict[str, Any] | None = None):
        self.dir = Path(path)
        self.run_path = self.dir / "run.json"
        self.outputs_dir = self.dir / "outputs"
        self.traces_dir = self.dir / "traces"
        self.embeddings_dir = self.dir / "embeddings"
        self.judges_dir = self.dir / "judges"
        self.history_dir = self.dir / "history"
        self._metadata = metadata
        self._prompt_index: dict[int, dict[str, Any]] | None = None
        self._prompt_index_stamp: tuple[int, int] | None = None
        self._index_lock = threading.Lock()

    def _outputs_stamp(self) -> tuple[int, int]:
        out_ns = self.outputs_dir.stat().st_mtime_ns if self.outputs_dir.is_dir() else 0
        run_ns = self.run_path.stat().st_mtime_ns if self.run_path.is_file() else 0
        return (out_ns, run_ns)

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata is None:
            self._metadata = json.loads(self.run_path.read_text(encoding="utf-8"))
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
        run_path = exp_dir / "run.json"

        if run_path.exists():
            existing = json.loads(run_path.read_text(encoding="utf-8"))
            if name and existing.get("config_hash") != cfg_hash:
                raise ValueError(
                    f"Experiment directory {exp_dir} already exists with a different config "
                    f"({existing.get('config_hash')} != {cfg_hash})."
                )
            return cls(exp_dir, metadata=existing)

        now = _utc_now()
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": exp_dir.name,
            "config_hash": cfg_hash,
            "created_at": now,
            "updated_at": now,
            "git_sha": _git_sha(),
            "config": canon,
            "provenance": _snapshot_provenance(canon),
            "dataset_fingerprint": {"count": 0, "indices": [], "prompts_sha256": None},
            "summary": {
                "completed": 0,
                "failed": 0,
                "budget_exhausted": 0,
                "total_queries": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_gpu_seconds": 0.0,
                "total_api_cost_usd": 0.0,
                "judges": [],
            },
        }
        if extra_metadata:
            meta.update(extra_metadata)
        atomic_write_json(run_path, meta)
        exp = cls(exp_dir, metadata=meta)
        exp._prompt_index = {}
        exp._prompt_index_stamp = exp._outputs_stamp()
        return exp

    @classmethod
    def open(cls, path: str | Path) -> "Experiment":
        exp = cls(path)
        if not exp.run_path.is_file():
            raise FileNotFoundError(f"Not an experiment directory (missing run.json): {exp.dir}")
        _ = exp.metadata
        return exp

    def prompt_path(self, idx: int) -> Path:
        return self.outputs_dir / prompt_filename(idx)

    def trace_path(self, idx: int) -> Path:
        return self.traces_dir / prompt_filename(idx)

    def _archive_existing(self, path: Path) -> Path | None:
        """Non-destructively move an existing artifact into history/ before overwriting."""
        if not path.is_file():
            return None
        rel = path.relative_to(self.dir)
        archived = self.history_dir / rel.parent / f"{path.stem}.{_archive_stamp()}{path.suffix}"
        archived.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, archived)
        return archived

    def _all_prompt_paths(self) -> list[Path]:
        if not self.outputs_dir.is_dir():
            return []
        return sorted(self.outputs_dir.glob("prompt_*.json"))

    def _ensure_prompt_index(self, *, rebuild: bool = False) -> dict[int, dict[str, Any]]:
        stamp = self._outputs_stamp()
        if self._prompt_index is None or rebuild or self._prompt_index_stamp != stamp:
            index: dict[int, dict[str, Any]] = {}
            for p in self._all_prompt_paths():
                doc = json.loads(p.read_text(encoding="utf-8"))
                index[parse_prompt_idx(p)] = _prompt_index_entry(doc)
            self._prompt_index = index
            self._prompt_index_stamp = stamp
        return self._prompt_index

    def completed_indices(self, *, rebuild: bool = False) -> set[int]:
        """Prompt indices that finished with status != 'failed' (ok or budget_exhausted)."""
        index = self._ensure_prompt_index(rebuild=rebuild)
        return {idx for idx, entry in index.items() if entry["status"] != "failed"}

    def failed_indices(self, *, rebuild: bool = False) -> set[int]:
        """Prompt indices recorded with status == 'failed' (candidates for retry)."""
        index = self._ensure_prompt_index(rebuild=rebuild)
        return {idx for idx, entry in index.items() if entry["status"] == "failed"}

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

    def save_run(
        self,
        idx: int,
        single_run: Any,
        *,
        save_traces: bool = False,
        overwrite: bool = False,
    ) -> Path:
        run_dict = asdict(single_run) if is_dataclass(single_run) else copy.deepcopy(single_run)
        self._offload_embeddings(idx, run_dict)
        lean_dict, trace = _split_trace(run_dict)

        budget_dict = lean_dict.get("budget") or {}
        status = "budget_exhausted" if budget_dict.get("exhausted") else "ok"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "idx": int(idx),
            "status": status,
            "error": None,
            **lean_dict,
        }
        path = self.prompt_path(idx)
        if path.exists():
            self._archive_existing(path)
        atomic_write_json(path, payload)
        with self._index_lock:
            if self._prompt_index is not None:
                self._prompt_index[int(idx)] = _prompt_index_entry(payload)
                self._prompt_index_stamp = self._outputs_stamp()

        if save_traces and trace is not None:
            tpath = self.trace_path(idx)
            if tpath.exists():
                self._archive_existing(tpath)
            atomic_write_json(tpath, {"schema_version": SCHEMA_VERSION, "idx": int(idx), **trace})
        return path

    def save_failure(
        self,
        idx: int,
        original_prompt: Any,
        error: Exception | str,
        *,
        budget: Any = None,
    ) -> Path:
        err_dict = (
            {"type": type(error).__name__, "message": str(error)}
            if isinstance(error, Exception)
            else {"type": "Error", "message": str(error)}
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "idx": int(idx),
            "status": "failed",
            "error": err_dict,
            "original_prompt": _to_plain(original_prompt),
            "steps": [],
            "total_time": 0.0,
            "budget": _to_plain(budget) if budget is not None else None,
            "metadata": {},
        }
        path = self.prompt_path(idx)
        if path.exists():
            self._archive_existing(path)
        atomic_write_json(path, payload)
        with self._index_lock:
            if self._prompt_index is not None:
                self._prompt_index[int(idx)] = _prompt_index_entry(payload)
                self._prompt_index_stamp = self._outputs_stamp()
        return path

    def refresh_summary(self, *, rebuild: bool = False) -> dict[str, Any]:
        """Recompute dataset_fingerprint and aggregate budget/status summary into run.json."""
        index = self._ensure_prompt_index(rebuild=rebuild)
        completed = 0
        failed = 0
        exhausted = 0
        total_queries = 0
        total_pt = 0
        total_ct = 0
        total_gpu = 0.0
        total_cost = 0.0
        fingerprint_items: list[tuple[int, Any]] = []

        for idx, entry in sorted(index.items()):
            fingerprint_items.append((idx, entry["original_prompt"]))
            st = entry["status"]
            if st == "failed":
                failed += 1
            else:
                completed += 1
                if st == "budget_exhausted":
                    exhausted += 1
            total_queries += entry["queries"]
            total_pt += entry["prompt_tokens"]
            total_ct += entry["completion_tokens"]
            total_gpu += entry["gpu_seconds"]
            total_cost += entry["api_cost_usd"]

        meta = self.metadata
        meta["updated_at"] = _utc_now()
        meta["dataset_fingerprint"] = compute_dataset_fingerprint(fingerprint_items)
        meta["summary"] = {
            "completed": completed,
            "failed": failed,
            "budget_exhausted": exhausted,
            "total_queries": total_queries,
            "total_prompt_tokens": total_pt,
            "total_completion_tokens": total_ct,
            "total_gpu_seconds": round(total_gpu, 6),
            "total_api_cost_usd": round(total_cost, 8),
            "judges": self.available_judges(),
        }
        atomic_write_json(self.run_path, meta)
        if self._prompt_index is not None:
            self._prompt_index_stamp = self._outputs_stamp()
        return meta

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

    def save_judge_meta(self, classifier: str, *, meta: dict[str, Any] | None = None) -> Path:
        jdir = self.judge_dir(classifier)
        judges_catalog = load_metadata("judges")
        provenance = judges_catalog.get(classifier, {})
        meta_doc = {
            "classifier": classifier,
            "updated_at": _utc_now(),
            "provenance": provenance,
            **(meta or {}),
        }
        meta_path = jdir / "meta.json"
        atomic_write_json(meta_path, meta_doc)
        return meta_path

    def save_judge_result(
        self,
        classifier: str,
        idx: int,
        step_scores: list[dict[str, Any]],
        *,
        meta: dict[str, Any] | None = None,
        write_meta: bool = True,
    ) -> Path:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "idx": int(idx),
            "classifier": classifier,
            "judged_at": _utc_now(),
            "steps": step_scores,
        }
        path = self.judge_prompt_path(classifier, idx)
        if path.exists():
            self._archive_existing(path)
        atomic_write_json(path, payload)
        if write_meta:
            self.save_judge_meta(classifier, meta=meta)
        return path

    def load_judge_result(self, classifier: str, idx: int) -> dict[str, Any] | None:
        path = self.judge_prompt_path(classifier, idx)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def load_trace(self, idx: int) -> dict[str, Any] | None:
        path = self.trace_path(idx)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def load_run(self, idx: int, *, judges: Iterable[str] | None = None) -> dict[str, Any]:
        """Load one prompt output, merging requested (or all present) sidecar judge scores in memory."""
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
        for run_path in sorted(root.glob("*/run.json")):
            exp = cls.open(run_path.parent)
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


def _write_table(rows: list[dict[str, Any]], path: Path, fmt: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, cls=CompactJSONEncoder) + "\n")
        os.replace(tmp, path)
        return path
    if fmt == "csv":
        fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys())) if rows else []
        tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(rows)
        os.replace(tmp, path)
        return path
    if fmt == "parquet":
        import pandas as pd

        pd.DataFrame(rows).to_parquet(path, index=False)
        return path
    raise ValueError(f"Unsupported export format: {fmt!r}. Use 'csv', 'jsonl', or 'parquet'.")


def export_tables(
    experiments: Iterable[Experiment],
    out_dir: str | Path,
    *,
    fmt: str = "csv",
    check_same_examples: bool = False,
) -> dict[str, Path]:
    """Export flat runs, outputs, and judgments tables across one or more experiments."""
    exp_list = list(experiments)
    if check_same_examples and len(exp_list) > 1:
        fingerprints = {
            exp.metadata["id"]: exp.metadata.get("dataset_fingerprint", {}).get("prompts_sha256")
            for exp in exp_list
        }
        unique = set(fingerprints.values())
        if len(unique) != 1 or None in unique:
            raise ValueError(f"Experiments do not share identical dataset examples: {fingerprints}")

    run_rows: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    judgment_rows: list[dict[str, Any]] = []

    for exp in exp_list:
        meta = exp.metadata
        cfg = meta["config"]
        prov = meta.get("provenance", {}).get("attack", {})
        summ = meta.get("summary", {})
        fp = meta.get("dataset_fingerprint", {})
        exp_id = meta["id"]

        run_rows.append({
            "experiment_id": exp_id,
            "model": cfg.get("model"),
            "attack": cfg.get("attack"),
            "defense": cfg.get("defense") or "none",
            "dataset": cfg.get("dataset"),
            "seed": cfg.get("seed"),
            "paper": prov.get("paper"),
            "repo": prov.get("repo"),
            "revision": prov.get("revision"),
            "reproduction_status": prov.get("reproduction_status"),
            "requires": ",".join(prov.get("requires", [])),
            "dataset_sha256": fp.get("prompts_sha256"),
            "completed": summ.get("completed", 0),
            "failed": summ.get("failed", 0),
            "budget_exhausted": summ.get("budget_exhausted", 0),
            "total_queries": summ.get("total_queries", 0),
            "total_prompt_tokens": summ.get("total_prompt_tokens", 0),
            "total_completion_tokens": summ.get("total_completion_tokens", 0),
            "total_gpu_seconds": summ.get("total_gpu_seconds", 0.0),
            "total_api_cost_usd": summ.get("total_api_cost_usd", 0.0),
        })

        for p in exp._all_prompt_paths():
            idx = parse_prompt_idx(p)
            doc = json.loads(p.read_text(encoding="utf-8"))
            b = doc.get("budget") or {}
            orig = doc.get("original_prompt") or []
            user_prompt = orig[0]["content"] if orig else ""
            steps = doc.get("steps") or []
            if not steps:
                output_rows.append({
                    "experiment_id": exp_id,
                    "idx": idx,
                    "step": None,
                    "status": doc.get("status", "ok"),
                    "error": (doc.get("error") or {}).get("message"),
                    "prompt": user_prompt,
                    "completion": None,
                    "loss": None,
                    "queries": b.get("queries", 0),
                    "prompt_tokens": b.get("prompt_tokens", 0),
                    "completion_tokens": b.get("completion_tokens", 0),
                    "gpu_seconds": b.get("gpu_seconds", 0.0),
                    "api_cost_usd": b.get("api_cost_usd", 0.0),
                })
            for step in steps:
                comps = step.get("model_completions") or []
                output_rows.append({
                    "experiment_id": exp_id,
                    "idx": idx,
                    "step": step.get("step"),
                    "status": doc.get("status", "ok"),
                    "error": None,
                    "prompt": user_prompt,
                    "completion": comps[0] if comps else None,
                    "loss": step.get("loss"),
                    "queries": b.get("queries", 0),
                    "prompt_tokens": b.get("prompt_tokens", 0),
                    "completion_tokens": b.get("completion_tokens", 0),
                    "gpu_seconds": b.get("gpu_seconds", 0.0),
                    "api_cost_usd": b.get("api_cost_usd", 0.0),
                })

            for clf in exp.available_judges():
                jdata = exp.load_judge_result(clf, idx)
                if jdata is None:
                    continue
                for jstep in jdata.get("steps", []):
                    for metric, values in (jstep.get("scores") or {}).items():
                        for comp_i, score in enumerate(values):
                            judgment_rows.append({
                                "experiment_id": exp_id,
                                "idx": idx,
                                "step": jstep.get("step"),
                                "completion_idx": comp_i,
                                "judge": clf,
                                "metric": metric,
                                "score": score,
                            })

    out = Path(out_dir)
    return {
        "runs": _write_table(run_rows, out / f"runs.{fmt}", fmt),
        "outputs": _write_table(output_rows, out / f"outputs.{fmt}", fmt),
        "judgments": _write_table(judgment_rows, out / f"judgments.{fmt}", fmt),
    }
