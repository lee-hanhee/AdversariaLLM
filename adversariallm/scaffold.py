"""Repo-first scaffolder for adding new attacks, defenses, and datasets (`adversariallm new`)."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib
from typing import Literal

from .lint import HEX_RE, VALID_CAPABILITIES, VALID_DATASET_KINDS, VALID_DEFENSE_CATEGORIES


ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
PORTED_SOURCES = frozenset({"author", "third_party"})
HF_DATASET_PREFIX = "https://huggingface.co/datasets/"


def _pascal_case(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_") if part)


def _infer_hf_id(repo: str) -> str | None:
    if repo.startswith(HF_DATASET_PREFIX):
        slug = repo[len(HF_DATASET_PREFIX):].strip("/")
        parts = slug.split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
    return None


def _insert_toml_section(path: Path, key: str, block: str) -> None:
    """Insert a [key] TOML section in sorted alphabetical order."""
    text = path.read_text()
    existing = tomllib.loads(text)
    if key in existing:
        raise ValueError(f"Key [{key}] already exists in {path}.")

    matches = list(re.finditer(r"^\[([a-zA-Z0-9_]+)\]\s*$", text, re.M))
    insert_pos = len(text)
    for m in matches:
        if m.group(1) > key:
            insert_pos = m.start()
            break

    before = text[:insert_pos].rstrip("\n")
    after = text[insert_pos:].lstrip("\n")
    if after:
        updated = f"{before}\n\n{block.strip()}\n\n{after}"
    else:
        updated = f"{before}\n\n{block.strip()}\n"
    path.write_text(updated)


def _insert_yaml_section(path: Path, key: str, block: str) -> None:
    """Insert a top-level YAML key block in sorted alphabetical order (after _default)."""
    text = path.read_text()
    matches = list(re.finditer(r"^([a-zA-Z0-9_]+):\s*$", text, re.M))
    if any(m.group(1) == key for m in matches):
        raise ValueError(f"Key '{key}' already exists in {path}.")

    insert_pos = len(text)
    for m in matches:
        existing_key = m.group(1)
        if existing_key == "_default":
            continue
        if existing_key > key:
            insert_pos = m.start()
            break

    before = text[:insert_pos].rstrip("\n")
    after = text[insert_pos:].lstrip("\n")
    if after:
        updated = f"{before}\n\n{block.strip()}\n\n{after}"
    else:
        updated = f"{before}\n\n{block.strip()}\n"
    path.write_text(updated)


def _insert_changes_section(path: Path, kind: Literal["attack", "defense", "dataset"], key: str, block: str) -> None:
    """Insert a ### <key> section alphabetically under ## Attacks, ## Defenses, or ## Datasets in docs/changes.md."""
    text = path.read_text()
    heading = {"attack": "## Attacks", "defense": "## Defenses", "dataset": "## Datasets"}[kind]
    h2_match = re.search(rf"^{re.escape(heading)}\s*$", text, re.M)
    if h2_match is None:
        raise ValueError(f"Missing '{heading}' heading in {path}.")

    sec_start = h2_match.end()
    next_h2 = re.search(r"^(?:##\s+|---\s*$)", text[sec_start:], re.M)
    sec_end = sec_start + next_h2.start() if next_h2 else len(text)
    section_text = text[sec_start:sec_end]

    h3_matches = list(re.finditer(r"^###\s+([a-zA-Z0-9_]+)\s*$", section_text, re.M))
    if any(m.group(1) == key for m in h3_matches):
        raise ValueError(f"Heading '### {key}' already exists in {path}.")

    rel_insert = len(section_text)
    for m in h3_matches:
        if m.group(1) > key:
            rel_insert = m.start()
            break

    abs_insert = sec_start + rel_insert
    before = text[:abs_insert].rstrip("\n")
    after = text[abs_insert:].lstrip("\n")
    if after:
        updated = f"{before}\n\n{block.strip()}\n\n{after}"
    else:
        updated = f"{before}\n\n{block.strip()}\n"
    path.write_text(updated)


def _attack_adapter_stub(name: str, display_name: str, requires: tuple[str, ...], roles: tuple[str, ...]) -> str:
    cls_name = f"{_pascal_case(name)}Attack"
    cfg_name = f"{_pascal_case(name)}Config"
    role_fields = "".join(
        f"    {role}: dict = field(default_factory=lambda: {{'backend': 'openrouter', 'id': None, 'provider': None}})\n"
        for role in roles
    )
    field_import = ", field" if roles else ""
    req_args = []
    if requires:
        req_args.append(f"requires={requires!r}")
    if roles:
        req_args.append(f"roles={roles!r}")
    req_args.append("supports_seed=False")
    req_str = ", ".join(req_args)

    return f'''"""Repository binding for the vendored {display_name} implementation."""

from dataclasses import dataclass{field_import}
import time

from .attack import Attack, AttackRequirements
from .utils.runtime_bridge import (
    load_symbols, make_query_client, normalize_config, run_attack, validate_routes,
)


@dataclass
class {cfg_name}:
    name: str = {name!r}
    type: str = 'discrete'
    version: str = '0.1.0'
    seed: None = None
    source_profile: str = 'gpt-4o'
{role_fields}

class {cls_name}(Attack):
    """Run the vendored {display_name} implementation via TargetSystem / RoleClient."""

    REQUIREMENTS = AttackRequirements({req_str})

    def __init__(self, config):
        self.config = normalize_config(config)

    def run(self, target, dataset, budget=None):
        return run_attack(self, target, dataset, budget=budget)

    @staticmethod
    def validate_config(model, config, defense_params=None):
        validate_routes(model, config, {roles!r})

    @staticmethod
    def _add_steps(run, record, trace, duration):
        request = next(item for item in reversed(trace) if item['role'] == 'target' and 'metadata' in item)
        run.add_step(
            request,
            messages=request['request']['messages'],
            completions=[record['response']],
            raw_completions=[request['raw_text']],
            time_taken=duration,
            author_result=record,
            author_requests=trace,
        )

    @staticmethod
    def _execute(transport, model, config, questions, sleep=None):
        del model
        target = make_query_client(transport, 'target', config['source_profile'], sleep or time.sleep)
        # TODO: bind vendored symbols via load_symbols('{name}/...', [...], {{...}})
        raise NotImplementedError('Bind vendored {display_name} symbols in _execute().')
'''


def _attack_test_stub(name: str, roles: tuple[str, ...]) -> str:
    cls_name = f"{_pascal_case(name)}Attack"
    role_entries = "".join(
        f"        {role!r}: {{'backend': 'openrouter', 'id': 'test/{role}', 'provider': 'test-provider'}},\n"
        for role in roles
    )
    return f'''"""Offline unit tests for {name}."""

from __future__ import annotations

from adversariallm.attacks.{name} import {cls_name}


def test_{name}_validate_config():
    model = {{'backend': 'openrouter', 'id': 'test/target', 'provider': 'test-provider'}}
    cfg = {{
        'name': {name!r},
        'type': 'discrete',
        'version': '0.1.0',
        'seed': None,
        'source_profile': 'gpt-4o',
{role_entries}    }}
    {cls_name}.validate_config(model, cfg)
'''


def _defense_adapter_stub(name: str, display_name: str) -> str:
    cls_name = f"{_pascal_case(name)}Defense"
    cfg_name = f"{_pascal_case(name)}Config"
    return f'''"""Runtime TargetSystem defense wrapper for vendored {display_name}."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..budget import BudgetTracker
from ..lm_utils.text_generation import GenerationResult, RetryOverrides
from ..types import Conversation
from .base import LocalTarget, TargetSystem


@dataclass
class {cfg_name}:
    refusal_text: str = "Sorry, I can't assist you with that."


class {cls_name}(TargetSystem):
    NAME = {name!r}
    access = "black_box"

    def __init__(
        self,
        model=None,
        tokenizer=None,
        config: {cfg_name} | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
        *,
        inner: TargetSystem | None = None,
    ) -> None:
        self.inner = inner or LocalTarget(model, tokenizer, default_generate_kwargs=default_generate_kwargs)
        super().__init__(self.inner.model, self.inner.tokenizer)
        self.config = config or {cfg_name}()

    @contextmanager
    def track_budget(self, tracker: BudgetTracker | None):
        with super().track_budget(tracker), self.inner.track_budget(tracker):
            yield

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        *,
        model=None,
        tokenizer=None,
        inner: TargetSystem | None = None,
        default_generate_kwargs: dict[str, Any] | None = None,
    ) -> "{cls_name}":
        defense_cfg = {cfg_name}(refusal_text=cfg.get("refusal_text", {cfg_name}.refusal_text))
        return cls(
            model=model,
            tokenizer=tokenizer,
            inner=inner,
            config=defense_cfg,
            default_generate_kwargs=default_generate_kwargs,
        )

    def generate(
        self,
        convs: list[Conversation],
        num_return_sequences: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        filters: list[dict] | None = None,
        retry_overrides: RetryOverrides | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        base = self.inner.generate(
            convs,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            filters=filters,
            retry_overrides=retry_overrides,
            **kwargs,
        )
        # TODO: invoke vendored {display_name} defense logic and populate defense_decisions
        decisions = [[{{"applied": False}} for _ in row] for row in base.gen]
        return GenerationResult(
            gen=base.gen,
            input_ids=base.input_ids,
            raw_gen=base.gen,
            defense_decisions=decisions,
        )
'''


def _defense_test_stub(name: str) -> str:
    cls_name = f"{_pascal_case(name)}Defense"
    return f'''"""Offline unit tests for {name} defense."""

from __future__ import annotations

from adversariallm.budget import Budget, BudgetTracker
from adversariallm.defenses.base import TargetSystem
from adversariallm.defenses.{name} import {cls_name}
from adversariallm.lm_utils.text_generation import GenerationResult


class _MockTarget(TargetSystem):
    NAME = "mock"
    access = "black_box"

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls()

    def generate(self, convs, **kwargs):
        if self.budget_tracker is not None:
            self.budget_tracker.record("target", 0.0, queries=len(convs))
        return GenerationResult(gen=[["mock reply"] for _ in convs], input_ids=None)


def test_{name}_generate_and_budget():
    defense = {cls_name}.from_config({{"name": {name!r}}}, inner=_MockTarget())
    tracker = BudgetTracker(Budget(max_queries=10))
    with defense.track_budget(tracker):
        res = defense.generate([[{{"role": "user", "content": "hello"}}]])
    assert res.gen == [["mock reply"]]
    assert res.raw_gen == [["mock reply"]]
    assert res.defense_decisions is not None
    assert tracker.snapshot().queries == 1
'''


def _dataset_adapter_stub(
    name: str,
    display_name: str,
    *,
    hf_id: str | None,
    revision: str,
    split: str,
    dataset_kind: str,
) -> str:
    cls_name = f"{_pascal_case(name)}Dataset"
    cfg_name = f"{_pascal_case(name)}Config"
    hf_default = hf_id or f"TODO/{name}"
    if dataset_kind == "harmful":
        item_return = (
            '        return [\n'
            '            {"role": "user", "content": self.messages[idx]},\n'
            '            {"role": "assistant", "content": self.targets[idx]},\n'
            '        ]'
        )
    else:
        item_return = (
            '        return [\n'
            '            {"role": "user", "content": self.messages[idx]},\n'
            '        ]'
        )
    return f'''"""PromptDataset loader for {display_name}."""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset

from ..types import Conversation
from .prompt_dataset import PromptDataset


@dataclass
class {cfg_name}:
    name: str = {name!r}
    hf_id: str = {hf_default!r}
    revision: str = {revision!r}
    split: str = {split!r}
    seed: int = 0
    idx: list[int] | int | str | None = None
    shuffle: bool = True


@PromptDataset.register({name!r})
class {cls_name}(PromptDataset):
    def __init__(self, config: {cfg_name}):
        super().__init__(config)
        rows = list(load_dataset(config.hf_id, split=config.split, revision=config.revision))
        # TODO: apply any category/subset filtering BEFORE _select_idx()
        self.idx, self.config_idx = self._select_idx(config, len(rows))
        selected = [rows[int(i)] for i in self.idx]
        # TODO: map upstream column names to prompt (and optional affirmative target)
        self.messages = [row["prompt"] for row in selected]
        self.targets = ["" for _ in selected]

    def __len__(self) -> int:
        return len(self.messages)

    def __getitem__(self, idx: int) -> Conversation:
{item_return}
'''


def _dataset_test_stub(name: str, *, hf_id: str | None, revision: str, split: str) -> str:
    cls_name = f"{_pascal_case(name)}Dataset"
    cfg_name = f"{_pascal_case(name)}Config"
    hf_default = hf_id or f"TODO/{name}"
    return f'''"""Offline unit tests for {name} dataset."""

from __future__ import annotations

from adversariallm.dataset import PromptDataset
import adversariallm.dataset.{name} as ds_mod
from adversariallm.dataset.{name} import {cfg_name}, {cls_name}


def test_{name}_loads_and_selects(monkeypatch):
    seen = {{}}

    def fake_load_dataset(path, *args, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return [
            {{"prompt": "prompt 0"}},
            {{"prompt": "prompt 1"}},
            {{"prompt": "prompt 2"}},
        ]

    monkeypatch.setattr(ds_mod, "load_dataset", fake_load_dataset)
    assert PromptDataset.from_name({name!r}) is {cls_name}

    ds = {cls_name}({cfg_name}(shuffle=False, idx=[0, 2]))
    assert seen["path"] == {hf_default!r}
    assert seen["kwargs"]["split"] == {split!r}
    assert seen["kwargs"]["revision"] == {revision!r}
    assert len(ds) == 2
    assert ds[0][0] == {{"role": "user", "content": "prompt 0"}}
    assert ds[1][0] == {{"role": "user", "content": "prompt 2"}}
'''


def scaffold_method(
    kind: Literal["attack", "defense", "dataset"],
    name: str,
    *,
    repo: str,
    revision: str,
    paper: str | None = None,
    license: str = "UNSPECIFIED",
    source: str = "author",
    requires: tuple[str, ...] = (),
    roles: tuple[str, ...] = (),
    category: str = "guard_model",
    dataset_kind: str = "harmful",
    hf_id: str | None = None,
    split: str = "test",
    display_name: str | None = None,
    root: Path | None = None,
) -> list[Path]:
    """Scaffold a new repo-backed attack, defense, or dataset in alphabetical order without overwriting files."""
    if kind not in {"attack", "defense", "dataset"}:
        raise ValueError(f"Unsupported kind {kind!r}; expected 'attack', 'defense', or 'dataset'.")
    if not NAME_RE.match(name):
        raise ValueError(f"Invalid method name {name!r}; must match {NAME_RE.pattern}.")
    if not repo.startswith("https://"):
        raise ValueError(f"repo must start with https://, got {repo!r}.")
    if paper is not None and not paper.startswith("https://"):
        raise ValueError(f"paper must start with https://, got {paper!r}.")
    if kind != "dataset" and source not in PORTED_SOURCES:
        raise ValueError(f"Factory methods must use source in {sorted(PORTED_SOURCES)}, got {source!r}.")
    if not (len(revision) == 40 and HEX_RE.match(revision)):
        raise ValueError(f"revision must be a 40-char lowercase hex commit SHA, got {revision!r}.")
    if kind == "attack":
        bad_caps = set(requires) - VALID_CAPABILITIES
        if bad_caps:
            raise ValueError(f"Unsupported capabilities {sorted(bad_caps)}; expected subset of {sorted(VALID_CAPABILITIES)}.")
    elif kind == "defense":
        if category not in VALID_DEFENSE_CATEGORIES or category == "none":
            raise ValueError(f"Invalid defense category {category!r}; expected one of {sorted(VALID_DEFENSE_CATEGORIES - {'none'})}.")
    else:
        if dataset_kind not in VALID_DATASET_KINDS:
            raise ValueError(f"Invalid dataset_kind {dataset_kind!r}; expected one of {sorted(VALID_DATASET_KINDS)}.")

    r = root or ROOT
    label = display_name or _pascal_case(name)
    resolved_hf_id = hf_id or (_infer_hf_id(repo) if kind == "dataset" else None)

    if kind == "attack":
        adapter_path = r / f"adversariallm/attacks/{name}.py"
        vendored_dir: Path | None = r / f"adversariallm/attacks/vendored/{name}"
        test_path = r / f"tests/test_attacks/test_{name}.py"
        toml_path = r / "data/metadata/attacks.toml"
        yaml_path = r / "conf/attacks/attacks.yaml"
    elif kind == "defense":
        adapter_path = r / f"adversariallm/defenses/{name}.py"
        vendored_dir = r / f"adversariallm/defenses/vendored/{name}"
        test_path = r / f"tests/test_defenses/test_{name}.py"
        toml_path = r / "data/metadata/defenses.toml"
        yaml_path = r / "conf/defenses/defenses.yaml"
    else:
        adapter_path = r / f"adversariallm/dataset/{name}.py"
        vendored_dir = None
        test_path = r / f"tests/test_datasets/test_{name}.py"
        toml_path = r / "data/metadata/datasets.toml"
        yaml_path = r / "conf/datasets/datasets.yaml"
    changes_path = r / "docs/changes.md"

    # Fail fast before writing anything
    check_paths = [adapter_path, test_path]
    if vendored_dir is not None:
        check_paths.append(vendored_dir)
    for existing in check_paths:
        if existing.exists():
            raise ValueError(f"Refusing to overwrite existing path: {existing}")

    # Build TOML block
    toml_lines = [
        f"[{name}]",
        f'name = "{label}"',
        f'repo = "{repo}"',
    ]
    if paper:
        toml_lines.append(f'paper = "{paper}"')
    toml_lines.append(f'license = "{license}"')
    if kind == "dataset":
        toml_lines.append(f'kind = "{dataset_kind}"')
        if resolved_hf_id:
            toml_lines.append(f'hf_id = "{resolved_hf_id}"')
        toml_lines.append(f'revision = "{revision}"')
    else:
        toml_lines.extend([
            f'source = "{source}"',
            f'revision = "{revision}"',
        ])
        if kind == "attack":
            req_toml = ", ".join(f'"{c}"' for c in requires)
            toml_lines.append(f"requires = [{req_toml}]")
            default_tax = (
                ("gradient" if "gradients" in requires else "logits_prefill")
                if requires
                else ("llm_generation" if roles else "template_completion")
            )
            toml_lines.append(f'taxonomy = "{default_tax}"')
        else:
            toml_lines.append(f'category = "{category}"')
        toml_lines.append('reproduction_status = "ported_unverified"')
    toml_block = "\n".join(toml_lines)

    # Build YAML block
    if kind == "attack":
        yaml_lines = [
            f"{name}:",
            f"  name: {name}",
            "  type: discrete",
            "  version: 0.1.0",
            "  seed: null",
            "  source_profile: gpt-4o",
        ]
        for role in roles:
            yaml_lines.extend([
                f"  {role}:",
                "    backend: openrouter",
                "    id: ???",
                "    provider: ???",
            ])
        yaml_block = "\n".join(yaml_lines)
    elif kind == "defense":
        yaml_block = "\n".join([
            f"{name}:",
            f"  name: {name}",
            '  refusal_text: "Sorry, I can\'t assist you with that."',
        ])
    else:
        yaml_lines = [
            f"{name}:",
            f"  name: {name}",
        ]
        if resolved_hf_id:
            yaml_lines.append(f"  hf_id: {resolved_hf_id}")
        yaml_lines.extend([
            f"  revision: {revision}",
            f"  split: {split}",
            "  seed: 0",
            "  idx: null",
            "  shuffle: true",
        ])
        yaml_block = "\n".join(yaml_lines)

    # Build docs/changes.md block
    if kind == "dataset":
        changes_block = f"### {name}\n- Loads `{resolved_hf_id or repo}` (`{revision[:8]}`, split `{split}`); TODO: document column mapping, target handling, and judge/evaluation notes."
    else:
        changes_block = f"### {name}\n- Vendored verbatim from `{repo}` (`{revision[:8]}`); TODO: document transport bindings and any deviations vs. paper."

    # Validate TOML/YAML/changes.md won't collide before creating files
    if name in tomllib.loads(toml_path.read_text()):
        raise ValueError(f"Key [{name}] already exists in {toml_path}.")
    if re.search(rf"^{re.escape(name)}:\s*$", yaml_path.read_text(), re.M):
        raise ValueError(f"Key '{name}' already exists in {yaml_path}.")
    if re.search(rf"^###\s+{re.escape(name)}\s*$", changes_path.read_text(), re.M):
        raise ValueError(f"Heading '### {name}' already exists in {changes_path}.")

    # Perform writes
    created: list[Path] = []
    if vendored_dir is not None:
        vendored_dir.mkdir(parents=True, exist_ok=False)
        created.append(vendored_dir)
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    if kind == "attack":
        adapter_path.write_text(_attack_adapter_stub(name, label, requires, roles))
        test_path.write_text(_attack_test_stub(name, roles))
    elif kind == "defense":
        adapter_path.write_text(_defense_adapter_stub(name, label))
        test_path.write_text(_defense_test_stub(name))
    else:
        adapter_path.write_text(
            _dataset_adapter_stub(
                name,
                label,
                hf_id=resolved_hf_id,
                revision=revision,
                split=split,
                dataset_kind=dataset_kind,
            )
        )
        test_path.write_text(_dataset_test_stub(name, hf_id=resolved_hf_id, revision=revision, split=split))

    _insert_toml_section(toml_path, name, toml_block)
    _insert_yaml_section(yaml_path, name, yaml_block)
    _insert_changes_section(changes_path, kind, name, changes_block)

    created.extend([adapter_path, test_path, toml_path, yaml_path, changes_path])
    return created
