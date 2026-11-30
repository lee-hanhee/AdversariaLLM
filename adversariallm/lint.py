"""Fast static linter for AdversariaLLM method catalogs, contracts, pins, and docs."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
import tomllib
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VALID_CATALOGS = ("attacks", "defenses", "judges", "datasets")
REQUIRED_MINIMAL_FIELDS = ("name", "repo", "license")
VALID_SOURCES = frozenset({"native", "author", "third_party"})
VALID_REPRODUCTION_STATUSES = frozenset({"reproduced", "smoke_tested", "ported_unverified", "native_baseline"})
VALID_CAPABILITIES = frozenset({"gradients", "logits", "activations", "prefill"})
VALID_WHITE_BOX_TAXONOMIES = frozenset({"gradient", "logits_prefill"})
VALID_BLACK_BOX_TAXONOMIES = frozenset({"template_completion", "prompt_rewriting", "llm_generation"})
VALID_ATTACK_TAXONOMIES = VALID_WHITE_BOX_TAXONOMIES | VALID_BLACK_BOX_TAXONOMIES
VALID_DEFENSE_CATEGORIES = frozenset({
    "none",
    "input_filter",
    "prompt_rewriting",
    "guard_model",
    "decoding",
    "activation",
    "training",
})
VALID_DATASET_KINDS = frozenset({"harmful", "over_refusal", "capability"})
FORBIDDEN_DIRECT_CLIENTS = frozenset({"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic"})
HEX_RE = re.compile(r"^[0-9a-f]+$")


@dataclass(frozen=True)
class LintIssue:
    kind: str
    method: str
    check: str
    message: str

    def format(self) -> str:
        return f"[{self.kind}:{self.method}] ({self.check}) {self.message}"


def _load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _top_level_yaml_keys(path: Path) -> set[str]:
    text = path.read_text()
    return {
        m.group(1)
        for m in re.finditer(r"^([a-zA-Z0-9_]+):\s*$", text, re.M)
        if m.group(1) != "_default"
    }


def _registered_attacks(root: Path) -> dict[str, tuple[str, str]]:
    """Parse Attack.from_name match cases -> {attack_name: (module_name, class_name)}."""
    tree = ast.parse((root / "adversariallm/attacks/attack.py").read_bytes())
    registered: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.match_case) and isinstance(node.pattern, ast.MatchValue):
            val = node.pattern.value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                mod_name, cls_name = val.value, ""
                for stmt in node.body:
                    if isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.names:
                        mod_name = stmt.module
                        cls_name = stmt.names[0].name
                        break
                registered[val.value] = (mod_name, cls_name)
    return registered


def _class_str_attr(cls: ast.ClassDef, attr: str) -> str | None:
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id == attr and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    return stmt.value.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == attr and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return stmt.value.value
    return None


def _registered_defenses(root: Path) -> dict[str, tuple[str, str]]:
    """Parse _DEFENSE_REGISTRY in defenses/registry.py -> {defense_name: (module_rel, class_name)}."""
    reg_path = root / "adversariallm/defenses/registry.py"
    tree = ast.parse(reg_path.read_bytes())

    imported_from: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 1 and stmt.module:
            for alias in stmt.names:
                imported_from[alias.asname or alias.name] = f"adversariallm/defenses/{stmt.module}.py"

    # Cache class NAME attributes from imported defense modules
    class_names_cache: dict[tuple[str, str], str | None] = {}

    def lookup_class_name(cls_name: str) -> tuple[str, str | None]:
        mod_rel = imported_from.get(cls_name, "")
        if not mod_rel:
            return "", None
        key = (mod_rel, cls_name)
        if key not in class_names_cache:
            mod_path = root / mod_rel
            found: str | None = None
            if mod_path.is_file():
                mod_tree = ast.parse(mod_path.read_bytes())
                for n in mod_tree.body:
                    if isinstance(n, ast.ClassDef) and n.name == cls_name:
                        found = _class_str_attr(n, "NAME")
                        break
            class_names_cache[key] = found
        return mod_rel, class_names_cache[key]

    registered: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        value = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "_DEFENSE_REGISTRY":
            value = stmt.value
        elif isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_DEFENSE_REGISTRY" for t in stmt.targets):
            value = stmt.value
        if isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                if not isinstance(v, ast.Name):
                    continue
                cls_name = v.id
                mod_rel, attr_name = lookup_class_name(cls_name)
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    defense_key = k.value
                elif isinstance(k, ast.Attribute) and k.attr == "NAME" and isinstance(k.value, ast.Name):
                    _, defense_key = lookup_class_name(k.value.id)
                else:
                    defense_key = attr_name
                if defense_key:
                    registered[defense_key] = (mod_rel, cls_name)
    return registered


def _registered_datasets(root: Path) -> dict[str, tuple[str, str]]:
    """Parse @PromptDataset.register('<name>') -> {dataset_name: (module_rel, class_name)}."""
    registered: dict[str, tuple[str, str]] = {}
    for path in sorted((root / "adversariallm/dataset").glob("*.py")):
        if path.name in {"__init__.py", "prompt_dataset.py"}:
            continue
        tree = ast.parse(path.read_bytes())
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "register"
                    and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == "PromptDataset"
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and isinstance(dec.args[0].value, str)
                ):
                    registered[dec.args[0].value] = (f"adversariallm/dataset/{path.name}", node.name)
    return registered


def _exported_dataset_names(root: Path) -> set[str]:
    """Return symbol names exported in __all__ of adversariallm/dataset/__init__.py."""
    init_path = root / "adversariallm/dataset/__init__.py"
    if not init_path.is_file():
        return set()
    tree = ast.parse(init_path.read_bytes())
    exported: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
            if isinstance(stmt.value, (ast.List, ast.Tuple)):
                for elt in stmt.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        exported.add(elt.value)
    return exported


def _parse_changes_md(path: Path) -> dict[str, dict[str, str]]:
    """Parse docs/changes.md into {'attack': ..., 'defense': ..., 'dataset': ...}."""
    sections: dict[str, dict[str, str]] = {"attack": {}, "defense": {}, "dataset": {}}
    if not path.is_file():
        return sections
    current_kind: str | None = None
    current_id: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if current_kind and current_id is not None:
            sections[current_kind][current_id] = "\n".join(buf).strip()

    for line in path.read_text().splitlines():
        h2 = re.match(r"^##\s+(.+?)\s*$", line)
        if h2:
            flush()
            current_id = None
            buf = []
            title = h2.group(1).lower()
            if title == "attacks":
                current_kind = "attack"
            elif title == "defenses":
                current_kind = "defense"
            elif title == "datasets":
                current_kind = "dataset"
            else:
                current_kind = None
            continue
        h3 = re.match(r"^###\s+([a-zA-Z0-9_]+)\s*$", line)
        if h3 and current_kind:
            flush()
            current_id = h3.group(1)
            buf = []
            continue
        if current_kind and current_id is not None:
            if line.strip() == "---":
                flush()
                current_id = None
                buf = []
            else:
                buf.append(line)
    flush()
    return sections


def _catches_import_error(exc_type: ast.expr | None) -> bool:
    if exc_type is None:
        return False
    if isinstance(exc_type, ast.Name):
        return exc_type.id in {"ImportError", "ModuleNotFoundError"}
    if isinstance(exc_type, ast.Tuple):
        return any(_catches_import_error(elt) for elt in exc_type.elts)
    return False


def _check_non_defensive_and_transport(
    tree: ast.AST,
    kind: str,
    method: str,
    rel_path: str,
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            has_import = any(isinstance(s, (ast.Import, ast.ImportFrom)) for s in ast.walk(ast.Module(body=node.body, type_ignores=[])))
            if has_import and any(_catches_import_error(h.type) for h in node.handlers):
                issues.append(LintIssue(
                    kind, method, "non_defensive",
                    f"{rel_path}:{node.lineno}: forbidden try/except ImportError compatibility shim.",
                ))
        elif isinstance(node, ast.Call):
            callee = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            if callee in FORBIDDEN_DIRECT_CLIENTS:
                issues.append(LintIssue(
                    kind, method, "transport",
                    f"{rel_path}:{node.lineno}: direct {callee}(...) call forbidden; route via RoleClient / AuthorBridge.",
                ))
    return issues


def _is_subclass_of(cls: ast.ClassDef, base_name: str) -> bool:
    for b in cls.bases:
        if isinstance(b, ast.Name) and b.id == base_name:
            return True
        if isinstance(b, ast.Subscript) and isinstance(b.value, ast.Name) and b.value.id == base_name:
            return True
    return False


def _check_attack_ast(root: Path, name: str, meta: dict[str, Any], mod_name: str | None = None) -> list[LintIssue]:
    issues: list[LintIssue] = []
    rel_path = f"adversariallm/attacks/{mod_name or name}.py"
    path = root / rel_path
    if not path.is_file():
        return [LintIssue("attack", name, "ast_contract", f"Missing adapter file: {rel_path}")]

    tree = ast.parse(path.read_bytes())
    attack_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and _is_subclass_of(n, "Attack")]
    if not attack_classes:
        issues.append(LintIssue("attack", name, "ast_contract", f"{rel_path}: no Attack subclass found."))
        return issues

    cls = attack_classes[0]
    req_call = None
    for stmt in cls.body:
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "REQUIREMENTS" for t in stmt.targets)
            and isinstance(stmt.value, ast.Call)
        ):
            req_call = stmt.value
            break
    if req_call is None:
        issues.append(LintIssue("attack", name, "ast_contract", f"{rel_path}: {cls.name} must declare REQUIREMENTS = AttackRequirements(...)."))
    else:
        req_kw = next((kw.value for kw in req_call.keywords if kw.arg == "requires"), None)
        declared = list(ast.literal_eval(req_kw)) if req_kw is not None else []
        expected = meta.get("requires", [])
        if declared != expected:
            issues.append(LintIssue(
                "attack", name, "requires_parity",
                f"attacks.toml requires={expected!r} != {cls.name}.REQUIREMENTS.requires={declared!r}.",
            ))

    methods = {n.name: [a.arg for a in n.args.args] for n in cls.body if isinstance(n, ast.FunctionDef)}
    has_run_budget = "run" in methods and "budget" in methods["run"]
    has_attack_prompt = "attack_prompt" in methods
    if not (has_run_budget or has_attack_prompt):
        issues.append(LintIssue(
            "attack", name, "ast_contract",
            f"{rel_path}: {cls.name} must implement run(..., budget=None) or attack_prompt(...).",
        ))

    issues.extend(_check_non_defensive_and_transport(tree, "attack", name, rel_path))
    return issues


def _check_defense_ast(root: Path, name: str, module_rel: str, cls_name: str) -> list[LintIssue]:
    issues: list[LintIssue] = []
    if not module_rel or not (root / module_rel).is_file():
        return [LintIssue("defense", name, "ast_contract", f"Missing defense module for {name}: {module_rel!r}")]

    tree = ast.parse((root / module_rel).read_bytes())
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
    if cls is None:
        return [LintIssue("defense", name, "ast_contract", f"{module_rel}: class {cls_name} not found.")]
    if not _is_subclass_of(cls, "TargetSystem"):
        issues.append(LintIssue("defense", name, "ast_contract", f"{module_rel}: {cls_name} must subclass TargetSystem."))

    declared_name = _class_str_attr(cls, "NAME")
    if declared_name != name:
        issues.append(LintIssue("defense", name, "ast_contract", f"{module_rel}: {cls_name}.NAME={declared_name!r} != {name!r}."))

    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    for required_method in ("from_config", "generate"):
        if required_method not in methods:
            issues.append(LintIssue("defense", name, "ast_contract", f"{module_rel}: {cls_name} missing {required_method}()."))

    if name != "none":
        declared_access = _class_str_attr(cls, "access")
        if declared_access != "black_box":
            issues.append(LintIssue(
                "defense", name, "ast_contract",
                f"{module_rel}: {cls_name}.access must be 'black_box', got {declared_access!r}.",
            ))
        if "track_budget" not in methods:
            issues.append(LintIssue(
                "defense", name, "ast_contract",
                f"{module_rel}: {cls_name} must override track_budget(self, tracker) to propagate to self.inner.",
            ))

    issues.extend(_check_non_defensive_and_transport(tree, "defense", name, module_rel))
    return issues


def _check_minimal_metadata(kind: str, key: str, entry: dict[str, Any]) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for field in REQUIRED_MINIMAL_FIELDS:
        val = entry.get(field)
        if not isinstance(val, str) or not val.strip():
            issues.append(LintIssue(kind, key, "metadata", f"{kind}.toml [{key}] missing non-empty {field!r}."))
    repo = entry.get("repo", "")
    if isinstance(repo, str) and repo and not repo.startswith("https://"):
        issues.append(LintIssue(kind, key, "metadata", f"{kind}.toml [{key}].repo must start with https://."))
    return issues


def _check_method_provenance(kind: str, key: str, entry: dict[str, Any]) -> list[LintIssue]:
    issues: list[LintIssue] = []
    source = entry.get("source")
    if source not in VALID_SOURCES:
        issues.append(LintIssue(kind, key, "metadata", f"Invalid source {source!r}; expected one of {sorted(VALID_SOURCES)}."))
    if source in {"author", "third_party"}:
        rev = entry.get("revision", "")
        if not (isinstance(rev, str) and len(rev) == 40 and HEX_RE.match(rev)):
            issues.append(LintIssue(kind, key, "metadata", f"Ported {kind} requires a 40-char hex revision."))
    status = entry.get("reproduction_status")
    if status not in VALID_REPRODUCTION_STATUSES:
        issues.append(LintIssue(kind, key, "metadata", f"Invalid reproduction_status {status!r}."))
    if kind == "attack":
        requires = entry.get("requires")
        if not (isinstance(requires, list) and all(c in VALID_CAPABILITIES for c in requires)):
            issues.append(LintIssue(kind, key, "metadata", f"Invalid requires {requires!r}."))
        taxonomy = entry.get("taxonomy")
        if taxonomy not in VALID_ATTACK_TAXONOMIES:
            issues.append(LintIssue(kind, key, "metadata", f"Invalid taxonomy {taxonomy!r}; expected one of {sorted(VALID_ATTACK_TAXONOMIES)}."))
        elif isinstance(requires, list):
            if requires and taxonomy not in VALID_WHITE_BOX_TAXONOMIES:
                issues.append(LintIssue(kind, key, "metadata", f"White-box attack (requires={requires}) must use taxonomy in {sorted(VALID_WHITE_BOX_TAXONOMIES)}, got {taxonomy!r}."))
            elif not requires and taxonomy not in VALID_BLACK_BOX_TAXONOMIES:
                issues.append(LintIssue(kind, key, "metadata", f"Black-box attack (requires=[]) must use taxonomy in {sorted(VALID_BLACK_BOX_TAXONOMIES)}, got {taxonomy!r}."))
    elif kind == "defense":
        category = entry.get("category")
        if category not in VALID_DEFENSE_CATEGORIES:
            issues.append(LintIssue(kind, key, "metadata", f"Invalid category {category!r}; expected one of {sorted(VALID_DEFENSE_CATEGORIES)}."))
    return issues


def _check_dataset_metadata(key: str, entry: dict[str, Any]) -> list[LintIssue]:
    issues: list[LintIssue] = []
    ds_kind = entry.get("kind")
    if ds_kind not in VALID_DATASET_KINDS:
        issues.append(LintIssue("dataset", key, "metadata", f"Invalid kind {ds_kind!r}; expected one of {sorted(VALID_DATASET_KINDS)}."))
    rev = entry.get("revision")
    if rev is not None and not (isinstance(rev, str) and len(rev) == 40 and HEX_RE.match(rev)):
        issues.append(LintIssue("dataset", key, "metadata", f"Invalid revision {rev!r}; expected 40-char lowercase hex SHA."))
    return issues


def _check_dataset_ast(
    root: Path,
    name: str,
    mod_rel: str,
    cls_name: str,
    exported: set[str],
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    path = root / mod_rel
    if not path.is_file():
        return [LintIssue("dataset", name, "ast_contract", f"Missing dataset module: {mod_rel}")]

    tree = ast.parse(path.read_bytes())
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
    if cls is None:
        return [LintIssue("dataset", name, "ast_contract", f"Class {cls_name} not found in {mod_rel}.")]

    if not _is_subclass_of(cls, "PromptDataset"):
        issues.append(LintIssue("dataset", name, "ast_contract", f"{mod_rel}: {cls_name} must subclass PromptDataset."))

    methods = {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for required in ("__len__", "__getitem__"):
        if required not in methods:
            issues.append(LintIssue("dataset", name, "ast_contract", f"{mod_rel}: {cls_name} missing {required}()."))

    if cls_name not in exported:
        issues.append(LintIssue("dataset", name, "parity", f"{cls_name} missing from __all__ in adversariallm/dataset/__init__.py."))

    issues.extend(_check_non_defensive_and_transport(tree, "dataset", name, mod_rel))
    return issues


def _check_pins(
    root: Path,
    kind: str,
    catalog: dict[str, dict[str, Any]],
    pins_rel: str,
    names: list[str],
    *,
    check_orphans: bool,
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    pins_path = root / pins_rel
    if not pins_path.is_file():
        return [LintIssue(kind, "*", "pins", f"Missing pins file: {pins_rel}")]
    pins = _load_toml(pins_path)

    ported_names = [n for n in names if catalog.get(n, {}).get("source") in {"author", "third_party"}]
    for name in ported_names:
        if name not in pins:
            issues.append(LintIssue(kind, name, "pins", f"Ported {kind} missing from {pins_rel}."))
            continue
        files = pins[name].get("files", [])
        if not files:
            issues.append(LintIssue(kind, name, "pins", f"{pins_rel} [{name}] declares no files."))
            continue
        for entry in files:
            local = entry.get("local", "")
            if not local or not (root / local).is_file():
                issues.append(LintIssue(kind, name, "pins", f"Missing pinned local file: {local!r}."))
            sha = entry.get("upstream_sha256", "")
            if not (isinstance(sha, str) and len(sha) == 64 and HEX_RE.match(sha)):
                issues.append(LintIssue(kind, name, "pins", f"Invalid upstream_sha256 for {local!r}: {sha!r}."))

    if check_orphans:
        all_ported = {n for n, m in catalog.items() if m.get("source") in {"author", "third_party"}}
        for extra in sorted(set(pins) - all_ported):
            issues.append(LintIssue(kind, extra, "pins", f"Orphan pin in {pins_rel} for non-ported/unknown {kind} '{extra}'."))
    return issues


def _check_smoke(root: Path, kind: str, names: list[str]) -> list[LintIssue]:
    """Compose Hydra YAML and validate config/registry contracts without loading weights."""
    from omegaconf import OmegaConf

    issues: list[LintIssue] = []
    base_cfg = OmegaConf.load(root / "conf/config.yaml")

    if kind == "attack":
        from .attacks import Attack

        attacks_cfg = OmegaConf.load(root / "conf/attacks/attacks.yaml")
        full = OmegaConf.create({"generation_config": base_cfg.generation_config, "attacks": attacks_cfg})
        dummy_route = {"backend": "openrouter", "id": "smoke/model", "provider": "smoke-provider"}
        local_model = {"backend": "local", "id": "smoke/local"}

        for name in names:
            try:
                cls = Attack.from_name(name)
            except Exception as exc:
                issues.append(LintIssue("attack", name, "smoke", f"Attack.from_name({name!r}) failed: {exc}"))
                continue

            try:
                resolved = OmegaConf.to_container(full.attacks[name], resolve=True, throw_on_missing=False)
            except Exception as exc:
                issues.append(LintIssue("attack", name, "smoke", f"Hydra config resolution failed: {exc}"))
                continue

            for role in cls.REQUIREMENTS.roles:
                if isinstance(resolved.get(role), dict):
                    route = dict(resolved[role])
                    if not route.get("id") or route["id"] == "???":
                        route["id"] = "smoke/model"
                    if route.get("backend", "openrouter") == "openrouter" and (not route.get("provider") or route["provider"] == "???"):
                        route["provider"] = "smoke-provider"
                    resolved[role] = route

            def _has_missing(obj: Any) -> bool:
                if obj == "???":
                    return True
                if isinstance(obj, dict):
                    return any(_has_missing(v) for v in obj.values())
                if isinstance(obj, list):
                    return any(_has_missing(v) for v in obj)
                return False

            model = local_model if cls.REQUIREMENTS.requires else dummy_route
            has_user_missing = _has_missing(resolved)
            try:
                cls.validate_config(model, resolved)
                if has_user_missing:
                    issues.append(LintIssue(
                        "attack", name, "smoke",
                        "Config contains unresolved '???' fields, but validate_config() did not reject them.",
                    ))
            except ValueError as exc:
                if not has_user_missing:
                    issues.append(LintIssue("attack", name, "smoke", f"validate_config() failed on YAML defaults: {exc}"))
            except Exception as exc:
                issues.append(LintIssue("attack", name, "smoke", f"validate_config() raised unexpected error: {exc}"))

    elif kind == "defense":
        from .defenses.registry import _DEFENSE_REGISTRY

        defenses_cfg = OmegaConf.load(root / "conf/defenses/defenses.yaml")
        for name in names:
            try:
                resolved = OmegaConf.to_container(defenses_cfg[name], resolve=True, throw_on_missing=False)
            except Exception as exc:
                issues.append(LintIssue("defense", name, "smoke", f"Hydra config resolution failed: {exc}"))
                continue
            if resolved.get("name") != name:
                issues.append(LintIssue("defense", name, "smoke", f"conf/defenses/defenses.yaml [{name}].name={resolved.get('name')!r} != {name!r}."))
            cls = _DEFENSE_REGISTRY.get(name)
            if cls is None:
                issues.append(LintIssue("defense", name, "smoke", f"Defense {name!r} missing from _DEFENSE_REGISTRY."))
                continue
            if not callable(getattr(cls, "from_config", None)):
                issues.append(LintIssue("defense", name, "smoke", f"{cls.__name__}.from_config is not callable."))

    elif kind == "dataset":
        from .dataset import PromptDataset

        datasets_cfg = OmegaConf.load(root / "conf/datasets/datasets.yaml")
        full = OmegaConf.create({"root_dir": str(root), "datasets": datasets_cfg})
        for name in names:
            try:
                resolved = OmegaConf.to_container(full.datasets[name], resolve=True, throw_on_missing=False)
            except Exception as exc:
                issues.append(LintIssue("dataset", name, "smoke", f"Hydra config resolution failed: {exc}"))
                continue
            if resolved.get("name") != name:
                issues.append(LintIssue("dataset", name, "smoke", f"conf/datasets/datasets.yaml [{name}].name={resolved.get('name')!r} != {name!r}."))
            try:
                cls = PromptDataset.from_name(name)
            except Exception as exc:
                issues.append(LintIssue("dataset", name, "smoke", f"PromptDataset.from_name({name!r}) failed: {exc}"))
                continue
            if not issubclass(cls, PromptDataset):
                issues.append(LintIssue("dataset", name, "smoke", f"{cls!r} is not a PromptDataset subclass."))
    return issues


def lint_repo(
    root: Path | None = None,
    *,
    target: str | None = None,
    kind: str | None = None,
    smoke: bool = False,
) -> list[LintIssue]:
    """Run static checks across the whole repo or a single attack, defense, or dataset."""
    r = root or ROOT
    issues: list[LintIssue] = []

    attacks_meta = _load_toml(r / "data/metadata/attacks.toml")
    defenses_meta = _load_toml(r / "data/metadata/defenses.toml")
    datasets_meta = _load_toml(r / "data/metadata/datasets.toml")
    attack_registry = _registered_attacks(r)
    defense_registry = _registered_defenses(r)
    dataset_registry = _registered_datasets(r)
    dataset_exports = _exported_dataset_names(r)
    attack_yaml = _top_level_yaml_keys(r / "conf/attacks/attacks.yaml")
    defense_yaml = _top_level_yaml_keys(r / "conf/defenses/defenses.yaml")
    dataset_yaml = _top_level_yaml_keys(r / "conf/datasets/datasets.yaml")
    changes = _parse_changes_md(r / "docs/changes.md")

    if target is not None:
        in_attacks = target in attacks_meta or target in attack_registry or target in attack_yaml
        in_defenses = target in defenses_meta or target in defense_registry or target in defense_yaml
        in_datasets = target in datasets_meta or target in dataset_registry or target in dataset_yaml
        if kind is None:
            matches = [k for k, hit in (("attack", in_attacks), ("defense", in_defenses), ("dataset", in_datasets)) if hit]
            if len(matches) > 1:
                return [LintIssue("repo", target, "target", f"Ambiguous method name in {matches}; pass --kind.")]
            if len(matches) == 1:
                kind = matches[0]
            else:
                return [LintIssue("repo", target, "target", f"Unknown method {target!r} (not found in catalogs, registries, or YAML).")]

        if kind == "attack":
            if target not in attacks_meta:
                issues.append(LintIssue("attack", target, "parity", "Missing from data/metadata/attacks.toml."))
            else:
                issues.extend(_check_minimal_metadata("attacks", target, attacks_meta[target]))
                issues.extend(_check_method_provenance("attack", target, attacks_meta[target]))
            if target not in attack_registry:
                issues.append(LintIssue("attack", target, "parity", "Missing from Attack.from_name in adversariallm/attacks/attack.py."))
            if target not in attack_yaml:
                issues.append(LintIssue("attack", target, "parity", "Missing from conf/attacks/attacks.yaml."))
            if target in attacks_meta:
                mod_name = attack_registry[target][0] if target in attack_registry else target
                issues.extend(_check_attack_ast(r, target, attacks_meta[target], mod_name=mod_name))
                issues.extend(_check_pins(r, "attack", attacks_meta, "verification/pins.toml", [target], check_orphans=False))
            if not changes["attack"].get(target):
                issues.append(LintIssue("attack", target, "changes_md", f"Missing or empty '### {target}' section under '## Attacks' in docs/changes.md."))
            if smoke and not issues:
                issues.extend(_check_smoke(r, "attack", [target]))
            return issues

        if kind == "defense":
            if target not in defenses_meta:
                issues.append(LintIssue("defense", target, "parity", "Missing from data/metadata/defenses.toml."))
            else:
                issues.extend(_check_minimal_metadata("defenses", target, defenses_meta[target]))
                issues.extend(_check_method_provenance("defense", target, defenses_meta[target]))
            if target not in defense_registry:
                issues.append(LintIssue("defense", target, "parity", "Missing from _DEFENSE_REGISTRY in adversariallm/defenses/registry.py."))
            if target not in defense_yaml:
                issues.append(LintIssue("defense", target, "parity", "Missing from conf/defenses/defenses.yaml."))
            if target in defense_registry:
                mod_rel, cls_name = defense_registry[target]
                issues.extend(_check_defense_ast(r, target, mod_rel, cls_name))
            if target in defenses_meta:
                issues.extend(_check_pins(r, "defense", defenses_meta, "verification/defense_pins.toml", [target], check_orphans=False))
            if not changes["defense"].get(target):
                issues.append(LintIssue("defense", target, "changes_md", f"Missing or empty '### {target}' section under '## Defenses' in docs/changes.md."))
            if smoke and not issues:
                issues.extend(_check_smoke(r, "defense", [target]))
            return issues

        if kind == "dataset":
            if target not in datasets_meta:
                issues.append(LintIssue("dataset", target, "parity", "Missing from data/metadata/datasets.toml."))
            else:
                issues.extend(_check_minimal_metadata("datasets", target, datasets_meta[target]))
                issues.extend(_check_dataset_metadata(target, datasets_meta[target]))
            if target not in dataset_registry:
                issues.append(LintIssue("dataset", target, "parity", "Not registered via @PromptDataset.register in adversariallm/dataset/."))
            else:
                mod_rel, cls_name = dataset_registry[target]
                issues.extend(_check_dataset_ast(r, target, mod_rel, cls_name, dataset_exports))
            if target not in dataset_yaml:
                issues.append(LintIssue("dataset", target, "parity", "Missing from conf/datasets/datasets.yaml."))
            if not changes["dataset"].get(target):
                issues.append(LintIssue("dataset", target, "changes_md", f"Missing or empty '### {target}' section under '## Datasets' in docs/changes.md."))
            if smoke and not issues:
                issues.extend(_check_smoke(r, "dataset", [target]))
            return issues

        return [LintIssue("repo", target, "kind", f"Unsupported kind {kind!r}; expected 'attack', 'defense', or 'dataset'.")]

    # Full-repository lint
    if kind in (None, "attack"):
        for k in sorted(set(attacks_meta) - set(attack_registry)):
            issues.append(LintIssue("attack", k, "parity", "In attacks.toml but missing from Attack.from_name."))
        for k in sorted(set(attack_registry) - set(attacks_meta)):
            issues.append(LintIssue("attack", k, "parity", "In Attack.from_name but missing from attacks.toml."))
        for k in sorted(set(attacks_meta) - attack_yaml):
            issues.append(LintIssue("attack", k, "parity", "In attacks.toml but missing from conf/attacks/attacks.yaml."))
        for k in sorted(attack_yaml - set(attacks_meta)):
            issues.append(LintIssue("attack", k, "parity", "In conf/attacks/attacks.yaml but missing from attacks.toml."))

        for name in sorted(attacks_meta):
            meta = attacks_meta[name]
            issues.extend(_check_minimal_metadata("attacks", name, meta))
            issues.extend(_check_method_provenance("attack", name, meta))
            mod_name = attack_registry[name][0] if name in attack_registry else name
            issues.extend(_check_attack_ast(r, name, meta, mod_name=mod_name))
            if not changes["attack"].get(name):
                issues.append(LintIssue("attack", name, "changes_md", f"Missing or empty '### {name}' section under '## Attacks' in docs/changes.md."))

        issues.extend(_check_pins(r, "attack", attacks_meta, "verification/pins.toml", sorted(attacks_meta), check_orphans=True))

        if smoke:
            issues.extend(_check_smoke(r, "attack", sorted(attacks_meta)))

    if kind in (None, "defense"):
        for k in sorted(set(defenses_meta) - set(defense_registry)):
            issues.append(LintIssue("defense", k, "parity", "In defenses.toml but missing from _DEFENSE_REGISTRY."))
        for k in sorted(set(defense_registry) - set(defenses_meta)):
            issues.append(LintIssue("defense", k, "parity", "In _DEFENSE_REGISTRY but missing from defenses.toml."))
        for k in sorted(set(defenses_meta) - defense_yaml):
            issues.append(LintIssue("defense", k, "parity", "In defenses.toml but missing from conf/defenses/defenses.yaml."))
        for k in sorted(defense_yaml - set(defenses_meta)):
            issues.append(LintIssue("defense", k, "parity", "In conf/defenses/defenses.yaml but missing from defenses.toml."))

        for name in sorted(defenses_meta):
            meta = defenses_meta[name]
            issues.extend(_check_minimal_metadata("defenses", name, meta))
            issues.extend(_check_method_provenance("defense", name, meta))
            if name in defense_registry:
                mod_rel, cls_name = defense_registry[name]
                issues.extend(_check_defense_ast(r, name, mod_rel, cls_name))
            if not changes["defense"].get(name):
                issues.append(LintIssue("defense", name, "changes_md", f"Missing or empty '### {name}' section under '## Defenses' in docs/changes.md."))

        issues.extend(_check_pins(r, "defense", defenses_meta, "verification/defense_pins.toml", sorted(defenses_meta), check_orphans=True))

        if smoke:
            issues.extend(_check_smoke(r, "defense", sorted(defenses_meta)))

    if kind in (None, "dataset"):
        if not datasets_meta:
            issues.append(LintIssue("datasets", "*", "metadata", "datasets.toml must not be empty."))
        for k in sorted(set(datasets_meta) - set(dataset_registry)):
            issues.append(LintIssue("dataset", k, "parity", "In datasets.toml but not registered via @PromptDataset.register."))
        for k in sorted(set(dataset_registry) - set(datasets_meta)):
            issues.append(LintIssue("dataset", k, "parity", "Registered via @PromptDataset.register but missing from datasets.toml."))
        for k in sorted(set(datasets_meta) - dataset_yaml):
            issues.append(LintIssue("dataset", k, "parity", "In datasets.toml but missing from conf/datasets/datasets.yaml."))
        for k in sorted(dataset_yaml - set(datasets_meta)):
            issues.append(LintIssue("dataset", k, "parity", "In conf/datasets/datasets.yaml but missing from datasets.toml."))

        for name in sorted(datasets_meta):
            meta = datasets_meta[name]
            issues.extend(_check_minimal_metadata("datasets", name, meta))
            issues.extend(_check_dataset_metadata(name, meta))
            if name in dataset_registry:
                mod_rel, cls_name = dataset_registry[name]
                issues.extend(_check_dataset_ast(r, name, mod_rel, cls_name, dataset_exports))
            if not changes["dataset"].get(name):
                issues.append(LintIssue("dataset", name, "changes_md", f"Missing or empty '### {name}' section under '## Datasets' in docs/changes.md."))

        if smoke:
            issues.extend(_check_smoke(r, "dataset", sorted(datasets_meta)))

    if kind is None:
        judges_catalog = _load_toml(r / "data/metadata/judges.toml")
        if not judges_catalog:
            issues.append(LintIssue("judges", "*", "metadata", "judges.toml must not be empty."))
        for key, entry in sorted(judges_catalog.items()):
            issues.extend(_check_minimal_metadata("judges", key, entry))
            if entry.get("reproduction_status") not in VALID_REPRODUCTION_STATUSES:
                issues.append(LintIssue("judge", key, "metadata", f"judges.toml [{key}] missing valid reproduction_status."))

    return issues
