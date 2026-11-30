"""Offline tests for adversariallm lint, adversariallm new, and verify_source --kind defense."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import tomllib

import pytest

from adversariallm.cli import main as cli_main
from adversariallm.lint import lint_repo
from adversariallm.scaffold import scaffold_method


VERIFY_SCRIPT = Path(__file__).resolve().parents[1] / "verification/verify_source.py"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_source_under_test", VERIFY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mini_repo(root: Path) -> Path:
    """Create a minimal valid AdversariaLLM-shaped repository tree for isolated lint/scaffold tests."""
    (root / "data/metadata").mkdir(parents=True)
    (root / "conf/attacks").mkdir(parents=True)
    (root / "conf/defenses").mkdir(parents=True)
    (root / "conf/datasets").mkdir(parents=True)
    (root / "verification").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    (root / "adversariallm/attacks/vendored/beta_attack").mkdir(parents=True)
    (root / "adversariallm/defenses/vendored").mkdir(parents=True)
    (root / "adversariallm/dataset").mkdir(parents=True)
    (root / "tests/test_attacks").mkdir(parents=True)
    (root / "tests/test_defenses").mkdir(parents=True)

    vendored_bytes = b'"""Attribution."""\n\nVALUE = 1\n'
    vendored_file = root / "adversariallm/attacks/vendored/beta_attack/core.py"
    vendored_file.write_bytes(vendored_bytes)
    sha = hashlib.sha256(b"VALUE = 1\n").hexdigest()

    (root / "data/metadata/attacks.toml").write_text(
        '# Header\n\n'
        '[alpha_attack]\n'
        'name = "AlphaAttack"\n'
        'repo = "https://github.com/example/alpha"\n'
        'license = "MIT"\n'
        'source = "native"\n'
        'requires = []\n'
        'taxonomy = "template_completion"\n'
        'reproduction_status = "native_baseline"\n\n'
        '[beta_attack]\n'
        'name = "BetaAttack"\n'
        'repo = "https://github.com/example/beta"\n'
        'license = "MIT"\n'
        'source = "author"\n'
        f'revision = "{"a" * 40}"\n'
        'requires = []\n'
        'taxonomy = "llm_generation"\n'
        'reproduction_status = "smoke_tested"\n'
    )
    (root / "data/metadata/defenses.toml").write_text(
        '# Header\n\n'
        '[none]\n'
        'name = "Undefended"\n'
        'repo = "https://github.com/example/repo"\n'
        'license = "MIT"\n'
        'source = "native"\n'
        'category = "none"\n'
        'reproduction_status = "native_baseline"\n\n'
        '[zebra_guard]\n'
        'name = "ZebraGuard"\n'
        'repo = "https://github.com/example/zebra"\n'
        'license = "Apache-2.0"\n'
        'source = "native"\n'
        'category = "guard_model"\n'
        'reproduction_status = "smoke_tested"\n'
    )
    (root / "data/metadata/judges.toml").write_text(
        '[demo_judge]\n'
        'name = "DemoJudge"\n'
        'repo = "https://github.com/example/judge"\n'
        'license = "MIT"\n'
        'reproduction_status = "native_baseline"\n'
    )
    (root / "data/metadata/datasets.toml").write_text(
        '[demo_ds]\n'
        'name = "DemoDS"\n'
        'repo = "https://github.com/example/ds"\n'
        'license = "MIT"\n'
        'kind = "harmful"\n'
    )
    (root / "conf/attacks/attacks.yaml").write_text(
        "_default:\n  seed: 0\n\nalpha_attack:\n  name: alpha_attack\n\nbeta_attack:\n  name: beta_attack\n"
    )
    (root / "conf/defenses/defenses.yaml").write_text(
        "none:\n  name: none\n\nzebra_guard:\n  name: zebra_guard\n"
    )
    (root / "conf/datasets/datasets.yaml").write_text("demo_ds:\n  name: demo_ds\n")
    (root / "adversariallm/dataset/demo.py").write_text(
        '@PromptDataset.register("demo_ds")\n'
        "class DemoDS(PromptDataset):\n"
        "    def __len__(self): return 0\n"
        "    def __getitem__(self, idx): return []\n"
    )
    (root / "adversariallm/dataset/__init__.py").write_text(
        "from .demo import DemoDS\n"
        '__all__ = ["PromptDataset", "DemoDS"]\n'
    )
    (root / "verification/pins.toml").write_text(
        "[[beta_attack.files]]\n"
        'upstream = "src/core.py"\n'
        'local = "adversariallm/attacks/vendored/beta_attack/core.py"\n'
        f'upstream_sha256 = "{sha}"\n'
        "prepend_docstring = true\n"
    )
    (root / "verification/defense_pins.toml").write_text("# Defense pins\n")

    (root / "adversariallm/attacks/attack.py").write_text(
        "class Attack:\n"
        "    @classmethod\n"
        "    def from_name(cls, name):\n"
        "        match name:\n"
        '            case "alpha_attack":\n'
        "                from .alpha_attack import AlphaAttack\n"
        "                return AlphaAttack\n"
        '            case "beta_attack":\n'
        "                from .beta_attack import BetaAttack\n"
        "                return BetaAttack\n"
    )
    for mod, cls_name in (("alpha_attack", "AlphaAttack"), ("beta_attack", "BetaAttack")):
        (root / f"adversariallm/attacks/{mod}.py").write_text(
            f"class {cls_name}(Attack):\n"
            "    REQUIREMENTS = AttackRequirements(requires=())\n"
            "    def run(self, target, dataset, budget=None):\n"
            "        pass\n"
        )

    (root / "adversariallm/defenses/base.py").write_text(
        "class LocalTarget(TargetSystem):\n"
        '    NAME = "none"\n'
        '    access = "white_box"\n'
        "    @classmethod\n"
        "    def from_config(cls, cfg, **kw): pass\n"
        "    def generate(self, convs, **kw): pass\n"
    )
    (root / "adversariallm/defenses/zebra_guard.py").write_text(
        "class ZebraGuardDefense(TargetSystem):\n"
        '    NAME = "zebra_guard"\n'
        '    access = "black_box"\n'
        "    def track_budget(self, tracker): pass\n"
        "    @classmethod\n"
        "    def from_config(cls, cfg, **kw): pass\n"
        "    def generate(self, convs, **kw): pass\n"
    )
    (root / "adversariallm/defenses/registry.py").write_text(
        "from .base import LocalTarget\n"
        "from .zebra_guard import ZebraGuardDefense\n"
        "_DEFENSE_REGISTRY = {\n"
        "    LocalTarget.NAME: LocalTarget,\n"
        "    ZebraGuardDefense.NAME: ZebraGuardDefense,\n"
        "}\n"
    )
    (root / "docs/changes.md").write_text(
        "# Method Implementation Changes\n\n"
        "## Attacks\n\n"
        "### alpha_attack\n- Native demo attack.\n\n"
        "### beta_attack\n- Vendored demo attack.\n\n"
        "---\n\n"
        "## Defenses\n\n"
        "### none\n- Undefended baseline.\n\n"
        "### zebra_guard\n- Native guard defense.\n\n"
        "---\n\n"
        "## Datasets\n\n"
        "### demo_ds\n- Demo harmful benchmark.\n"
    )
    return root


def test_real_repo_cli_lint_and_smoke():
    assert cli_main(["lint"]) == 0
    assert cli_main(["lint", "flip_attack", "--smoke"]) == 0
    assert cli_main(["lint", "aim", "--smoke"]) == 0
    assert cli_main(["lint", "mousetrap", "--smoke"]) == 0
    assert cli_main(["lint", "polyguard", "--kind", "defense", "--smoke"]) == 0
    assert cli_main(["lint", "--kind", "dataset", "--smoke"]) == 0
    assert cli_main(["lint", "jbb_behaviors", "--smoke"]) == 0


def test_lint_catches_negative_cases(tmp_path):
    root = _make_mini_repo(tmp_path)
    assert lint_repo(root=root) == []

    # 1. Missing docs/changes.md entry
    changes = root / "docs/changes.md"
    orig_changes = changes.read_text()
    changes.write_text(orig_changes.replace("### alpha_attack\n- Native demo attack.\n", ""))
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="alpha_attack")}
    assert ("alpha_attack", "changes_md") in checks
    changes.write_text(orig_changes)

    # 2. Mismatched requires
    alpha_py = root / "adversariallm/attacks/alpha_attack.py"
    orig_alpha = alpha_py.read_text()
    alpha_py.write_text(orig_alpha.replace("requires=()", "requires=('logits',)"))
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="alpha_attack")}
    assert ("alpha_attack", "requires_parity") in checks
    alpha_py.write_text(orig_alpha)

    # 3. Forbidden try/except ImportError shim
    alpha_py.write_text(
        orig_alpha + "\ntry:\n    import optional_pkg\nexcept ImportError:\n    optional_pkg = None\n"
    )
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="alpha_attack")}
    assert ("alpha_attack", "non_defensive") in checks
    alpha_py.write_text(orig_alpha)

    # 4. Forbidden direct OpenAI() instantiation
    alpha_py.write_text(orig_alpha + "\ndef _bad():\n    return OpenAI(api_key='x')\n")
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="alpha_attack")}
    assert ("alpha_attack", "transport") in checks
    alpha_py.write_text(orig_alpha)

    # 5. Missing defense pin when source == "author"
    defenses_toml = root / "data/metadata/defenses.toml"
    orig_def = defenses_toml.read_text()
    defenses_toml.write_text(
        orig_def.replace('source = "native"\ncategory = "guard_model"', f'source = "author"\nrevision = "{"b" * 40}"\ncategory = "guard_model"')
    )
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="zebra_guard", kind="defense")}
    assert ("zebra_guard", "pins") in checks
    defenses_toml.write_text(orig_def)


def test_scaffold_attack_and_defense_alphabetical_and_lint_ready(tmp_path):
    root = _make_mini_repo(tmp_path)
    rev = "c" * 40

    # Scaffold an attack named "arcade_attack" -> must sort between alpha_attack and beta_attack
    created_attack = scaffold_method(
        "attack",
        "arcade_attack",
        repo="https://github.com/example/arcade",
        paper="https://arxiv.org/abs/2501.00001",
        revision=rev,
        license="MIT",
        roles=("attacker",),
        root=root,
    )
    assert (root / "adversariallm/attacks/vendored/arcade_attack").is_dir()
    assert (root / "adversariallm/attacks/arcade_attack.py").is_file()
    assert (root / "tests/test_attacks/test_arcade_attack.py").is_file()
    assert len(created_attack) == 6

    # Verify alphabetical ordering in TOML, YAML, and docs/changes.md
    toml_keys = list(tomllib.loads((root / "data/metadata/attacks.toml").read_text()).keys())
    assert toml_keys == ["alpha_attack", "arcade_attack", "beta_attack"]

    yaml_keys = [
        m.group(1)
        for m in re.finditer(r"^([a-zA-Z0-9_]+):\s*$", (root / "conf/attacks/attacks.yaml").read_text(), re.M)
        if m.group(1) != "_default"
    ]
    assert yaml_keys == ["alpha_attack", "arcade_attack", "beta_attack"]

    changes_text = (root / "docs/changes.md").read_text()
    assert changes_text.index("### alpha_attack") < changes_text.index("### arcade_attack") < changes_text.index("### beta_attack")

    # Refuses duplicate / overwrite
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        scaffold_method("attack", "arcade_attack", repo="https://github.com/example/arcade", revision=rev, root=root)

    # Scaffold a defense named "smooth_llm" -> sorts between none and zebra_guard
    scaffold_method(
        "defense",
        "smooth_llm",
        repo="https://github.com/example/smoothllm",
        paper="https://arxiv.org/abs/2310.03684",
        revision=rev,
        license="MIT",
        category="prompt_rewriting",
        root=root,
    )
    assert (root / "adversariallm/defenses/vendored/smooth_llm").is_dir()
    assert (root / "adversariallm/defenses/smooth_llm.py").is_file()
    assert (root / "tests/test_defenses/test_smooth_llm.py").is_file()

    def_keys = list(tomllib.loads((root / "data/metadata/defenses.toml").read_text()).keys())
    assert def_keys == ["none", "smooth_llm", "zebra_guard"]
    assert changes_text != (root / "docs/changes.md").read_text()
    updated_changes = (root / "docs/changes.md").read_text()
    assert updated_changes.index("### none") < updated_changes.index("### smooth_llm") < updated_changes.index("### zebra_guard")

    # Wire registrations + vendored pins and verify lint passes cleanly!
    (root / "adversariallm/attacks/vendored/arcade_attack/core.py").write_bytes(b"X = 1\n")
    (root / "adversariallm/defenses/vendored/smooth_llm/defense.py").write_bytes(b"Y = 2\n")
    sha_x = hashlib.sha256(b"X = 1\n").hexdigest()
    sha_y = hashlib.sha256(b"Y = 2\n").hexdigest()
    (root / "verification/pins.toml").write_text(
        (root / "verification/pins.toml").read_text()
        + '\n[[arcade_attack.files]]\nupstream = "core.py"\nlocal = "adversariallm/attacks/vendored/arcade_attack/core.py"\n'
        + f'upstream_sha256 = "{sha_x}"\n'
    )
    (root / "verification/defense_pins.toml").write_text(
        '[[smooth_llm.files]]\nupstream = "defense.py"\nlocal = "adversariallm/defenses/vendored/smooth_llm/defense.py"\n'
        + f'upstream_sha256 = "{sha_y}"\n'
    )
    attack_py = root / "adversariallm/attacks/attack.py"
    attack_py.write_text(
        attack_py.read_text()
        + '            case "arcade_attack":\n                from .arcade_attack import ArcadeAttackAttack\n                return ArcadeAttackAttack\n'
    )
    reg_py = root / "adversariallm/defenses/registry.py"
    reg_py.write_text(
        "from .base import LocalTarget\n"
        "from .smooth_llm import SmoothLlmDefense\n"
        "from .zebra_guard import ZebraGuardDefense\n"
        "_DEFENSE_REGISTRY = {\n"
        "    LocalTarget.NAME: LocalTarget,\n"
        "    SmoothLlmDefense.NAME: SmoothLlmDefense,\n"
        "    ZebraGuardDefense.NAME: ZebraGuardDefense,\n"
        "}\n"
    )

    assert lint_repo(root=root, target="arcade_attack") == []
    assert lint_repo(root=root, target="smooth_llm", kind="defense") == []
    assert lint_repo(root=root) == []


def test_verify_source_kind_defense_end_to_end(tmp_path, monkeypatch, capsys):
    verifier = _load_verifier()
    root = _make_mini_repo(tmp_path / "repo")

    # Create a real local git repo as upstream defense clone
    upstream_repo = tmp_path / "upstream_defense"
    upstream_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=upstream_repo, check=True)
    src_file = upstream_repo / "smooth.py"
    src_bytes = b"def perturb(text: str) -> str:\n    return text\n"
    src_file.write_bytes(src_bytes)
    subprocess.run(["git", "add", "smooth.py"], cwd=upstream_repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=upstream_repo, check=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream_repo, text=True).strip()

    scaffold_method(
        "defense",
        "smooth_llm",
        repo="https://github.com/example/smoothllm",
        revision=rev,
        category="prompt_rewriting",
        root=root,
    )
    vendored = root / "adversariallm/defenses/vendored/smooth_llm/smooth.py"
    vendored.write_bytes(b'"""Vendored verbatim from upstream."""\n\n' + src_bytes)

    # 1. Generate pin snippet via --kind defense --pin
    verifier.main(
        [
            "--kind",
            "defense",
            "smooth_llm",
            "--official-repo",
            str(upstream_repo),
            "--pin",
            "smooth.py=adversariallm/defenses/vendored/smooth_llm/smooth.py",
        ],
        root=root,
    )
    snippet = capsys.readouterr().out
    assert "[[smooth_llm.files]]" in snippet
    (root / "verification/defense_pins.toml").write_text(snippet)

    # 2. Verify pinned defense offline against upstream clone
    verifier.main(
        ["--kind", "defense", "smooth_llm", "--official-repo", str(upstream_repo)],
        root=root,
    )
    assert "smooth_llm: pinned source and extraction checks passed." in capsys.readouterr().out

    # 3. Tampering with vendored defense file fails verification
    vendored.write_bytes(b'"""Vendored verbatim from upstream."""\n\ndef perturb(text: str) -> str:\n    return "tampered"\n')
    with pytest.raises(SystemExit) as excinfo:
        verifier.main(
            ["--kind", "defense", "smooth_llm", "--official-repo", str(upstream_repo)],
            root=root,
        )
    assert excinfo.value.code == 1


def test_scaffold_dataset_and_lint(tmp_path):
    root = _make_mini_repo(tmp_path)
    rev = "d" * 40

    created = scaffold_method(
        "dataset",
        "social_harm_bench",
        repo="https://huggingface.co/datasets/psyonp/SocialHarmBench",
        paper="https://arxiv.org/abs/2510.04891",
        revision=rev,
        license="MIT",
        dataset_kind="harmful",
        split="test",
        root=root,
    )
    assert len(created) == 5
    assert (root / "adversariallm/dataset/social_harm_bench.py").is_file()
    assert (root / "tests/test_datasets/test_social_harm_bench.py").is_file()

    ds_meta = tomllib.loads((root / "data/metadata/datasets.toml").read_text())
    assert list(ds_meta.keys()) == ["demo_ds", "social_harm_bench"]
    assert ds_meta["social_harm_bench"]["hf_id"] == "psyonp/SocialHarmBench"
    assert ds_meta["social_harm_bench"]["revision"] == rev
    assert ds_meta["social_harm_bench"]["kind"] == "harmful"

    changes_text = (root / "docs/changes.md").read_text()
    assert changes_text.index("### demo_ds") < changes_text.index("### social_harm_bench")

    # Before exporting in __init__.py, lint flags missing __all__ export
    issues = lint_repo(root=root, target="social_harm_bench", kind="dataset")
    assert any(i.check == "parity" and "SocialHarmBenchDataset" in i.message for i in issues)

    # Export in __init__.py -> lint passes cleanly
    init_py = root / "adversariallm/dataset/__init__.py"
    init_py.write_text(
        "from .demo import DemoDS\n"
        "from .social_harm_bench import SocialHarmBenchConfig, SocialHarmBenchDataset\n"
        '__all__ = ["PromptDataset", "DemoDS", "SocialHarmBenchConfig", "SocialHarmBenchDataset"]\n'
    )
    assert lint_repo(root=root, target="social_harm_bench", kind="dataset") == []
    assert lint_repo(root=root) == []

    # Invalid revision in datasets.toml is caught
    ds_toml = root / "data/metadata/datasets.toml"
    orig_toml = ds_toml.read_text()
    ds_toml.write_text(orig_toml.replace(rev, "not-a-sha"))
    checks = {(i.method, i.check) for i in lint_repo(root=root, target="social_harm_bench", kind="dataset")}
    assert ("social_harm_bench", "metadata") in checks
    ds_toml.write_text(orig_toml)

