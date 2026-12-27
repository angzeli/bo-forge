"""Distribution, installation, and release-document readiness tests."""

import ast
import re

import pytest
import yaml

from tests._release_readiness_support import (
    PROJECT_ROOT,
    PROJECT_VERSION,
    PYPROJECT,
    RELEASE_DEPENDENCY_PROBE_ENV,
    CampaignSession,
    Path,
    _assert_sdist_contains_release_assets,
    _assert_sdist_test_fixture_works,
    _assert_wheel_package_boundaries,
    _install_api_extra_and_probe,
    _install_app_extra_and_probe,
    _install_core_only_app_missing_streamlit_probe,
    _install_distribution_and_probe,
    bo_forge,
    os,
    packaged_streamlit_app_path,
    pd,
    shutil,
    subprocess,
    sys,
)


def test_version_and_production_complexity_gate_match_project_metadata() -> None:
    lint = PYPROJECT["tool"]["ruff"]["lint"]

    assert bo_forge.__version__ == PROJECT_VERSION
    assert "C901" in lint["select"]
    assert lint["mccabe"]["max-complexity"] == 12
    assert lint["per-file-ignores"]["tests/**/*.py"] == ["C901"]
    assert "LogBusyError" in bo_forge.__all__
    assert "LogConflictError" in bo_forge.__all__
    assert issubclass(bo_forge.LogBusyError, bo_forge.LogWriteError)
    assert issubclass(bo_forge.LogConflictError, bo_forge.LogWriteError)
    assert "Programming Language :: Python :: 3.12" in PYPROJECT["project"]["classifiers"]
    assert "Development Status :: 4 - Beta" in PYPROJECT["project"]["classifiers"]
    assert "Development Status :: 5 - Production/Stable" not in PYPROJECT["project"][
        "classifiers"
    ]

def test_license_file_exists() -> None:
    assert (PROJECT_ROOT / "LICENSE").is_file()

def test_no_duplicate_release_artifacts_in_worktree() -> None:
    duplicate_artifacts = [
        path
        for directory in ["configs", "examples", "notebooks"]
        for path in (PROJECT_ROOT / directory).glob("* 2.*")
    ]

    assert duplicate_artifacts == []

def test_manifest_does_not_reference_removed_screenshot_assets() -> None:
    manifest = (PROJECT_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "recursive-include docs *.md" in manifest
    assert "*.png" not in manifest

def test_manifest_uses_expected_release_directives() -> None:
    manifest = (PROJECT_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in manifest.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    expected = {
        "include CHANGELOG.md",
        "include CONTRIBUTING.md",
        "include LICENSE",
        "include README.md",
        "include START_HERE.md",
        "include ROADMAP_V3_X.md",
        "include SECURITY.md",
        "recursive-include configs *.yaml",
        "recursive-include benchmarks *.py",
        "recursive-include benchmarks/specs *.yaml",
        "recursive-include notebook_assurance *.py",
        "recursive-include docs *.md",
        "include examples/quickstart.py",
        "recursive-include examples *_campaign_log.csv",
        "recursive-include notebooks *.ipynb",
        "recursive-include requirements *.md *.txt",
        "recursive-include tests *.py",
        "include tests/fixtures/provenance_v1.json",
        "include tests/fixtures/cli_parser_v344.json",
        "include tests/fixtures/public_calls_v342.json",
        "include tests/typing_contract/mypy.ini",
        "include bo_forge/py.typed",
        "recursive-include schemas *.json",
        "recursive-include tests/fixtures/cli_json *.json",
    }

    assert set(lines) == expected
    assert all(line.split()[0] in {"include", "recursive-include"} for line in lines)
    assert not any(line.startswith("inclgitude") for line in lines)

def test_structured_tutorial_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/14_structured_campaign_tutorial.yaml",
        "examples/14_structured_campaign_tutorial_campaign_log.csv",
        "notebooks/14_structured_campaign_tutorial.ipynb",
    ]

    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_multi_fidelity_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/15_multi_fidelity_qmfkg.yaml",
        "examples/15_multi_fidelity_qmfkg_campaign_log.csv",
        "notebooks/15_multi_fidelity_qmfkg_campaign.ipynb",
    ]

    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_contextual_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/16_contextual_logei.yaml",
        "examples/16_contextual_logei_campaign_log.csv",
        "notebooks/16_contextual_logei_campaign.ipynb",
    ]

    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_model_profile_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/17_model_profile_logei.yaml",
        "examples/17_model_profile_campaign_log.csv",
        "notebooks/17_model_profile_logei_campaign.ipynb",
    ]

    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_qlog_nei_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/18_noisy_pending_qlognei.yaml",
        "examples/18_noisy_pending_qlognei_campaign_log.csv",
        "notebooks/18_noisy_pending_qlognei_campaign.ipynb",
    ]

    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_qlog_nehvi_assets_and_scope_doc_are_release_files() -> None:
    release_assets = [
        "docs/QLOGNEHVI_FEASIBILITY.md",
        "configs/19_multi_objective_qlognehvi.yaml",
        "examples/19_multi_objective_qlognehvi_campaign_log.csv",
    ]
    for release_asset in release_assets:
        assert (PROJECT_ROOT / release_asset).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

@pytest.mark.parametrize("relative_path", ["README.md", "docs/INSTALLATION.md"])
def test_install_guides_cover_core_app_and_api(relative_path: str) -> None:
    content = (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")

    for requirement in ("bo-forge", "bo-forge[app]", "bo-forge[api]"):
        assert (
            f'pip install "{requirement} @ git+https://github.com/angzeli/bo-forge'
            f'@v{PROJECT_VERSION}"'
        ) in content

def test_botorch_minor_version_is_bounded_for_optimizer_compatibility() -> None:
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert '"botorch>=0.17,<0.18"' in pyproject

def test_contextual_replicate_assets_are_tracked_release_files() -> None:
    release_assets = [
        "configs/21_contextual_replicate_logei.yaml",
        "examples/21_contextual_replicate_campaign_log.csv",
        "tests/test_contextual_replicates.py",
    ]
    for relative_path in release_assets:
        assert (PROJECT_ROOT / relative_path).is_file()

    completed = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *release_assets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

def test_release_checklist_pytest_nodes_reference_existing_tests() -> None:
    checklist = (PROJECT_ROOT / "docs" / "RELEASE_CHECKLIST.md").read_text(
        encoding="utf-8"
    )
    nodes = re.findall(r"(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z0-9_]+)", checklist)

    assert nodes
    for relative_path, test_name in nodes:
        test_path = PROJECT_ROOT / relative_path
        assert test_path.is_file(), relative_path
        tree = ast.parse(test_path.read_text(encoding="utf-8"), filename=str(test_path))
        assert any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == test_name
            for node in tree.body
        ), f"{relative_path}::{test_name}"


def test_release_checklist_isolated_quickstart_recipe_works(tmp_path: Path) -> None:
    probe_root = tmp_path / "bo_forge_quickstart_probe"
    shutil.copytree(PROJECT_ROOT / "configs", probe_root / "configs")
    shutil.copytree(
        PROJECT_ROOT / "examples",
        probe_root / "examples",
        ignore=shutil.ignore_patterns(
            "quickstart_working_log*.csv",
            "*latest_suggestions*.csv",
        ),
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)

    completed = subprocess.run(
        [sys.executable, "examples/quickstart.py"],
        cwd=probe_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert (probe_root / "examples" / "quickstart_working_log.csv").is_file()

def test_generated_constraints_replace_direct_dependency_snapshot() -> None:
    assert not (PROJECT_ROOT / "requirements-lock.txt").exists()
    assert (PROJECT_ROOT / "requirements" / "README.md").is_file()

def test_replicate_ready_demo_executes_repeat_path(tmp_path: Path) -> None:
    config_path = PROJECT_ROOT / "configs" / "08_replicate_aware_logei.yaml"
    seed_log_path = PROJECT_ROOT / "examples" / "08_replicate_aware_campaign_log.csv"
    working_log_path = tmp_path / "bo_forge_08_repeat_ready.csv"
    working_log_path.write_bytes(seed_log_path.read_bytes())
    df = pd.read_csv(working_log_path, keep_default_na=False)
    df.loc[len(df)] = [
        "rep_seed_3a",
        3,
        "observed",
        "manual",
        "rep_3",
        0,
        0.85,
        430,
        1.10,
        "",
        "",
        "",
    ]
    df.to_csv(working_log_path, index=False)

    campaign = CampaignSession.from_files(config_path, working_log_path)
    suggestions = campaign.suggest_next(batch_size=3)

    existing_groups = set(df["replicate_group"].astype(str))
    repeat_rows = suggestions[
        suggestions["replicate_group"].astype(str).isin(existing_groups)
    ]
    exploration_rows = suggestions[
        ~suggestions["replicate_group"].astype(str).isin(existing_groups)
    ]

    assert len(suggestions) == 3
    assert not repeat_rows.empty
    for group, group_suggestions in repeat_rows.groupby("replicate_group"):
        existing_indexes = df.loc[df["replicate_group"] == group, "replicate_index"].astype(
            int
        )
        expected_indexes = list(
            range(
                int(existing_indexes.max()) + 1,
                int(existing_indexes.max()) + 1 + len(group_suggestions),
            )
        )
        assert sorted(group_suggestions["replicate_index"].astype(int).tolist()) == (
            expected_indexes
        )
    assert len(exploration_rows) == 1
    exploration = exploration_rows.iloc[0]
    assert exploration["replicate_group"] == exploration["row_id"]
    assert int(exploration["replicate_index"]) == 0

def test_public_api_exports_are_importable() -> None:
    public_api = (PROJECT_ROOT / "docs" / "PUBLIC_API.md").read_text(encoding="utf-8")
    section = public_api.split("## ✅ Public Package Exports", maxsplit=1)[1].split(
        "## ",
        maxsplit=1,
    )[0]
    exports = re.findall(r"^- `([^`]+)`", section, flags=re.MULTILINE)

    assert exports
    for export in exports:
        assert hasattr(bo_forge, export), f"Missing public export from bo_forge: {export}"

def test_app_console_entrypoint_resolves_packaged_script() -> None:
    app_path = packaged_streamlit_app_path()

    assert app_path.name == "streamlit_app.py"
    assert app_path.is_file()
    assert app_path.parent.name == "bo_forge_app"

def test_full_suite_matrix_requires_both_installed_typing_artifacts() -> None:
    workflow = yaml.load(
        (PROJECT_ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader,
    )
    core = workflow["jobs"]["core-tests"]
    assert {entry["python"] for entry in core["strategy"]["matrix"]["include"]} == {
        "3.11", "3.12", "3.14",
    }
    assert any(step.get("run") == "python -m pytest -p no:cacheprovider"
               for step in core["steps"])
    assert "if" not in core and "continue-on-error" not in core
    suite = next(step for step in core["steps"] if step.get("name") == "Full pytest suite")
    assert "if" not in suite and "continue-on-error" not in suite

    tree = ast.parse((PROJECT_ROOT / "tests/test_release_artifacts.py").read_text())
    test = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "test_built_distributions_install_from_outside_source_tree")
    assert not test.decorator_list
    calls = [node.value for node in test.body if isinstance(node, ast.Expr)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == "_install_distribution_and_probe"]
    assert {ast.unparse(keyword.value) for call in calls for keyword in call.keywords
            if keyword.arg == "artifact"} == {"wheels[0]", "sdists[0]"}

    helper_tree = ast.parse((PROJECT_ROOT / "tests/_release_readiness_support.py").read_text())
    helper = next(node for node in helper_tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_install_distribution_and_probe")
    probes = [node.value for node in helper.body if isinstance(node, ast.Expr)
              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
              and node.value.func.attr == "run" and node.value.args
              and isinstance(node.value.args[0], ast.List)
              and any(isinstance(item, ast.Constant) and item.value == "typing-probe.py"
                      for item in node.value.args[0].elts)]
    assert len(probes) == 1
    assert any(keyword.arg == "check" and isinstance(keyword.value, ast.Constant)
               and keyword.value.value is True for keyword in probes[0].keywords)

@pytest.mark.parametrize("filename, job, loop", [
    ("ci.yml", "package", "for kind in wheel sdist; do"),
    ("release-gate.yml", "validate-tag", "for kind in core sdist; do"),
])
def test_clean_artifact_workflows_require_installed_typing(filename, job, loop) -> None:
    workflow = yaml.load(
        (PROJECT_ROOT / ".github/workflows" / filename).read_text(), Loader=yaml.BaseLoader,
    )
    steps = [step for step in workflow["jobs"][job]["steps"]
             if "_typing_install_probe.py" in step.get("run", "")]
    assert len(steps) == 1
    assert "if" not in steps[0] and "continue-on-error" not in steps[0]
    command = steps[0]["run"]
    loop_body = command.split(loop, maxsplit=1)[1].split("done", maxsplit=1)[0]
    for fragment in ("cp tests/_typing_install_probe.py", "cp -R tests/typing_contract",
                     "PYTHONPATH= MYPYPATH=", 'SOURCE_ROOT="$GITHUB_WORKSPACE"',
                     'bin/python" typing-probe.py)'):
        assert fragment in loop_body
    for fragment in ('"mypy>=1.19,<2" "pandas-stubs>=3.0,<3.1"',
                     "-c requirements/constraints-py312-linux-x86_64.txt",
                     'find_spec("streamlit") is None', 'find_spec("fastapi") is None'):
        assert fragment in "\n".join(step.get("run", "")
                                     for step in workflow["jobs"][job]["steps"])

def test_built_distributions_install_from_outside_source_tree(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    resolve_dependencies = env.get(RELEASE_DEPENDENCY_PROBE_ENV) == "1"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--outdir",
            str(dist_dir),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
        text=True,
    )
    wheels = sorted(dist_dir.glob(f"bo_forge-{PROJECT_VERSION}-*.whl"))
    sdists = sorted(dist_dir.glob(f"bo_forge-{PROJECT_VERSION}.tar.gz"))
    assert wheels, f"No v{PROJECT_VERSION} wheel was built."
    assert sdists, f"No v{PROJECT_VERSION} sdist was built."

    _assert_wheel_package_boundaries(wheels[0])
    _assert_sdist_contains_release_assets(sdists[0])
    _assert_sdist_test_fixture_works(sdists[0], tmp_path / "sdist_tests", env)
    subprocess.run(
        [sys.executable, "-m", "twine", "check", str(wheels[0]), str(sdists[0])],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
        text=True,
    )
    _install_distribution_and_probe(
        artifact=wheels[0],
        probe_root=tmp_path / "wheel_probe",
        env=env,
        install_args=[],
        resolve_dependencies=resolve_dependencies,
    )
    _install_core_only_app_missing_streamlit_probe(
        wheel=wheels[0],
        probe_root=tmp_path / "core_app_probe",
        env=env,
    )
    _install_app_extra_and_probe(
        wheel=wheels[0],
        probe_root=tmp_path / "app_probe",
        env=env,
        resolve_dependencies=resolve_dependencies,
    )
    _install_api_extra_and_probe(
        wheel=wheels[0],
        probe_root=tmp_path / "api_probe",
        env=env,
        resolve_dependencies=resolve_dependencies,
    )
    _install_distribution_and_probe(
        artifact=sdists[0],
        probe_root=tmp_path / "sdist_probe",
        env=env,
        install_args=["--no-build-isolation"],
        resolve_dependencies=resolve_dependencies,
    )
