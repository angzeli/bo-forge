# BO Forge Release Checklist

Preparing a release and publishing a release are separate operations. Required
CI for the exact release commit is the authoritative gate. Local checks support
that evidence but do not replace it.

## v3.5.0 Acceptance

The v3.5.0 candidate adds `correct-observation`, `withdraw`, and `import-results`, and is
the first version meant for PyPI. YAML configs, CSV columns, and the manifest schema
version are unchanged; `status=withdrawn` and three ledger operations are new.

Acceptance is required Python 3.11/3.12/3.14 CI on the exact release commit, then the tag
gate for `v3.5.0`, which reruns all 20 notebooks against the built sdist. Before pushing
the tag, confirm the [one-time PyPI setup](#one-time-pypi-setup), because the same run
uploads to PyPI. No performance campaign rerun is claimed for this version.

## v3.4.4 Maintenance Acceptance

The v3.4.4 candidate fixes constrained model-based suggestions, publishes app,
service, and report exports atomically, and adds `bo-forge init-config`. YAML/CSV
schemas, provenance contracts, and the public Python API are unchanged.

Acceptance is required Python 3.11/3.12/3.14 CI on the exact release commit,
followed by the tag gate for `v3.4.4`, which reruns all 20 notebooks against the
built sdist. No separate performance campaign rerun is claimed for this patch.

## v3.4.3 Public Typing Acceptance

The v3.4.3 candidate prepares supported public Python typing without runtime,
BO, YAML/CSV schema, or CLI behavior changes. Local acceptance passed on
macOS/Python 3.12.0 with Mypy 1.20.2 and pandas-stubs 3.0.5.260914, including
fresh core/app/API installations and both installed typing artifacts. The
hash-constrained typing-tool installation probe was corrected and revalidated.
Required Python 3.11/3.12 CI passed on the tagged v3.4.3 commit `010908f3`.

- [x] Review coverage of top-level `bo_forge.__all__`, public config dataclasses,
  session methods, exception attributes, `FitMetadata`, and
  `PredictiveEvaluationResult`, including equivalent compatibility-module imports.
- [x] Use mypy as the required checker with `tests/typing_contract/mypy.ini` and
  versions pinned in `requirements/constraints-*.txt`. Strict consumer checking
  must not be weakened to make a public API mismatch pass.
- [x] Run `tests/_typing_install_probe.py` against fresh, non-editable wheel and
  sdist installations from outside the checkout. Copy the runner, configuration,
  and consumer fixtures to an external temporary workspace; clear `PYTHONPATH`
  and `MYPYPATH`, exclude checkout sources from discovery, and verify that imports
  and type discovery resolve to the installed package.
- [x] Require `tests/typing_contract/positive.py` to pass with the expected types
  and `tests/typing_contract/negative.py` to fail with the expected diagnostics.
  Missing imports, missing stubs, or unrelated errors are not negative acceptance.
  Retain interpreter, checker/dependency versions, artifact identity, installed
  import location, and both fixture outcomes with the evidence.
- [x] Verify `bo_forge/py.typed` in both artifacts and installed packages. Keep the
  consumer fixtures, configuration, and runner in the sdist, not the runtime wheel.
  The marker enables discovery; it does not prove strict typing of internals.
- [x] Verify lightweight runtime imports and unchanged public call forms. Keep
  DataFrames free of static column-schema claims and public `Any` limited to
  deliberate heterogeneous metadata, pandas row values, and plotting kwargs.
  Review narrowed arguments
  or changed return meaning for compatibility, with corresponding consumer fixtures.
- [x] Pass the typing gates in required Python 3.11/3.12 CI for the exact release
  commit, including both installed artifact formats. Local results do not replace CI.

No full notebook or performance campaign rerun is required for this typing-only
patch. Preserve historical evidence and the existing separately scoped notebook
and tag-gate policies below; do not relabel old results as v3.4.3 acceptance.

### Retained CLI Regression Checks

The completed v3.4.2 CLI maintenance remains the regression baseline. Run
`tests/test_cli_compatibility.py` against the captured v3.4.1 parser contract,
including options, defaults, command/help ordering, text output, first-error
selection, command dispatch/lifecycle selectors, and export-before-append sequencing.
Run `tests/test_cli_export_atomicity.py` for partial-write/publication failures and
`tests/test_cli_error_boundaries.py` for unsupported plot formats without suppressing
programming errors. Run the import-boundary check
preventing internal CLI modules from depending on the public entrypoint.
Schema-v1 JSON suggestions and the 16-command inspection set are unchanged.
Run `tests/test_cli_json*.py`, including
`test_cli_json_suggest.py`, `test_cli_json_suggest_workflows.py`, and the parser
compatibility checks in `test_cli_json_contract_edges.py`. Verify rejection of
JSON append/export before loading, generation exactly once, short batches,
stderr warnings, provenance non-mutation, and text export/append compatibility.
Check malformed CSV/UTF-8 input envelopes and the real initial-design golden,
including preserved empty-string fields.
Installed module and console probes must exercise real initial-design and bounded
model-based JSON suggestions, alongside the existing inspection probes. Exercise
`python -m bo_forge`, `python -m bo_forge.cli`, and the installed console script,
plus temporary init, export/append, review, observation, and validation workflows.
Both CI and the release gate run `tests/_cli_json_install_probe.py` from outside the
checkout with `PYTHONPATH` cleared in fresh core wheel and sdist environments,
without inherited system packages or optional app/API dependencies. Verify
the schema, v3.4.1 parser baseline, and all golden fixtures in the sdist and their
exclusion from the wheel. No full performance or notebook campaign rerun is required
for this patch.

The v3.3.4 paired local performance comparison against baseline `6c0d57db` passed:
156/156 processes completed and all 13 case pairs validated. v3.3.x implementation
is complete, and the tag gate passed on the tagged commit. The measured candidate archive predates report-validation and
interruption-checkpoint fixes plus closeout docs. The measurement worker,
workloads, and production code are unchanged; the result does not establish
exact-commit CI. See
[Performance Benchmarks](PERFORMANCE_BENCHMARKS.md).
The verified v3.3.3 full notebook baseline passed 20/20, bound to archive
`466a48c15347e5d8c4d2635afddbeb85acf53c693bd26dc856e47aa6b0fc9f40`
under `reports/notebooks/v3.3.3/seed-baseline-fix/`. This does not certify a rebuilt
candidate. Prepared infrastructure alone is not execution evidence. See
[Notebook Execution](NOTEBOOK_EXECUTION.md). The v3.3.2 source-only coupled
multi-objective and continuous multi-fidelity routes retain their historical evidence.
Measured v3.3.1 acceptance is documented in the benchmark guide, including five
constrained-BO failures. Prepared docs, tests, and CI steps alone do not establish acceptance
or BO superiority. The v3.2.3 diagnostic acceptance remains historical evidence,
not universal calibration certification.
Guidance is not calibration certification.
Commit only the reviewed release changes. Publication still requires passing required
CI on that exact commit; push, tagging, and release publication each require separate
authorization. Implementation completion does not grant publication approval.

## 1. Prepare An Isolated Environment

Use Python 3.11, 3.12, or 3.14 on Linux, or Python 3.12 on macOS, and choose the
matching generated file from `requirements/`:

```bash
python3.12 -m venv /tmp/bo-forge-release
/tmp/bo-forge-release/bin/python -m pip install "uv==0.11.3"
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-release/bin/python \
  --require-hashes --torch-backend cpu \
  -r requirements/constraints-py312-linux-x86_64.txt
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-release/bin/python \
  --no-deps --no-build-isolation -e .
/tmp/bo-forge-release/bin/python -m pip check
```

On macOS, omit `--torch-backend cpu` and use the x86_64 or arm64 file matching
`uname -m`. See [`requirements/README.md`](../requirements/README.md) for exact
regeneration and freshness-verification commands.

The dependency-resolved typing probe uses `uv` beside the release environment's
Python interpreter, falling back to PATH for CI-provided installations. Activating
the environment or installing `uv` globally is not required for the setup above.

Never use a stale repository `.venv` as the only release environment. Do not
commit virtual environments, caches, generated reports, local working logs, or
build directories.

## 2. Fast Local Checks

```bash
/tmp/bo-forge-release/bin/ruff check . --no-cache
/tmp/bo-forge-release/bin/python -m pytest -p no:cacheprovider \
  tests/test_release_assurance.py \
  tests/test_release_artifacts.py \
  tests/test_release_dependency_resolution.py \
  tests/test_release_performance_workflow.py
git diff --check
```

These checks cover version consistency, constraints/workflow contracts,
release-facing path hygiene, package metadata, docs assets, and release
boundaries.

For v3.1.x provenance releases, also run the managed-transaction and adapter
coverage directly:

```bash
/tmp/bo-forge-release/bin/python -m pytest -p no:cacheprovider \
  tests/test_provenance.py \
  tests/test_provenance_resume.py \
  tests/test_provenance_lifecycle.py \
  tests/test_provenance_lifecycle_adapters.py \
  tests/test_provenance_lifecycle_hardening.py \
  tests/test_provenance_acceptance.py \
  tests/test_provenance_closeout.py \
  tests/test_cli_core_and_analysis.py \
  tests/test_app_service.py \
  tests/test_api.py \
  tests/test_api_provenance.py
```

Verify that managed campaign fixtures keep each CSV with its manifest, cross-directory
initialization uses `~/...` rather than serializing author-home components, mismatched
managed files fail closed on load, and rollback-failure tests retain a recoverable CSV
backup.

For v3.1.3 acceptance, follow [Start Here](../START_HERE.md) from a freshly
extracted source archive outside the checkout, using a clean Python 3.12
environment and `python -m pip install ".[app]"`. Check `pip check`, version,
doctor, and the actual installed launcher in a browser: `Campaign`, `Run`, and
`Analyze` must render. Stop the server afterward. Record platform/interpreter,
archive identity, and any unverified OS instructions or environment limitations.
The wheel must exclude `START_HERE.md`; the sdist must contain it and the
lifecycle-hardening/acceptance tests. Existing artifact probes also exercise
bounded adopt, mutate, accept-config, and fork sequences without a model fit.

## 3. Full Local Preflight

### v3.3.4 Performance Acceptance

The retained paired run passed local performance acceptance, and v3.3.x
implementation is complete. The local release gate must pass before commit.
For a new measurement, build baseline
commit `6c0d57db` in an isolated detached worktree and build the candidate sdist
separately. Compare both on the same host with the existing constrained development
environment. The harness must prepare isolated non-editable installations and
exclude environment preparation from sample timings.

```bash
python -m benchmarks.performance run --baseline PATH --candidate PATH --output PATH
python -m benchmarks.performance report --input PATH --output NEWPATH
```

The protocol schedules 13 cases x 2 versions x 6 samples = 156 fresh processes,
with a 600-second per-process deadline and 90-minute overall harness budget.
The manual-only `.github/workflows/performance.yml` uses one Ubuntu 24.04 /
Python 3.12 job, capped at 120 minutes, and always uploads available evidence
for 14 days. Do not add the full performance workload to PR CI or the tag gate.

- [x] Inspect both exact archive identities, installed import locations, and
  constrained environment manifests; no editable installs or dependency upgrades.
- [x] Reconcile all 156 scheduled process outcomes, including failures and missing
  samples; preserve original attempts and never substitute missing times with zero.
- [x] Regenerate the report into a fresh destination without running workloads.
- [x] Record measured medians, spread, and advisory candidate/baseline ratios in
  `docs/PERFORMANCE_BENCHMARKS.md`; historical workstation timings are noncomparable.
- [ ] Pass the full local release gate before commit.
  Support statuses, scientific claims, and publication gates are unchanged.

### Existing Scientific Acceptance

For v3.3.2, use the [benchmark guide](BENCHMARKS.md) from a checkout or extracted
source archive. Numerical CI retains the full six-trial smoke sequentially, with
600 seconds per trial and only four BO suggestion calls:

```bash
python -m benchmarks run --spec benchmarks/specs/smoke.yaml --output /tmp/bo-forge-benchmark-smoke
python -m benchmarks report --run /tmp/bo-forge-benchmark-smoke --output /tmp/bo-forge-benchmark-report
python -m benchmarks run --spec benchmarks/specs/mixed_smoke.yaml --output /tmp/bo-forge-benchmark-mixed-smoke
python -m benchmarks run --spec benchmarks/specs/constrained_mixed_smoke.yaml --output /tmp/bo-forge-benchmark-constrained-mixed-smoke
python -m benchmarks run --spec benchmarks/specs/pending_noisy_smoke.yaml --output /tmp/bo-forge-benchmark-pending-noisy-smoke
python -m benchmarks run --spec benchmarks/specs/multi_objective_smoke.yaml --output /tmp/bo-forge-benchmark-multi-objective-smoke
python -m benchmarks run --spec benchmarks/specs/multi_fidelity_smoke.yaml --output /tmp/bo-forge-benchmark-multi-fidelity-smoke
```

Use new output directories. Inspect planned trial IDs, the spec snapshot, all
statuses, partial traces, and the automatically generated report. Verify that
regeneration is read-only, fitting-free, and objective-free, and that quality
summaries are conditioned on completed trials with failure counts disclosed.
The standard 90-trial run is a separate opt-in acceptance activity, not a CI or
notebook default; retain all evidence and record inspected results in the guide,
separately from exact-commit CI approval. The output-free
`notebooks/24_closed_loop_benchmarks.ipynb` must
use a temporary workspace and run only `smoke.yaml`, never `standard.yaml`.
Its new route instructions are Markdown only; computational cells stay unchanged.

The three additional CI smokes schedule 9 trials/54 evaluations in total and
always retain available artifacts, including failures. Their separate standards
schedule 45 trials/1,080 evaluations, never as part of CI or notebook Run All.
Before replacing the guide's pending placeholder, inspect scheduled identity and
source binding, feasibility, delayed observations and `X_pending`, cancellation
timing, unknown-duration counts, and read-only report regeneration. Preserve all
failed/partial attempts and distinguish local results from exact-commit CI.

The two schema-v3 smokes add 6 trials/36 evaluations. Run their separate standards
(30 trials/600 evaluations) outside CI, retaining every terminal outcome. Verify
MO objective ordering, coupled observations, reference points, and hypervolume;
MF matched initialization, target-only baselines, observed-target regret, affine
modeled cost, and oracle-only projected scores/timing. Run the focused
`tests/test_benchmark_multi_scores.py` and `tests/test_benchmark_multi_evidence.py`
checks. Regenerate v1/v2 reports into new destinations without rerunning objectives.
Verify all new modules and four specs in the extracted sdist, absent from the
runtime wheel. Keep the five historical constrained-BO failures disclosed.

Check that `benchmarks/` is absent from the runtime wheel, while Python sources,
all twelve YAML specs (two original, six schema-v2, and four schema-v3 specs), this
guide, and the notebook are in the
sdist. From a freshly extracted sdist, run `python -m benchmarks --help`,
`python -m benchmarks run --help`, and `python -m benchmarks report --help`.
These bounded archive probes require no fitting, objective evaluations, or full
benchmark suite. Package tests additionally run the controlled-strategy benchmark
history test from the extracted sdist: this evaluates the objective without GP
fitting and verifies managed campaign reloads. Existing package tests retain
their focused provenance checks.

For v3.2.3, run the output-free
`notebooks/23_predictive_diagnostics.ipynb` in an isolated working directory with
the installed package. Its temporary-directory setup creates 20 synthetic rows
through the existing config parser, evaluates `default` and `smooth` with three
folds, and explicitly exports/plots the result without a campaign fixture.
Check summary, predictions, fold outcomes, and metadata; verify original-unit,
noise-inclusive uncertainty and unchanged input CSV/config bytes. Keep the
committed notebook output-free. Inspect the same explicit evaluation route through
`bo-forge model-evaluate --profile default --profile smooth --folds 3 --seed 0`
with config/log paths, and Streamlit `Analyze`; loading or rerunning the page must
not start evaluation. Confirm in-sample labels and session-owned metadata, as well
as rejected unsupported campaigns, observation/fold bounds, and duplicate designs.
These focused checks supplement, not replace, full preflight and exact-commit CI.
Include `tests/test_predictive_exports.py`, `tests/test_predictive_hardening.py`,
`tests/test_fit_metadata.py`, `tests/test_cli_model_evaluate.py`, and
`tests/test_streamlit_predictive_evaluation.py`. Verify failures at every export
write and publication, concurrent no-overwrite publication, retry without refit,
incomplete summary messages, and legacy/managed file changes during evaluation.
The existing Linux full-suite and macOS filesystem jobs exercise the new export
publication path as well as unchanged provenance-fork publication. Inspect summary,
predictions, fold outcomes, and JSON from clean installed-artifact probes too.
Also run `tests/test_predictive_interpretation.py` and `tests/test_notebooks.py`:
check hand-worked arithmetic, NLPD unit rescaling, all unchanged notebook
computation/identity fields, and documentation links. Verify the collapsed
Streamlit interpretation reference for complete and incomplete results; rendering
it must not refit, export, mutate campaigns, or discard cached results. These
checks verify interpretation examples and software behavior, not calibration.

Run `tests/test_predictive_acceptance.py` and
`tests/test_predictive_workflow_acceptance.py` for v3.2.3 synthetic acceptance:
200 midpoint normal quantiles and independent arithmetic, plus complete and
incomplete session/service/CLI/Streamlit/export paths. New AppTests must restore
global state for later process tests. Inspect the existing notebook figures in
an isolated copy without changing its cells, IDs, six-fit workload, or outputs.
Run `tests/test_predictive_evaluation.py::test_bounded_real_gp_fit` explicitly in
numerical CI alongside qMFKG. Require finite predictions, positive observation
variance, and complete outputs, not a prescribed score or learned-model coverage.
External wheel and sdist probes must evaluate five rows with one profile and two
folds, then verify tables, metadata, no-overwrite export, and unchanged sources.
Run `tests/test_diagnostic_export_safety.py` for campaign-file plot aliases,
reserved legacy manifest directories, final-write guards, and Streamlit retry
without refitting. These filesystem checks also run in the macOS selection.

```bash
/tmp/bo-forge-release/bin/python -m pytest -p no:cacheprovider
/tmp/bo-forge-release/bin/ruff check . --no-cache
/tmp/bo-forge-release/bin/python -m bo_forge --version
/tmp/bo-forge-release/bin/python -m bo_forge doctor
/tmp/bo-forge-release/bin/bo-forge --help
/tmp/bo-forge-release/bin/bo-forge-app --help
/tmp/bo-forge-release/bin/bo-forge-api --help
git diff --check
```

Run quickstart from a temporary copy so it cannot create a repository working
log:

```bash
probe=/tmp/bo-forge-quickstart
rm -rf "$probe"
mkdir -p "$probe"
cp -R configs examples "$probe/"
(cd "$probe" && PYTHONPATH="$OLDPWD" \
  /tmp/bo-forge-release/bin/python examples/quickstart.py)
```

Representative read-only CLI checks:

```bash
/tmp/bo-forge-release/bin/python -m bo_forge validate \
  --config configs/01_simple_2d_maximise_logei.yaml \
  --log examples/01_simple_2d_maximise_logei_campaign_log.csv
/tmp/bo-forge-release/bin/python -m bo_forge validate \
  --config configs/18_noisy_pending_qlognei.yaml \
  --log examples/18_noisy_pending_qlognei_campaign_log.csv
/tmp/bo-forge-release/bin/python -m bo_forge fidelity-coverage \
  --config configs/22_discrete_multi_fidelity_qmfkg.yaml \
  --log examples/22_discrete_multi_fidelity_qmfkg_campaign_log.csv
```

## 4. Required CI For The Exact Commit

`.github/workflows/ci.yml` must be green for the exact release commit.

| CI job | Required evidence |
| --- | --- |
| `Static validation` | Ruff, syntax, whitespace, generated-constraints freshness |
| `Core tests (Python 3.11)` | Complete Linux pytest suite under Python 3.11; required v3.4.3 strict mypy consumer checks |
| `Core tests (Python 3.12)` | Complete Linux pytest suite under Python 3.12; required v3.4.3 strict mypy consumer checks |
| `Core tests (Python 3.14)` | Complete Linux pytest suite under Python 3.14; required v3.4.3 strict mypy consumer checks |
| `macOS filesystem and CLI` | Path, symlink, locking, fingerprint, rollback, mode, process, and CLI checks |
| `Bounded real numerical paths` | CPU-only real qMFKG and five-row/two-fold predictive-GP integration with a bounded job timeout |
| `Build and external artifact probes` | PEP 517 build, Twine, package boundaries, external wheel/sdist installs, `pip check`, packaged entrypoints; fresh installed typing acceptance on Python 3.12 |
| `PR notebook assurance` | Ten one-notebook jobs from the built sdist, retained failure evidence, and complete-profile aggregation against that same archive |

The full-suite matrix runs installed typing checks on Python 3.11, 3.12, and 3.14;
the separate fresh external-artifact job uses Python 3.12. These are required
exact-commit gates, not a claim that CI has passed. Verify `tests/_typing_install_probe.py` uses
`tests/typing_contract/mypy.ini` for both consumer fixtures and installed formats.

The PR subset is 01, 04, 08, 12, 14, 18, 20, 22, 23, and 24. The manual
`.github/workflows/notebook-full.yml` workflow and exact-tag release gate must
each use the full 20-notebook profile. The shared workflow uses
`fail-fast: false`, `max-parallel: 2`, and `timeout-minutes: 90` per notebook.
Inspect the aggregate `result.json` and individual failures, confirm
`archive_sha256` against the original built sdist, and require all scheduled
notebooks to have successful evidence. Missing jobs fail the aggregate even if
every available result passed. A passing PR subset is not full-profile acceptance.

Workflow files use read-only repository permissions and bounded timeouts. They
do not use `pull_request_target`, stored publishing credentials, or non-loopback
test listeners. Only the tag gate's `publish` job can request a PyPI identity.

Branch protection and tag protection are GitHub repository settings. This
repository documents the intended required jobs, but workflow files alone do
not prove those server-side settings are enabled. Verify them separately before
publishing.

Confirm the release and security guidance is tracked and the checkout contains
only intended work:

```bash
git status --short
git ls-files --error-unmatch CONTRIBUTING.md SECURITY.md \
  docs/API_SECURITY.md docs/STREAMLIT_DEPLOYMENT.md \
  requirements/README.md .github/workflows/ci.yml \
  .github/workflows/release-gate.yml
```

All intended files must be committed before evaluating the exact commit in CI.
Review [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) and
[API_SECURITY.md](API_SECURITY.md) whenever launcher or API deployment behavior
changes.

## 5. Version And Release Identity

Confirm that these agree:

- `pyproject.toml` project version;
- `bo_forge.__version__`;
- README current version;
- changelog current entry;
- active roadmap baseline/status;
- installation and artifact filenames;
- package maturity classifier;
- intended tag `v<package-version>`.

Historical changelog and roadmap entries should retain their historical
versions. The release-facing scan must report no author-home absolute paths.

## 6. Local Artifact Build

Local builds are validation only. Build outside the checkout and never reuse an
old workstation `dist/` directory for publication:

```bash
artifact_dir=/tmp/bo-forge-dist
rm -rf "$artifact_dir"
mkdir -p "$artifact_dir"
/tmp/bo-forge-release/bin/python -m build --outdir "$artifact_dir"
/tmp/bo-forge-release/bin/python -m twine check "$artifact_dir"/*
```

Inspect the wheel and sdist with the repository contracts:

```bash
/tmp/bo-forge-release/bin/python -m pytest -p no:cacheprovider \
  tests/test_release_artifacts.py::test_built_distributions_install_from_outside_source_tree
```

The wheel contains only runtime packages and distribution metadata. The sdist
contains release docs, generated constraints, configs, seed logs, notebooks,
the source-only `notebook_assurance` package, and tests required by the release
contract. Every assurance Python module must be present in the sdist and absent
from the wheel; [Notebook Execution](NOTEBOOK_EXECUTION.md) describes its CLI.

Specifically, verify that the wheel contains the `bo_forge`, `bo_forge_app`,
and `bo_forge_api` packages, while release documentation, examples, notebooks,
tests, and generated constraints remain outside the wheel and inside the sdist.
The source distribution must include `docs/PROVENANCE.md`; the wheel must
include the provenance facade and internal campaign transaction modules.

## 7. External Installation Probes

Create each probe outside the source checkout, clear `PYTHONPATH`, install under
the matching constraints, and run `pip check`:

```bash
wheel=$(python3.12 - <<'PY'
from pathlib import Path

artifacts = sorted(Path("/tmp/bo-forge-dist").glob("bo_forge-*.whl"))
if len(artifacts) != 1:
    raise SystemExit(f"Expected exactly one wheel, found {len(artifacts)}")
print(artifacts[0])
PY
)
python3.12 -m venv /tmp/bo-forge-wheel-probe
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-wheel-probe/bin/python \
  --torch-backend cpu \
  -c requirements/constraints-py312-linux-x86_64.txt \
  "$wheel"
(cd /tmp && PYTHONPATH= /tmp/bo-forge-wheel-probe/bin/bo-forge --version)
/tmp/bo-forge-wheel-probe/bin/python -m pip check
```

Discover and install the sdist with the same exact-one rule. Then install the
app and API extras in separate clean environments:

```bash
sdist=$(python3.12 - <<'PY'
from pathlib import Path

artifacts = sorted(Path("/tmp/bo-forge-dist").glob("bo_forge-*.tar.gz"))
if len(artifacts) != 1:
    raise SystemExit(f"Expected exactly one source distribution, found {len(artifacts)}")
print(artifacts[0])
PY
)
python3.12 -m venv /tmp/bo-forge-sdist-probe
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-sdist-probe/bin/python \
  --torch-backend cpu \
  -c requirements/constraints-py312-linux-x86_64.txt \
  "$sdist"
/tmp/bo-forge-sdist-probe/bin/python -m pip check

python3.12 -m venv /tmp/bo-forge-app-probe
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-app-probe/bin/python \
  --torch-backend cpu \
  -c requirements/constraints-py312-linux-x86_64.txt \
  "${wheel}[app]"
/tmp/bo-forge-app-probe/bin/python -m pip check

python3.12 -m venv /tmp/bo-forge-api-probe
/tmp/bo-forge-release/bin/uv pip install \
  --python /tmp/bo-forge-api-probe/bin/python \
  --torch-backend cpu \
  -c requirements/constraints-py312-linux-x86_64.txt \
  "${wheel}[api]"
/tmp/bo-forge-api-probe/bin/python -m pip check

PYTHONPATH= /tmp/bo-forge-wheel-probe/bin/bo-forge --help
PYTHONPATH= /tmp/bo-forge-wheel-probe/bin/bo-forge doctor
PYTHONPATH= /tmp/bo-forge-app-probe/bin/bo-forge-app --help
PYTHONPATH= /tmp/bo-forge-api-probe/bin/bo-forge-api --help
(cd /tmp && PYTHONPATH= /tmp/bo-forge-api-probe/bin/python -c \
  'from pathlib import Path; import bo_forge_api; from bo_forge_api.api import create_app; assert not hasattr(bo_forge_api, "create_app"); app = create_app(root=Path(".")); assert app.title')
```

Inspect `bo_forge.__file__` and confirm it is under the probe environment, not
the source checkout.

## 8. Tag Gate And PyPI Upload

`.github/workflows/release-gate.yml` validates a release and then publishes it.
For a pushed `v*` tag or a manual run naming an existing tag, it:

1. checks out the exact tagged commit;
2. requires the tag to equal `v<pyproject version>`;
3. runs required tests and Ruff;
4. builds and verifies wheel/sdist in runner-temporary storage;
5. smoke-installs the exact wheel, source distribution, app extra, and API extra;
6. retains verified files as private GitHub Actions artifacts for 14 days;
7. runs all 20 notebooks and aggregates their evidence against that exact built
   sdist, using the resolved tagged commit for the assurance tooling.

For a pushed tag only, once every step above passes, the `publish` job uploads those
same verified files to PyPI. It never rebuilds them, and a manual run never publishes.
The workflow does not create a GitHub Release, attach files to one, or generate
release prose.

### One-time PyPI setup

The upload uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so no
API token is stored. A maintainer sets it up once, outside this repository:

1. On PyPI's [Publishing page](https://pypi.org/manage/account/publishing/), add a
   pending GitHub publisher:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `bo-forge` |
   | Owner | `angzeli` |
   | Repository name | `bo-forge` |
   | Workflow name | `release-gate.yml` |
   | Environment name | `pypi` |

2. In the GitHub repository, under **Settings > Environments**, create `pypi`. Add
   yourself as a required reviewer so that each upload waits for your approval, and
   limit deployments to `v*` tags.

A pending publisher does not reserve the project name until the first upload. Without
this setup the `publish` job fails after validation has passed and nothing is uploaded;
complete the setup and re-run the failed job within 14 days, while its files are kept.

A version can be uploaded only once, even if it is later deleted. Make the first upload
from a new version's tag. Do not re-push an existing tag to publish it.

## 9. Actual Publication Is Separate

Only after the exact release commit is pushed, clean, protected as intended,
and green in required CI should a maintainer create the matching tag. The files
used for a later manual release must come from the tag-gate run for that exact
tag, never from a workstation's old `dist/` directory.

Creating a tag, GitHub Release, final announcement, or registry upload requires
separate explicit authorization. Preparing v3.5.0 does none of those actions.
Pushing a `v*` tag authorizes the PyPI upload as well, unless the `pypi` environment
requires a reviewer.

After the first successful upload, switch the install commands in `README.md` and the
installation guides to `pip install bo-forge`.
