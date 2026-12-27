# 🗂️ BO Forge Repository Structure

This repository is organised around one rule: the Bayesian optimisation engine lives in the `bo_forge` Python package, while notebooks, the CLI, and the local Streamlit app call that package.

## 🏗️ Top-Level Layout

```text
bo-forge/
├── .github/workflows/                  # Required CI and validation-only tag gate
├── bo_forge/                         # Reusable backend package
├── bo_forge_app/                     # Local Streamlit wrapper
├── bo_forge_api/                     # Optional FastAPI transport package
├── benchmarks/                       # Source-only closed-loop runner and report tools
│   └── specs/                        # Versioned smoke and standard YAML specs
├── configs/                          # YAML campaign definitions
├── examples/                         # Seed CSV logs and runnable scripts
├── notebooks/                        # Notebook-first campaign workflows
├── reports/                          # Generated local reports and figures
├── requirements/                     # Generated hashed platform constraints
├── docs/                             # Quickstart, schema, errors, and repository guides
│   ├── QUICKSTART.md
│   ├── INSTALLATION.md
│   ├── CLI.md
│   ├── STREAMLIT_APP.md
│   ├── STREAMLIT_DEPLOYMENT.md
│   ├── API_PROBE.md
│   ├── API_SECURITY.md
│   ├── CAPABILITY_MATRIX.md
│   ├── PROVENANCE.md
│   ├── PERFORMANCE_BENCHMARKS.md
│   ├── BENCHMARKS.md
│   ├── QLOGNEHVI_FEASIBILITY.md
│   ├── 09_APP_CREATED_CAMPAIGN_TUTORIAL.md
│   ├── CLI_ERROR_EXAMPLES.md
│   ├── CSV_SCHEMA.md
│   ├── COMMON_ERRORS.md
│   ├── PUBLIC_API.md
│   ├── PREDICTIVE_EVALUATION.md
│   ├── MIGRATION_V3.md
│   ├── RELEASE_CHECKLIST.md
│   ├── REPOSITORY_STRUCTURE.md
│   └── roadmap/                      # Completed v0-v2 roadmaps
├── tests/                            # Pytest coverage for package behavior
├── README.md                         # Project overview and documentation links
├── ROADMAP_V3_X.md                   # Active v3 baseline
├── CHANGELOG.md                      # Release history
├── CONTRIBUTING.md                   # Constrained development and contribution guide
├── MANIFEST.in                       # Source distribution file inclusion rules
├── pyproject.toml                    # Package metadata and dependencies
├── SECURITY.md                       # Supported-version and vulnerability-reporting policy
├── LICENSE                           # Project license
└── .gitignore                        # Local artifacts excluded from Git
```

The local tutorial directory `PyTorch & BoTorch/` is intentionally ignored. It is reference material, not package source.

`reports/` is for local outputs created by notebooks, such as campaign reports and diagnostic figures. It is not source data.

[PREDICTIVE_EVALUATION.md](PREDICTIVE_EVALUATION.md) is the canonical scientific
reference for held-out metrics, uncertainty units, result/export contracts, and
adaptive-data limitations. Its existing walkthrough,
[23_predictive_diagnostics.ipynb](../notebooks/23_predictive_diagnostics.ipynb),
is fixture-free and creates/cleans up a temporary workspace instead of writing
a campaign working log or reports into the checkout.

## 📦 Backend Package

The separate `benchmarks/` package and `specs/*.yaml` ship in the source
distribution, not the runtime wheel. Run `python -m benchmarks` from a checkout
or extracted source archive. [BENCHMARKS.md](BENCHMARKS.md) describes the run and
read-only report commands and their artifact layout; these are distinct from
startup/performance measurements in `PERFORMANCE_BENCHMARKS.md`.
The output-free [24_closed_loop_benchmarks.ipynb](../notebooks/24_closed_loop_benchmarks.ipynb)
runs only the six-trial smoke in a temporary workspace, with no new campaign
fixtures and no standard-run execution on Run All.

`bo_forge/` contains the reusable campaign engine. The familiar public modules
are thin compatibility facades over focused ownership packages:

- `_config/`: YAML parsing and feature-combination validation;
- `_campaign/`: schema, validation, reports, persistence/session support,
  provenance-managed mutation transactions, resume inspection, and explicit recovery;
- `_optimization/`: suggestion routing, initial design, single/multi-objective,
  replicate, and qMFKG candidate paths;
- `_diagnostics/`: standard, Pareto, fidelity, contextual, model, structured,
  and replicate figure implementations;
- `_expressions.py`: the restricted expression parser, validator, and evaluator
  shared by constraints and cost models;
- `application.py`: non-HTTP workflow coordination shared by app adapters.

The compatibility facades and remaining focused modules include:

- `config.py`: public dataclasses and strict-parser compatibility facade.
- `constraints.py`: safe constraint expression validation and row feasibility checks.
- `contextual.py`: context-value resolution, fixed-feature translation, and read-only summaries for contextual suggestions.
- `costs.py`: safe deterministic cost expressions, effective-cost accounting, and budget summaries.
- `cli.py`: parser composition and the public `build_parser()`, `run()`, and `main()` entrypoints.
- `errors.py`: custom exception types used across the package.
- `logs.py`: CSV compatibility facade plus locked, fingerprint-aware mutations.
- `multi_objective.py`: Pareto-front, reference-point, and hypervolume helpers for coupled multi-objective campaigns.
- `multifidelity.py`: BoTorch multi-fidelity helper translations for qMFKG campaigns.
- `replicates.py`: explicit replicate aggregation, replicate-derived observation variance, summaries, and best group selection.
- `structured.py`: read-only structured-campaign stage summaries and transition-readiness guidance.
- `session.py`: notebook-oriented `CampaignSession` compatibility facade.
- `validation.py`: validation compatibility facade.
- `transforms.py`: internal user-space to model-space transforms, including one-hot categorical encoding.
- `models.py`: conversion from campaign logs to tensors, model-profile summaries, and GP fitting.
- `acquisition.py`: LogEI, qLogEI, qLogEHVI, and qMFKG acquisition optimisation.
- `suggestions.py`: candidate-generation compatibility facade.
- `diagnostics.py`: user-facing diagnostic compatibility facade.
- `plot_registry.py`: internal plot labels and `CampaignSession` method routing shared by adapters.
- `plot_style.py`: shared matplotlib styling helpers.
- `io.py`: canonical empty-log creation.
- `provenance.py`: public inspection, recovery, adoption, migration, formatting, and fork facade.
- `_campaign/provenance_lifecycle.py`, `provenance_v2.py`, and `provenance_fork.py`:
  preview/apply lifecycle transactions, schema-v2 metadata/archives, and child publication.
- `_campaign/row_changes.py` and `result_import.py`: corrections, withdrawals, and
  results import, recorded in the provenance ledger.
- `_cli/provenance_lifecycle.py`: preview-first lifecycle command adapters.
- `bo_forge_api/provenance.py` and `bo_forge_app/ui/provenance.py`:
  root-bounded API lifecycle routes and Streamlit preview/confirm/reload controls.

Internal CLI ownership lives under `_cli/`:

- `inspection.py`: inspection registration, capability checks, and report exports.
- `campaign.py`: starter config, initialization, suggestion previews/exports/appends, review,
  and observation.
- `starter_config.py`: the starter YAML text written by `init-config`.
- `environment.py`: doctor checks and plot registration/export.
- `common.py`: shared config/log arguments and lazy session loading.
- `errors.py`: CLI-specific failures and error hints.
- `output.py` and `dispatch.py`: existing text/JSON presentation and execution boundaries.
- `provenance.py`, `provenance_lifecycle.py`, and `model_evaluate.py`: retained focused commands.

Command owners depend on shared internal helpers, never back on `bo_forge.cli`.
Composition preserves registration order, including doctor followed by init-config
and init-log.
Internal helpers and private patch locations are not a public compatibility promise.
This CLI-focused extraction leaves API stage storage, session internals, and
validation ownership unchanged.

Most users should start with the `bo-forge` CLI, `CampaignSession`, or the public functions exported from `bo_forge/__init__.py` rather than importing implementation helpers directly.

`bo_forge_app/` contains the local Streamlit wrapper. `streamlit_app.py` is a
small compatibility entrypoint; task-oriented views live in `views/` and
shared controls, theme, form, and state ownership live in `ui/`. `cli.py`
resolves the packaged app script for `bo-forge-app`, and `__main__.py` supports
`python -m bo_forge_app`.

`bo_forge.application` is the internal, non-HTTP app service layer.
`bo_forge_app/service.py` remains a compatibility shim and is not a stable
public API.

`bo_forge_api/` owns the experimental optional FastAPI app, launcher, transport
contracts, and bounded process-local stage store behind `bo-forge-api` and the
`[api]` extra. `bo_forge_app.api`, `api_cli`, and `stages` remain compatibility
shims. The probe is root-bound, local/trusted-network only, and not a
production backend; stages disappear when the launcher process restarts.

## 🚀 How To Use The Repository

Create a constrained local environment and install the package:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install "uv==0.11.3"
./.venv/bin/uv pip install --python ./.venv/bin/python \
  --require-hashes -r requirements/constraints-py312-macos-arm64.txt
./.venv/bin/uv pip install --python ./.venv/bin/python \
  --no-deps --no-build-isolation -e .
```

Choose the platform file described in `requirements/README.md`; Linux CPU
installs also pass `--torch-backend cpu`.

For installed use, the stable commands are:

```bash
pip install "bo-forge @ git+https://github.com/angzeli/bo-forge@v3.4.4"
pip install "bo-forge[app] @ git+https://github.com/angzeli/bo-forge@v3.4.4"
pip install "bo-forge[api] @ git+https://github.com/angzeli/bo-forge@v3.4.4"
bo-forge --version
bo-forge-app
bo-forge-api --help
python -m bo_forge_app --help
```

Run the clean quickstart script:

```bash
./.venv/bin/python examples/quickstart.py
```

Validate a campaign from the terminal:

```bash
bo-forge doctor

bo-forge init-log \
  --config configs/01_simple_2d_maximise_logei.yaml \
  --log examples/my_new_campaign_log.csv

bo-forge validate \
  --config configs/01_simple_2d_maximise_logei.yaml \
  --log examples/01_simple_2d_maximise_logei_campaign_log.csv
```

Open the full simulated workflow:

```bash
./.venv/bin/jupyter notebook notebooks/01_maximisation_logei_campaign.ipynb
```

Run checks before committing:

```bash
./.venv/bin/pytest
./.venv/bin/ruff check .
```

## 📁 Campaign Files

A legacy campaign uses two source files:

- A YAML config in `configs/`, such as `configs/01_simple_2d_maximise_logei.yaml`.
- A canonical CSV log in `examples/` or another working directory.

Newly initialized campaigns also have `<log>.manifest.json`. Keep that manifest
and any sibling provenance archives with the campaign; see [Provenance](PROVENANCE.md).
First-time local setup is covered separately in [Start Here](../START_HERE.md),
which is included in source archives but not the runtime wheel.

The repository also includes:
- `configs/02_simple_2d_minimise_qlogei.yaml` as a small minimisation example,
- `configs/03_simple_3d_maximise_logei.yaml` as a three-variable continuous example,
- `configs/04_simple_4d_maximise_logei.yaml` as a four-variable CLI workflow example,
- `configs/05_simple_mixed_logei.yaml` as a mixed-variable example,
- `configs/06_mixed_constrained_logei.yaml` as a constrained mixed-variable example,
- `configs/07_cost_aware_human_review_logei.yaml` as a cost-aware human-review example,
- `configs/08_replicate_aware_logei.yaml` as a replicate-aware example,
- `configs/10_multi_objective_mixed_constrained_qlogehvi.yaml` as a coupled two-objective mixed constrained example,
- `configs/11_four_objective_mixed_constrained_qlogehvi.yaml` as a four-objective mixed constrained example,
- `configs/12_cost_aware_multi_objective_qlogehvi.yaml` as a three-objective cost-aware qLogEHVI example,
- `configs/13_structured_campaign_core.yaml` as a structured stage-validation and explicit stage-aware suggestion example,
- `configs/14_structured_campaign_tutorial.yaml` as a staged screening/refinement tutorial paired with `notebooks/14_structured_campaign_tutorial.ipynb`,
- `configs/15_multi_fidelity_qmfkg.yaml` as a single-objective continuous-fidelity qMFKG example paired with `notebooks/15_multi_fidelity_qmfkg_campaign.ipynb`,
- `configs/16_contextual_logei.yaml` as a single-objective contextual LogEI example with `feedstock_acidity` fixed at suggestion time, paired with `notebooks/16_contextual_logei_campaign.ipynb`,
- `configs/17_model_profile_logei.yaml` as a single-objective model-profile example paired with `notebooks/17_model_profile_logei_campaign.ipynb`,
- `configs/18_noisy_pending_qlognei.yaml` as a single-objective qLogNEI example with accepted pending review suggestions, paired with `notebooks/18_noisy_pending_qlognei_campaign.ipynb`,
- `configs/19_multi_objective_qlognehvi.yaml` as a coupled multi-objective qLogNEHVI example with accepted pending review suggestions,
- `configs/20_contextual_cost_review_logei.yaml` as a contextual cost-review LogEI example paired with `notebooks/20_contextual_cost_review_logei_campaign.ipynb`,
- `configs/21_contextual_replicate_logei.yaml` as the contextual replicate-aware LogEI example with two contexts and an observed repeated group,
- and `configs/22_discrete_multi_fidelity_qmfkg.yaml` as the ordered-discrete and batch qMFKG example paired with `notebooks/22_discrete_multi_fidelity_qmfkg_campaign.ipynb`.

Seed logs in `examples/` should remain small and clean. Example scripts and notebooks copy them to local working logs before making changes, so the committed seed data stays reproducible. Generated reports and diagnostic figures belong in `reports/`.

## 🧭 Development Rules

- Keep variables in original user units in public DataFrames and CSV files.
- Keep transforms internal to `transforms.py`.
- Pass `config` and `df` explicitly; avoid global campaign state.
- Prefer single-purpose functions with clear error messages.
- Add tests when changing validation, log transitions, or suggestion behavior.
- Do not commit `.venv/`, notebook checkpoints, generated working logs, or `PyTorch & BoTorch/`.
- Put generated reports and figure exports under `reports/`.
