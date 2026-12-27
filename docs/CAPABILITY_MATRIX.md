# BO Forge Capability Matrix

BO Forge v3.5.0 adds commands that correct a recorded result, withdraw a suggested run,
and import results from a CSV. YAML configs, CSV columns, suggestion algorithms, and
campaign combinations are unchanged. Predictive evaluation has its own narrower scope below;
support for a BO campaign combination does not imply evaluator support.
v3.4.4 adds a feasible-pool fallback for constrained model-based suggestions and
the `init-config` starter command; supported campaign combinations are unchanged.

The prepared [public Python typing contract](PUBLIC_API.md#supported-public-python-typing)
does not expand runtime capabilities or statically validate DataFrame columns.
Local installed typing acceptance passed on macOS/Python 3.12, and required
Python 3.11/3.12 CI passed on the tagged v3.4.3 commit.

v3.4.0 added [schema-v1 CLI JSON inspection](CLI.md#versioned-json-inspection)
for 16 read-only commands. This changes representation only: capability guards,
in-sample model-comparison meaning, next-action advice, and explicit provenance
recovery remain unchanged. v3.4.1 extends the same envelope to
[non-writing suggestion previews](CLI.md#structured-suggestion-previews), using
existing supported campaign routes. JSON rejects append/export flags and does
not reserve rows or create staged bundles. Mutation JSON remains deferred;
production BO support statuses are unchanged.

Legend:

- `supported`: implemented for normal use.
- `read-only/reporting only`: inspection, summaries, reports, or plots exist,
  but suggestion generation for the combination is not implemented.
- `rejected`: config or workflow validation fails clearly.
- `deferred`: intentionally not part of the current supported surface.

## Closed-Loop Benchmark Scope

The source-only [benchmark harness](BENCHMARKS.md) retains v3.3.0 continuous
single-objective Branin, Hartmann3, and Hartmann6, with BO/random/Sobol strategies
and deterministic/noisy observations. This is a harness scope, not a claim that
measured acceptance already passes or that BO dominates the baselines. It adds
no backend, public API, or Streamlit capability.

v3.3.1 prepares schema-v2 `mixed` and `constrained_mixed` routes on
`mixed_quadratic`, plus `pending_noisy` on noisy Branin (`noise_std: 1.0`).
Local acceptance retained 40 complete and five failed standard trials;
production capability statuses below
are unchanged. v3.3.2 adds deterministic coupled two-objective Branin-Currin
and continuous-fidelity Augmented Branin benchmark routes, using qLogEHVI and
qMFKG respectively. Hypervolume is not exact hypervolume regret; target-only
baselines at fixed evaluation counts are not equal-cost comparisons; projected
target scores are oracle diagnostics, not verified outcomes. No constrained
optimizer fix is implied. The verified v3.3.3 full notebook baseline is recorded in
[Notebook Execution](NOTEBOOK_EXECUTION.md). v3.3.4 local performance acceptance
passed; advisory timing ratios do not change support statuses. Existing campaign support below is
not equivalent to benchmark coverage. Quality summaries use completed trials;
failed, timeout, interrupted, pending, and running trials remain visible.

## Operational Provenance

| Capability | Status | Notes |
| --- | --- | --- |
| New managed campaign initialization | supported | Creates canonical CSV plus schema-v2 manifest and refuses overwrite. Existing v1 campaigns remain supported. |
| Managed append/review/observation lineage | supported | Uses the existing same-machine log lock and atomic replacement boundary. |
| Existing campaign without manifest | supported | Legacy behavior; no silent adoption or fabricated history. |
| Legacy adoption and parent/child lineage | supported | Explicit preview/apply with reasons; unknown earlier history and inherited child data are recorded. |
| Manifest migration and config formatting acceptance | supported | Explicit v1-to-v2 migration; semantic changes cannot be accepted as formatting. |
| Signed or tamper-proof provenance | out of scope | Manifest integrity metadata is not authentication or authorization. |

## Core Campaign Capabilities

| Capability | Status | Notes |
| --- | --- | --- |
| Single-objective LogEI/qLogEI | supported | Standard BO Forge campaign path. |
| Single-objective qLogNEI | supported | Noisy expected improvement for single-objective, non-structured, non-fidelity, non-contextual, non-cost campaigns; accepted review rows become `X_pending`. |
| Single-objective model profiles | supported | `default`, `smooth`, `rough`, and `robust` profiles for configs with `bo.acquisition: log_ei` or `qlog_nei`. |
| Coupled multi-objective qLogEHVI | supported | Primary tested range is `2 <= m <= 4`. |
| Coupled multi-objective qLogNEHVI | supported | Noisy/pending-aware coupled MOBO for `2 <= m <= 4`; accepted review rows become `X_pending`. |
| Review metadata | supported | Works for single-objective and coupled multi-objective campaigns. |
| Replicate metadata | supported | Includes group-mean summaries and replicate-derived `train_Yvar` where available. |
| Single-objective active replicate repeats | supported | `uncertain_best` is single-objective only. |
| Multi-objective active replicate repeats | rejected | Multi-objective replicate configs default to `new_only`; active repeats are deferred. |
| Deterministic `cost:` ranking | supported | Single-objective and coupled multi-objective deterministic cost workflows are supported. |
| Structured stages | supported | Explicit stage selection, validation, summaries, diagnostics, CLI, and Streamlit workflow. |
| Single-objective multi-fidelity qMFKG | supported | One continuous fidelity variable, optional ordered numeric levels, `1 <= batch_size <= 4`, optional optimizer iteration/timeout limits, no new CSV columns. |
| Single-objective contextual LogEI/qLogEI | supported | Context variables are fixed at suggestion time and remain normal CSV variables. |

## Combination Matrix

| Combination | Status | Notes |
| --- | --- | --- |
| Multi-objective + review | supported | Coupled objectives are observed together. |
| Multi-objective + replicates | supported | Pareto/hypervolume use replicate group means. |
| Multi-objective + deterministic cost | supported | Uses deterministic cost-aware qLogEHVI batch utility. |
| Multi-objective + review + replicates + cost | supported | Backend/session/CLI support through v1.1.x semantics. |
| Structured + review | supported | Stage-aware rows and review metadata can coexist. |
| Structured + replicates | supported | Stage summaries use replicate group means where needed. |
| Structured + cost | deferred | Cost-aware structured workflows are not implemented. |
| Structured + contextual | deferred | No contextual structured-stage suggestion path yet. |
| Structured + multi-fidelity | deferred | No staged qMFKG or fidelity-by-stage workflow yet. |
| Contextual + review | supported | Single-objective contextual LogEI campaigns may use review metadata. |
| Contextual + deterministic cost | supported | Deterministic cost is evaluated on the full candidate, including fixed context values, with campaign-global budget accounting. |
| Contextual + review + deterministic cost | supported | Supported for single-objective contextual `bo.acquisition: log_ei` campaigns. |
| Contextual + replicates | supported | Single-objective LogEI fits group means across contexts; active repeats only target groups matching the requested context. |
| Contextual + review + deterministic cost + replicates | supported | Uses the same row-level review and campaign-global budget semantics with context-matched active repeats. |
| Contextual + multi-objective | deferred | No contextual qLogEHVI path yet. |
| Contextual + multi-fidelity | deferred | No contextual qMFKG path yet. |
| qLogNEI + deterministic cost | rejected | Cost-aware qLogNEI ranking is deferred. |
| qLogNEI + contextual | rejected | Contextual qLogNEI is deferred. |
| qLogNEI + structured stages | rejected | Stage-aware qLogNEI is deferred. |
| qLogNEI + multi-fidelity | rejected | No noisy qMFKG path is implemented. |
| qLogNEI + multi-objective | rejected | Use `bo.acquisition: qlog_nehvi` for supported coupled noisy multi-objective campaigns. |
| qLogNEHVI + deterministic cost | rejected | Cost-aware qLogNEHVI ranking is deferred. |
| qLogNEHVI + replicates | rejected | Replicate-aware noisy MOBO is deferred. |
| qLogNEHVI + structured stages | rejected | Stage-aware noisy MOBO is deferred. |
| qLogNEHVI + contextual | rejected | Contextual noisy MOBO is deferred. |
| qLogNEHVI + multi-fidelity | rejected | No noisy multi-fidelity multi-objective path exists. |
| qLogNEI + replicate active repeats | rejected | Use `replicates.suggestion_policy: new_only` for replicate-derived variance. |
| Multi-fidelity + review | supported | Conservative single-objective qMFKG can use review metadata. |
| Multi-fidelity + cost | rejected | qMFKG fidelity cost is separate from BO Forge `cost:`. |
| Multi-fidelity + replicates | rejected | Replicate-aware qMFKG is not implemented. |
| Multi-fidelity + multi-objective | rejected | qMFKG support is single-objective only. |
| Model-profile comparison diagnostics | supported | Read-only comparison of `default`, `smooth`, `rough`, and `robust` on current single-objective fitting rows; existing columns retained plus `evaluation_scope=in_sample`; not held-out evidence or automatic model selection. |
| Non-default model profile + multi-objective | rejected | Non-default profiles require supported single-objective configs with `bo.acquisition: log_ei` or `qlog_nei`. |
| Non-default model profile + multi-fidelity | rejected | qMFKG keeps its existing multi-fidelity GP path. |
| Non-default model profile + structured stages | rejected | Stage-specific model-profile support is deferred. |

## Predictive Diagnostics

| Capability | Status | Notes |
| --- | --- | --- |
| Explicit held-out evaluation | read-only/reporting only | `model_predictive_evaluation` and matching session method; Python, CLI `model-evaluate`, and opt-in Streamlit Analyze controls. |
| Standard single-objective evaluation | supported | 5..200 observed rows, 2..5 folds, at least two training rows per fold, and no duplicate designs. |
| Evaluation with context, replicates, stages, fidelity, or multi-objective data | rejected | Existing BO support for these combinations does not extend this evaluator. |
| Prediction uncertainty | supported | Predictive variance includes observation noise in original objective units squared; means and standard deviations retain original units. |
| Result inspection and export | read-only/reporting only | `PredictiveEvaluationResult`: summary, predictions, fold_outcomes, metadata; explicit export and prediction/residual plots. |
| Fit metadata ownership | supported | `model_summary(config, df, *, metadata=None)` reads no ambient fit history; sessions own their metadata. |
| Automatic evaluation or model selection | out of scope | No load/rerun/report-triggered evaluation or automatic profile changes; small-sample metrics are not calibration proof. |
| Predictive-evaluation HTTP endpoint | deferred | No new experimental FastAPI endpoint is part of this foundation. |

## Interface Coverage

| Interface | Status | Notes |
| --- | --- | --- |
| `CampaignSession` | supported | Primary Python workflow wrapper. |
| `bo-forge` CLI | supported | Wraps backend/session behavior; mutating actions remain explicit. |
| Example notebooks | supported | Teaching wrappers; committed notebooks stay output-free. |
| Streamlit workbench | supported | Local wrapper around `CampaignSession` and app service. |
| Internal app service layer | supported internally | Not documented as stable public API. |
| Experimental FastAPI probe | supported experimentally | Optional, local/trusted-network only, no built-in auth; non-loopback launch requires acknowledgement and may disable compatibility append/docs. |
| Production API/auth/database | deferred | No production SaaS backend, built-in auth system, or database store is currently supported. |

## Safety Boundaries

- CSV logs remain the source of truth.
- Suggestion generation remains non-mutating unless append is explicit.
- Mutating session, CLI, app, and API actions validate before writing.
- Staged suggestions retain fingerprint checks.
- The API probe remains unauthenticated and should be used only with trusted
  clients on localhost, trusted LAN, VPN, or SSH tunnel.
