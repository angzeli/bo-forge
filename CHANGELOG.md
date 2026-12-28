# 📝 BO Forge Changelog

## Unreleased

- Install instructions use `pip install bo-forge` from PyPI instead of a GitHub tag.

## v3.5.0 - Corrections, Withdrawals, And Results Import

- Add `bo-forge correct-observation` and `CampaignSession.correct_observation()`, which
  replace a wrongly recorded result or cost on an observed row. The provenance ledger
  keeps the old value, the new value, and a required reason. CSV columns are unchanged.
  Campaigns need a schema-v2 manifest, and BO Forge v3.4.4 and earlier refuse to load a
  campaign after its first correction.
- Add `bo-forge withdraw` and `CampaignSession.withdraw_suggestion()`, which close a
  suggested run that failed or will not happen. The row stays in the log with the new
  `status=withdrawn`, is left out of the model, and stops blocking new suggestions; its
  design is not suggested again. An optional actual cost counts against the budget. BO
  Forge v3.4.4 and earlier refuse a log that contains a withdrawn row.
- Add `bo-forge import-results` and `CampaignSession.import_results()`, which fill in
  suggested rows by `row_id` and add other rows of a CSV as past experiments. The default
  is a preview, and an import writes every row or none. BO Forge v3.4.4 and earlier
  refuse to load a managed campaign after its first import.
- Correct `docs/CSV_SCHEMA.md`, which said a log can be resumed after manual edits; that
  holds only for campaigns without a provenance manifest.
- Pushing a release tag now also uploads the wheel and sdist that the tag gate verified
  to PyPI.

## v3.4.4 - Constraint Feasibility, Atomic Exports, And Starter Config

### Constrained suggestions

- Fix model-based LogEI/qLogEI and qLogNEI suggestions failing when a constraint
  excludes the unconstrained acquisition optimum. The optimizer does not see
  constraints, so every reseeded retry could be rejected. After the retries,
  BO Forge now greedily selects from a bounded Sobol pool of candidates that pass
  the constraint, duplicate, and distance checks, scoring each batch slot jointly
  with the slots already chosen. Multi-objective qLogEHVI/qLogNEHVI use the same
  shared fallback in place of their random-batch versions.
- Give candidate-exhaustion errors a CLI hint about constraints and
  `bo.min_normalized_distance` instead of the generic pending-suggestions hint.
- Replicate campaigns whose exploration fill was previously exhausted can now
  return a full batch instead of only the repeat rows.

### Starter config

- Add `bo-forge init-config --config PATH`, which writes a commented starter
  campaign YAML (single objective; continuous, integer, and categorical variables)
  and refuses to overwrite an existing file. A `pip` install does not include the
  repository's `configs/` examples, so installed users previously had nothing to
  start from. The parser baseline fixture is renamed to
  `tests/fixtures/cli_parser_v344.json`; its only change is the added command.

### Atomic artifact exports

- Publish staged-suggestion CSVs from the app service and Streamlit, and campaign
  reports from `CampaignSession.export_report()`, through a sibling temporary file
  and an atomic replace, matching the CLI's `suggest --output`. A failed write no
  longer truncates an earlier complete artifact; existing permission bits and
  symlinked destinations are kept. Overwrite semantics are unchanged.

### Python 3.14

- Support and CI-test CPython 3.14 on Linux alongside 3.11 and 3.12, with a
  hashed `requirements/constraints-py314-linux-x86_64.txt` (same pins as 3.12).
  Python 3.13 is allowed by `requires-python` but not tested.
- Reject export destinations that are symlink loops on Python 3.13+, where
  `Path.resolve()` no longer raises; previously the export replaced the link.
- Compare CLI help snapshots without the usage-line wrapping that changed in
  Python 3.14 argparse.

### Campaign log write hardening

- Create the shared log-lock directory with mode `0o700` and refuse symlinks or
  directories owned by another account; require `filelock>=3.20.1`.
- Write the shortest round-trip float text and read logs with round-trip parsing,
  so rewrites no longer churn or perturb untouched numeric cells. Existing
  provenance hashes stay valid.
- `fsync` the legacy writer's temporary file, and best effort the parent
  directory after atomic renames in both write paths. A failure while preparing
  the temporary file now removes it and raises `LogWriteError`.
- Raise the typed unavailable error from `rename_directory_exclusive` on Windows
  and on a libc without `renameat2`.

### CI

- Move GitHub Actions to their Node 24 majors and the macOS filesystem job to
  `macos-15`.

### Maintenance

- Share one restricted expression parser, validator, and evaluator between
  constraints and cost models (`bo_forge/_expressions.py`), replacing two copies.
  Accepted syntax and every error message are unchanged. Parsed expressions are
  cached, so constraints are no longer re-parsed for each row and candidate.
- Fix Streamlit fallback staged bundles for provenance-managed campaigns, which
  omitted the manifest fingerprint and were reported stale immediately. The app
  helpers now reuse the service-layer bundle, fingerprint, and export functions.
- Write macOS launchers that run `python -m bo_forge_app` with the interpreter
  that created them, instead of whichever `bo-forge-app` is first on `PATH`.
- Raise dependency floors to versions that install and import together:
  `gpytorch>=1.15.1`, `pyyaml>=6.0.1` (6.0 does not build on Python 3.12+), and
  `starlette>=0.46` for the app and dev extras (Streamlit 1.57 needs it).
- Define the optimization retry limits and messages once instead of in seven
  modules, and normalize blank lines between top-level definitions.

No public API, CLI, JSON, or YAML/CSV schema changes.

## v3.4.3 - Supported Public Python Typing

Status: released and tagged at `010908f3`; local installed typing and runtime
acceptance passed on macOS/Python 3.12, and required Python 3.11/3.12 CI passed
on that commit.

- Define the supported typing surface as top-level `bo_forge.__all__`, public
  config dataclasses, `CampaignSession` methods, exception attributes,
  `FitMetadata`, and `PredictiveEvaluationResult`, including equivalent public
  names imported through compatibility modules.
- Prepare type-only imports alongside lazy runtime exports and `py.typed`
  discovery without promising strict checking of every internal module.
  DataFrames remain DataFrames, not statically typed column schemas; deliberate
  public `Any` boundaries cover heterogeneous metadata, pandas row values, and
  plotting kwargs. Preserve `evaluate_cost()` support for pandas `Series` inputs
  in the public typing contract, including mixed-value DataFrame rows.
- Require mypy with `tests/typing_contract/mypy.ini`, positive and negative
  consumer fixtures, and `tests/_typing_install_probe.py` against installed
  wheel/sdist artifacts outside the checkout. Use versions pinned in
  `requirements/constraints-*.txt`; acceptance results must be recorded separately.
- Resolve the release probe's `uv` from its prepared Python environment before
  PATH, retaining CI-provided tools and reporting a clear missing-tool error.
- Require corresponding fixtures for public API changes and compatibility
  review for narrowed argument types or changed return meaning.
- No runtime behavior, BO algorithms, campaign combinations, YAML/CSV schemas,
  CLI contracts, or HTTP/Streamlit workflows change. The v3.4.x line remains
  active; v3.4.4 API product-boundary work is deferred. No full notebook or
  performance campaign rerun is required for this typing-only patch.

## v3.4.2 - CLI Decomposition And Compatibility Hardening

- Separate internal CLI ownership into inspection/report, campaign creation and
  mutation, and environment/plot commands. Keep public parser and entrypoint
  signatures unchanged, with shared lazy session loading and CLI error helpers.
- Remove predictive evaluation's import back into the public CLI entrypoint.
  Preserve provenance command ownership, JSON serialization, dispatch, registration
  order, text output, error precedence, and explicit export/append sequencing.
- Freeze v3.4.1 parser/help contracts and extend installed entrypoint and temporary
  mutation probes, including command dispatch and provenance lifecycle selectors.
  Internal helpers are not a public compatibility promise.
- Publish suggestion CSV exports atomically so failed writes preserve existing
  artifacts and prevent append. Handle unsupported plot formats without masking
  unrelated programming errors; preserve successful export/append ordering.
- No BO behavior, supported combination, YAML/CSV schema, HTTP contract, dependency,
  or UI workflow changes. API stage storage, session internals, and validation
  decomposition remain outside this CLI maintenance patch.

## v3.4.1 - Structured Suggestion Dry-Runs

- Adds `suggest --format {text,json}` using the existing schema-v1 envelope,
  table serializer, error codes, and exit conventions. The separate 16-command
  inspection interface remains unchanged.
- JSON previews generate once, preserve returned columns and short initial-design
  batches, and keep progress/warnings on stderr. They do not reserve candidates
  or constitute appendable staged bundles.
- Rejects JSON with `--append` or `--output` before loading, fitting, or writing.
  Text-mode export and explicit append, including their combination, are unchanged.
- Adds schema/golden, campaign-route, provenance/no-write, parser, text-compatibility,
  and installed module/console initial-design and model-based preview checks.
- Handles empty CSV and invalid UTF-8 input as existing config/log errors rather
  than uncaught parser exceptions. Managed config conflicts remain fail-closed.
- Locks the initial-preview golden to real generated rows, including empty-string
  fields, and runs JSON previews in clean wheel/sdist CI and release-gate installs.
- No BO algorithms, campaign schemas, dependencies, notebooks, public Python APIs,
  Streamlit workflows, or HTTP endpoints change.

## v3.4.0 - Versioned CLI JSON And Inspection Contracts

- Add opt-in `--format {text,json}` to 16 existing read-only inspection commands,
  with a schema-v1 envelope, typed table records, and structured operational and
  argument errors. Text remains the default; exit codes and BO behavior are unchanged.
- Keep stdout to one complete JSON object; route backend chatter and diagnostics
  to stderr. Preserve provenance inspection tables on managed-state conflicts
  without repairing campaign files. Model comparisons remain in-sample diagnostics.
- Publish the schema and golden fixtures in the sdist, with installed-entrypoint,
  optional-import, capability, parser, serialization, and no-mutation checks.
  Declare already-locked `jsonschema` as a development-only dependency.
- Suggestions, mutations, predictive evaluation, reports, doctor, and launchers
  do not accept JSON format flags. v3.4.1 will reuse this envelope for dry runs.
  No YAML/CSV, model, acquisition, public Python API, or HTTP contract changes.
- Local readiness must pass before commit; exact-commit CI, push, tagging, and
  publication remain separate gates. The performance campaign is not repeated.

## v3.3.4 - Stable Performance Evidence

Status: implementation complete for v3.3.4 and the v3.3.x series. Local performance
acceptance passed, with 156/156 processes complete and 13/13 valid case pairs;
the full notebook baseline is verified at 20/20. The local release gate must pass
before commit; exact-commit CI remains pending.

- Defines a same-host comparison of baseline commit `6c0d57db` and candidate
  sdists: 13 cases x 2 versions x 6 fresh-process samples = 156 processes,
  with a 600-second per-process deadline and 90-minute overall harness budget.
- Adds a manual-only Ubuntu 24.04 / Python 3.12 performance workflow, capped at
  120 minutes, using the existing hashed development constraints. Build the
  baseline in an isolated detached worktree and compare both archives on one host.
- Requires isolated non-editable environments; preparation is excluded from
  sample timings. Runtime ratios are advisory, not machine-independent CI gates
  or scientific-quality claims. Available evidence is always uploaded for 14 days.
- Records the verified 20/20 full-notebook v3.3.3 baseline separately from the
  current candidate: archive
  `466a48c15347e5d8c4d2635afddbeb85acf53c693bd26dc856e47aa6b0fc9f40`,
  retained under `reports/notebooks/v3.3.3/seed-baseline-fix/`.
- Preserves historical timings as noncomparable evidence. No dependency upgrades,
  support-status changes, optimizer changes, or full-performance PR runs are added.

Measured medians, IQRs, environment/archive identities, and advisory ratios are
recorded in `docs/PERFORMANCE_BENCHMARKS.md`. The evaluated candidate archive
predates report-validation and interruption-checkpoint fixes plus closeout docs.
The measurement worker, workloads, and production code are unchanged; the original
samples are preserved and the regenerated report validates the same evidence.
The result is archive-bound, not exact-commit CI. Push, tagging, and publication
remain separate gates.

## v3.3.3 - Source-Archive Notebook Execution Assurance

- Add source-only `notebook_assurance` execution and aggregation commands, kept
  in the sdist and excluded from the runtime wheel.
- Schedule one unchanged notebook per CI job, with `fail-fast: false`, at most
  two concurrent jobs, and a 90-minute job timeout. The PR subset is
  01, 04, 08, 12, 14, 18, 20, 22, 23, and 24; manual and exact-tag gates cover
  all 20 notebooks.
- Reuse the one built sdist across each matrix and its aggregate, binding
  evidence to its SHA-256 and rejecting missing jobs rather than treating
  available successes as complete-profile acceptance.
- Preserve committed output-free notebooks and historical benchmark evidence.
  Documentation and workflow preparation do not establish execution acceptance;
  results must be inspected before execution approval. Publication still needs
  exact-commit CI and separate authorization.
- Correct notebook 04's initialization example so seed copying does not
  invalidate a newly created provenance manifest. Remove notebook 14's unused
  15-row constant and verify its actual six observations across two stages.
- Correct notebook 20's review calls to use the public `accept` decision rather
  than the stored `accepted` status, with tests executing both tutorial calls.
- Correct notebook 17's synthetic working baseline to evaluate the original seed
  designs with its unchanged simulator before fitting. Preserve the committed
  seed CSV, config, 15-observation target, and optimizer safeguards.
- Checkpoint completed cells, capture notebook 23/24 exports before cleanup,
  and enforce cell and whole-notebook deadlines with owned-process cleanup.
- Continue verified descendant cleanup after process-inspection failures and
  retain aggregation failures with actionable CLI evidence and retry messages.
- Reject truncated figure artifacts and incorrect contextual tutorial sequences
  rather than accepting image headers or observation counts alone.

## v3.3.2 - Multi-Objective And Multi-Fidelity Benchmark Evidence

- Add source-only schema-v3 deterministic Branin-Currin/qLogEHVI and continuous
  Augmented Branin/qMFKG routes, with matched Sobol initialization and random/Sobol baselines.
- Record ordered coupled objective vectors, Pareto membership, and user-space
  hypervolume; keep target-observed regret separate from target-projected oracle diagnostics.
- Record normalized affine modeled cost and oracle computation time separately;
  fixed-count endpoints do not imply equal-cost comparison or recommendation quality.
- Extend schedule binding, partial-evidence validation, failure denominators,
  objective-free report regeneration, numerical CI smokes, and package boundaries.
- Preserve schema-v1/v2 evidence, seed derivations, timing semantics, and all five
  historical constrained-BO failures. No production optimizer, campaign schema,
  public API, application workflow, or dependency change.
- Add opt-in notebook instructions without changing its default workload.
  Local acceptance completed 30/30 standard trials (600 evaluations) and 6/6
  new smoke trials. qMFKG made no target observations after initialization and
  had worse observed-target quality at lower modeled cost; this outcome and
  its separate oracle diagnostics are retained in `docs/BENCHMARKS.md`.

## v3.3.1 - Benchmark Integrity And Workflow Routes

Status: prepared; local route acceptance recorded with five disclosed constrained-BO failures.
Exact-commit CI and
publication authorization remain separate gates.

- Binds reported evidence to the scheduled campaign configuration, acquisition,
  model profile, optimizer settings, source labels, seed mapping, and
  `inputs.json`, rather than only checking agreement within an artifact bundle.
- Preserves active-trial monotonic elapsed time through cancellation and worker
  shutdown. Missing historical timing remains unknown, not measured zero;
  reports distinguish known-duration subtotals from unknown timing counts.
- Adds schema-v2 `mixed` and `constrained_mixed` routes on `mixed_quadratic`
  with `log_ei`, and `pending_noisy` on noisy Branin (`noise_std: 1.0`) with
  `qlog_nei` and delayed observations through `X_pending`. Schema-v1 specs and
  historical v3.3.0 evidence remain supported and separate.
- Adds six route smoke/standard specifications. Across the three routes, smoke
  plans 9 trials/54 evaluations; standard plans 45 trials/1,080 evaluations.
  Local smoke completed 9/9; standard retained 40 complete and five failed trials
  (1,003 evaluations). Constrained BO exhausted existing feasibility retries;
  partial evidence remains visible and no favorable reruns replace failures.
- Numerical CI retains the original smoke and adds the three route smokes,
  with evidence uploaded even after failure. The sdist includes all specs;
  benchmark tooling remains outside the runtime wheel.
- Notebook #24 keeps its six-trial smoke computational cells and output-free
  state, adding only Markdown route instructions. BO algorithms, campaign
  schemas, public APIs, Streamlit, and production capability statuses are unchanged.
- Multi-objective/multi-fidelity benchmarks, full notebook execution, and
  performance closeout remain v3.3.2, v3.3.3, and v3.3.4 work respectively.

## v3.3.0 - Closed-Loop Benchmark Harness

Status: prepared; local standard acceptance recorded, exact-commit CI still required.
Publication requires separate authorization.

- Adds a source-only `python -m benchmarks` runner and read-only report command
  for continuous single-objective Branin, Hartmann3, and Hartmann6 campaigns.
  BO, random, and Sobol strategies share paired seed/problem/mode comparisons;
  noisy observations remain distinct from latent objective values.
- Defines schema-version-1 smoke and standard specifications: six smoke trials
  with four initial and six total evaluations, or 90 standard trials over five
  seeds with 24 total evaluations. Trials run sequentially with a 600-second
  per-trial timeout; the smoke requires only four BO suggestion calls.
- Retains planned trial IDs, specification snapshots, campaign provenance,
  partial traces, worker logs, and complete/failed/timeout/interrupted outcomes.
  Automatically generated reports disclose failures and condition quality
  summaries on completed trials; report regeneration does not fit or evaluate.
- Handles scheduler SIGTERM and damaged worker metadata without abandoning
  terminal accounting; report validation rejects incoherent completed campaign
  evidence and conflicting trace identities. Partial evidence warnings, actual
  seed counts, distinguishable seed curves, and retained CI smoke artifacts make
  failures inspectable without retries, recovery, or source-file mutation.
- Includes benchmark Python sources and YAML specs in the sdist, excludes them
  from the runtime wheel, and adds a numerical-CI smoke and output-free temporary
  workspace notebook. No new campaign fixtures, dependencies, BO algorithms,
  public APIs, or Streamlit features are introduced.
- Leaves mixed/constrained/pending routes, multi-objective/multi-fidelity
  evidence, full notebook execution, and performance closeout to later v3.3.x
  patches. Local standard acceptance completed 90/90 trials and 2,160 evaluations;
  the benchmark guide records the environment, measurements, and interpretation
  limits. This is not a general optimizer-superiority or fixed-runner speed claim.

## v3.2.3 - Synthetic Acceptance And Series Closeout

Status: v3.2.x implementation and diagnostic acceptance complete; publication
still requires exact-commit CI and separate authorization. Diagnostic correctness
does not establish universal learned-model calibration or future BO performance.

- Adds test-only matched, too-narrow, too-wide, and biased Gaussian predictions
  over 200 unique designs using deterministic midpoint normal quantiles.
  Independent standard-library arithmetic verifies original-unit predictions,
  pooled metrics, uncertainty, directions, profile ordering, and held-out membership.
- Adds complete/incomplete acceptance across session, service, CLI, Streamlit,
  stored-result plots, and exports, preserving missing metrics and failure evidence.
- Extends external wheel/sdist probes to evaluate five observations with one
  profile and two folds before export; existing no-overwrite and source guards remain.
- Adds fast acceptance coverage to macOS CI and explicitly includes the bounded
  real predictive-GP test alongside qMFKG in numerical CI. No fitted model is
  required to produce a prescribed score or exactly 95% coverage.
- Preserves notebook 23's computational cells, IDs, data, six-fit workload, and
  output-free state; documents analytical versus fitted-model evidence limits.
- Fixes plot exports following aliases into campaign files and predictive
  directory exports occupying reserved legacy manifest paths. Campaign-aware
  exports protect source files and archives; rejected exports retain results for retry.
- Closes v3.2.x without changing BO algorithms, predictive numerics, public
  interfaces, result columns, campaign formats, dependencies, or supported scope.
  Empirical calibration and closed-loop workflow benchmarking remain separate;
  the broader benchmark is assigned to v3.3.x.

## v3.2.2 - Predictive Interpretation And Calibration Guidance

Status: prepared interpretation guidance; publication requires exact-commit CI
and separate authorization. v3.2.x remains active; synthetic acceptance and
series closeout remain assigned to v3.2.3. Calibration is not established by
this documentation patch.

- Adds a practical reading sequence, metric comparison limits, uncertainty
  patterns, and a manual predeclared split-sensitivity protocol to the existing
  guide, grounded in primary scoring-rule and model-selection literature.
- Extends notebook 23 with hand-worked uncertainty examples, small-sample
  coverage caution, and a reporting checklist. Its computation cells, IDs,
  data, seed, profiles, three folds, six fits, and export operations are unchanged.
- Adds a collapsed static Streamlit interpretation reference below the existing
  incomplete-result and warning notices, without new evaluation or state actions.
- Tests worked arithmetic, NLPD unit rescaling, notebook preservation, links,
  and result retention for complete and incomplete Streamlit results.
- Fixes inherited suggestion/report export collisions with campaign sources,
  including path aliases, manifests, and referenced archives. CLI and app
  exports fail before destructive writes; ordinary artifact exports remain compatible.
- Makes interpretation-test fixture paths independent of the working directory.
- Preserves the v3.2.1 evaluator, numerical behavior, bounds, public contracts,
  CLI output, atomic exports, provenance guards, dependencies, and campaign scope.

## v3.2.1 - Predictive Diagnostics Hardening

Status: prepared hardening patch; publication requires exact-commit CI and
separate authorization. v3.2.x remains active.

- Publishes the four predictive-evaluation exports from a temporary sibling
  directory with atomic no-overwrite publication, reusing the provenance-fork
  primitive while preserving fork behavior and errors. Failed exports can retry
  from the retained result without a partial final bundle.
- Appends summary `fit_message`, retains fold failures and captured warnings,
  and uses scaled reductions to avoid unnecessary overflow on finite inputs.
  Unrepresentable metrics remain missing rather than clipped or fabricated.
- Evaluates isolated config/data snapshots and checks file-loaded session
  config/log/manifest identities before and after evaluation, including legacy
  campaigns. Changed sources raise `LogConflictError` without export.
- Makes incomplete/warning notices and export retry available in Streamlit;
  CLI exit status remains nonzero for incomplete evaluations or export failures.
- Computes interval coverage and width independently of rounded endpoints,
  preserves valid long export-directory names, and points CLI failure guidance
  to both summary and fold outcomes.
- Adds export-failure, concurrent-publication, snapshot, metadata-isolation,
  and adapter regressions to the existing Linux/macOS acceptance paths.
- Changes no BO algorithm, fitting RNG or retry behavior, dependency, supported
  campaign combination, evaluation bounds, YAML/CSV schema, or notebook.

## v3.2.0 - Predictive Diagnostics Foundation

Status: prepared foundation; publication requires exact-commit CI and separate
authorization. The v3.2.x hardening, interpretation, and acceptance work remains
allocated to v3.2.1, v3.2.2, and v3.2.3 respectively.

- Retains model-comparison columns and appends `evaluation_scope=in_sample`;
  training RMSE/MAE and posterior plots are not held-out predictive evidence.
- Makes fit metadata explicit: `model_summary(config, df, *, metadata=None)`
  reads no ambient fit history, while `CampaignSession` owns its fit metadata;
  the top-level `FitMetadata` export is a frozen record.
- Adds opt-in `model_predictive_evaluation(config, df, profiles=None, *, folds=5,
  seed=0)` and the matching session method, returning `PredictiveEvaluationResult`
  with `summary`, `predictions`, `fold_outcomes`, and `metadata`.
- Adds explicit result export, prediction and residual plots, and
  `bo-forge model-evaluate` with repeatable `--profile`, `--folds`, `--seed`, and
  `--output-dir`; Streamlit exposes evaluation only on explicit request.
- Bounds evaluation to standard single-objective campaigns, 5..200 observed rows,
  2..5 folds, and at least two training rows per fold. Context, replicates, stages,
  fidelity, multi-objective campaigns, and duplicate designs are rejected.
- Uses noise-inclusive predictive variance in original objective units squared.
  Failed folds remain visible; small-data diagnostics do not establish calibration
  or justify automatic model selection.
- Adds an output-free, temporary-directory tutorial using 20 synthetic rows,
  profiles `default` and `smooth`, and three folds, without a campaign fixture.
- Changes no dependency requirements or constraints, YAML/CSV schema, suggestion
  algorithm, automatic execution policy, or configured model selection.

## v3.1.3 - Provenance Acceptance And Beginner Setup

- Closes v3.1.x with lifecycle acceptance for legacy, v1, initialized v2, adopted,
  migrated, and forked campaigns, including recovery and portable captured lineage.
- Marks implementation complete, not publication-approved; release publication
  requires passing CI on the exact commit and separate authorization.
- Adds `START_HERE.md` for downloading the source and opening the local Streamlit
  interface in an isolated environment; includes it in the sdist, not the wheel.
- Extends macOS provenance filesystem/process coverage and external artifact
  lifecycle checks; corrects the app tutorial to include the provenance manifest.
- Includes shared Python test helpers in source distributions so provenance
  acceptance can run from extracted archives; runtime wheel boundaries stay unchanged.
- Fixes initialization rollback ownership so a later committed writer is preserved,
  rejects malformed event field types with structured errors, and aligns recovery
  guidance with explicit adoption, migration, and formatting acceptance.
- Adds a compatibility fixture emitted by the original v3.1.0 writer and checks
  its ordinary mutations and explicit migration from extracted source distributions.
- Preserves BO capabilities, public interfaces, YAML/CSV formats, provenance
  schemas, optional dependencies, and explicit mutation/recovery semantics.

## v3.1.2 - Explicit Campaign Adoption, Migration, And Lineage

- Adds preview-first adoption, v1-to-v2 migration, formatting-only config acceptance,
  and linked child campaigns across Python, CLI, Streamlit, and the experimental API.
- Records unknown legacy history and inherited child baselines without fabricating
  observation events; preserves exact prior manifests and config snapshots in archives.
- Newly initialized campaigns use schema v2. Existing v1 campaigns remain supported
  without silent upgrades; manifest identity changes invalidate loaded and staged state.
- Preserves BO behavior, supported combinations, YAML keys, and canonical CSV columns.

## v3.1.1 - Fail-Closed Provenance Resume

This release makes managed-campaign resume decisions explicit while preserving
legacy loading by default and keeping schema-v1 manifests unchanged.

- Adds `compatible` and `required` provenance policies to
  `CampaignSession.from_files()` and propagates managed-only loading through
  the CLI, Streamlit, application service, and experimental API.
- Adds stable resume statuses, mismatch reason codes, recovery guidance,
  semantic-config comparison, and informational environment-drift fields to
  provenance summaries.
- Adds public `ProvenanceRecoveryRequired` and explicit
  `recover_provenance()` / `bo-forge provenance-recover` workflows.
- Blocks ordinary load, reload, suggestion, reporting, and mutation while a
  recoverable transaction is pending instead of repairing it implicitly on a
  later write.
- Adds root-bounded API recovery and Streamlit confirmation while preserving
  config and CSV bytes during recovery.
- Adds no BO capability, manifest schema, YAML key, CSV column, notebook,
  plot, authentication mechanism, or database.

## v3.1.0 - Durable Campaign Provenance Foundation

This release adds opt-in, versioned campaign provenance while preserving YAML
configuration and CSV logs as source data. Existing campaigns remain fully
legacy-compatible and are never adopted silently.

- Adds schema-v1 `<log>.manifest.json` sidecars with immutable campaign IDs,
  UTC timestamps, exact and semantic config hashes, log identity, optimization
  settings, and deduplicated environment snapshots.
- Adds append-only `initialize`, `append_suggestions`, `review_suggestion`, and
  `mark_observed` events with ordered row IDs and previous/resulting log hashes.
- Coordinates managed CSV and manifest mutation under the existing log lock,
  including rollback and deterministic interrupted-transaction recovery.
- Fails closed when a present manifest disagrees with current config or log bytes,
  preserves a recovery CSV if rollback cannot complete, and uses home-relative
  references instead of exposing author-home components across path roots.
- Adds `CampaignSession.initialize()`, public `provenance_summary()`,
  `ProvenanceError`, `bo-forge provenance`, report integration, Streamlit
  creation/display, and a root-bounded experimental API endpoint.
- Keeps legacy campaigns manifest-free and preserves their existing reports,
  mutation paths, numerical behavior, YAML keys, and CSV schemas.
- Documents the integrity and lineage boundary explicitly: manifests are not
  signatures, tamper-proof audit records, or authorization mechanisms.

## v3.0.2 - CI And Packaging Stabilization

This narrow stabilization patch aligns required CI and future tag-gate probes
with the existing optional API package contract. BO behavior, campaign formats,
public interfaces, and supported combinations remain unchanged.

- Uses the canonical `bo_forge_api.api:create_app` factory in installed-wheel
  probes without adding a package-root re-export.
- Tests core, Streamlit app-extra, FastAPI extra, and source-distribution
  installations independently outside the source checkout.
- Renames version-specific release-assurance tests and derives release identity
  from `pyproject.toml` where practical.
- Aligns package, CLI, API, README, changelog, roadmap, artifact, and release
  documentation identity at `3.0.2`.
- Adds no BO model, acquisition, YAML key, CSV column, API route, or UI change.

## v3.0.1 - CI-Backed Release Foundation

This release-assurance patch adds reproducible dependency constraints,
required multi-platform CI, exact-tag validation, release-path hygiene, and
clean external artifact probes without changing BO behavior or campaign data.

- Adds generated, hashed Python 3.11/3.12 constraints for Linux and macOS with
  a pinned resolver and documented regeneration commands.
- Adds required Linux full-suite, macOS filesystem/mutation, bounded numerical,
  and package-install CI jobs with least-privilege permissions and timeouts.
- Adds a validation-only future tag gate that verifies exact tag/version
  identity and retains private Actions artifacts without publishing a release.
- Adds contribution and security-reporting guidance and removes machine-local
  author paths from release-facing docs and notebooks.
- Replaces the old direct-dependency snapshot with generated constraint sets
  included in the source distribution.
- Changes package maturity metadata from Production/Stable to Beta until the
  expanded multi-platform release evidence is established.
- Adds no BO model, acquisition, YAML key, CSV column, API route, or workflow
  capability.

## v3.0.0 - Architecture And Scientific UX Reset

- Decomposes configuration, campaign persistence, optimization, diagnostics,
  Streamlit views, and API transport into focused internal ownership packages.
- Keeps the documented top-level Python API and legacy implementation modules
  importable through compatibility facades.
- Moves the non-HTTP workflow service to `bo_forge.application` and the
  optional FastAPI implementation to `bo_forge_api` while preserving existing
  app/API import paths and launcher commands.
- Reorganizes Streamlit into the task-oriented `Campaign`, `Run`, and `Analyze`
  areas with native Day/Night theme selection and URL persistence.
- Applies one scoped scientific plotting contract and a semantic BO color
  registry without changing plotted campaign values or output-path behavior.
- Adds architecture, behavior-freeze, UI, plotting, import-boundary, and
  package-boundary release gates.
- Preserves BO algorithms, numerical defaults, candidate ordering, YAML/CSV
  schemas, CLI syntax, API routes and payloads, stage lifecycle, locking, and
  supported campaign combinations.

## v2.5.3 - App And API Operational Closeout

This behavior-preserving closeout freezes and verifies the completed v2.5.x
app/API operational contracts without changing BO behavior, schemas, routes,
payloads, launcher flags, or supported campaign combinations.

- Adds a compact deployment-mode and network-acknowledgement behavior-freeze
  matrix for default, strict, loopback, wildcard, LAN-IP, and hostname cases.
- Locks structured recovery fields and status codes for stale, expired,
  consumed, discarded, busy, and conflicting operations.
- Strengthens no-mutation coverage for failed review and observation writes and
  confirms `/health` remains free of campaign loading and file fingerprinting.
- Restores prior CSV bytes when post-write validation fails and preserves an
  existing log's file mode during atomic replacement.
- Aligns API security, deployment, installation, public API, and release
  guidance with the completed trusted-network/no-auth boundary.
- Completes v2.5.x package and clean-install verification while retaining
  process-memory stages, same-machine locking, and compatibility bundle support.
- Adds no BO capability, config key, CSV column, command, endpoint, or notebook.

## v2.5.2 - Trusted Deployment Hardening

This operational security-boundary patch makes deliberate trusted-network
launches explicit without claiming production authentication or changing BO
behavior.

- Requires `--allow-network-access` before either packaged launcher binds to a
  wildcard or non-loopback host; loopback defaults remain unchanged.
- Adds API `--server-stages-only` mode to disable trusted-client carried-bundle
  append while preserving preferred server-managed stage append.
- Adds API `--no-docs` mode for disabling `/docs`, `/redoc`, and
  `/openapi.json` without affecting health or campaign endpoints.
- Adds cheap `/health` deployment metadata describing the no-auth,
  process-memory, single-worker trust boundary and enabled compatibility modes.
- Adds `docs/API_SECURITY.md` and aligns deployment guidance around localhost,
  SSH/VPN, trusted LAN, and externally authenticated TLS proxy use.
- Keeps BO behavior, YAML/CSV schemas, API payload defaults, stage lifecycle,
  locking semantics, and supported campaign combinations unchanged.

## v2.5.1 - Stage Lifecycle Diagnostics And Usability Polish

This operational follow-up makes process-local server stages easier to inspect
and recover without changing CSV writes, BO behavior, API mutation semantics,
or the trusted-network/no-auth boundary.

- Adds metadata-only `GET /campaign/stages` lifecycle listings with status
  filters, deterministic ordering, bounded results, and lazy stale/expiry
  transitions.
- Adds explicit `POST /campaign/stages/{stage_id}/renew` for active,
  file-valid stages; reads never renew stages automatically.
- Tracks transition timestamps, renewal counts, concise status reasons, and
  process-local lifecycle totals through centralized store transitions.
- Converts terminal tombstones to bounded metadata-only records that release
  suggestion, quality, bundle, fingerprint, and context-value payloads.
- Extends `/health` with remaining capacity, oldest active/appending ages,
  terminal status counts, and restart-reset lifecycle totals without hashing
  campaign files.
- Adds machine-readable `retryable` and `suggested_action` fields to structured
  API errors while preserving status codes, codes, messages, and validation
  details.
- Keeps existing stage retrieval/append/discard and client-carried compatibility
  append contracts operational.

## v2.5.0 - Server-Managed Staging And Concurrent Write Safety

This operational patch makes server-managed staging the preferred experimental
FastAPI workflow and coordinates same-machine CSV mutations without changing
BO models, acquisitions, configs, CSV schemas, or supported combinations.

- Adds bounded, thread-safe, in-memory API stages with opaque IDs, expiration,
  capacity limits, lifecycle tombstones, and exactly-once append claims.
- Keeps the existing client-carried staged-bundle append path as a
  fingerprint-checked trusted-client compatibility workflow and retires the
  corresponding server-held stage after a successful compatibility append.
- Binds dry-run results to the exact pre-optimization config/log snapshots and
  makes ambiguous write-then-error outcomes terminal instead of retryable.
- Adds canonical-path file locks around append, review, and observation reads,
  fingerprint checks, validation, atomic replacement, and post-write checks.
- Adds public `LogConflictError` and `LogBusyError` and stale-fingerprint
  support in low-level, session, service, API, and Streamlit mutation paths.
- Makes long-lived sessions reject externally changed logs and refresh their
  snapshot after successful writes or explicit reload.
- Adds API launcher controls for stage lifetime and active-stage capacity, plus
  additive active, appending, and reserved stage counts in `/health`.
- Documents that stages are process-local, disappear on restart, and do not
  provide authentication or multi-worker coordination.

## v2.4.3 - Multi-Fidelity Release Closeout

This closeout patch freezes the completed v2.4.x multi-fidelity contracts,
aligns the discrete qMFKG tutorial with the fidelity coverage and progress
diagnostics, and refreshes release/package checks. It adds no BO capability,
configuration key, CSV column, command, plot kind, endpoint, or supported
feature combination.

- Adds a compact continuous/discrete behavior-freeze matrix for initial and
  model-based qMFKG batches of one, two, and four.
- Locks canonical schemas, deterministic initial/model-based routes, batch
  metadata, and read-only summary/coverage/report behavior; the API regression
  suite separately verifies JSON-safe sparse coverage values.
- Adds an opt-in isolated dependency-resolution probe for core, app, API, and
  source-distribution release installs, including `pip check`.
- Updates notebook 22 to demonstrate `fidelity_summary()`,
  `fidelity_coverage()`, `plot_fidelity_diagnostics()`, and
  `plot_fidelity_progress()` in its existing batched 15-observation workflow.
- Marks v2.4.x complete while leaving broader fidelity combinations deferred.

## v2.4.2 - Multi-Fidelity Diagnostic Polish

This read-only diagnostics patch adds fidelity-level coverage and target-fidelity
progress views without changing qMFKG models, optimization, configs, CSV schemas,
suggestions, or supported campaign combinations.

- Adds public `fidelity_coverage(config, df)` and
  `CampaignSession.fidelity_coverage()` helpers.
- Adds `bo-forge fidelity-coverage` with deterministic continuous/discrete
  coverage rows, unique row membership, affine modeled costs, observed
  statistics, and active counts.
- Adds `CampaignSession.plot_fidelity_progress()` and
  `plot --kind fidelity-progress` for fidelity-by-iteration and direction-aware
  target-fidelity best-so-far progress.
- Includes Fidelity Coverage in reports, Streamlit Data/Reports, the app service,
  and the additive experimental API summary payload.
- Keeps the existing Fidelity Summary and Fidelity Diagnostics contracts unchanged.
- Adds no fidelity schema keys; it tightens validation so numerically ambiguous
  ordered levels and row values are rejected instead of being grouped twice.

## v2.4.1 - qMFKG Performance And Startup Hardening

This patch adds opt-in qMFKG runtime limits and removes unnecessary optimizer
imports from lightweight package and CLI operations. Existing configs keep the
v2.4.0 numerical behavior when the new settings are omitted.

- Adds optional `fidelity.optimizer_maxiter`, defaulting to `200`.
- Adds optional `fidelity.optimizer_timeout_seconds`, with no timeout by
  default.
- Uses one acquisition deadline across target-fidelity posterior-mean
  optimization and all candidate retries after model fitting.
- Passes the remaining timeout budget and configured iteration limit into the
  existing continuous and discrete BoTorch optimization routes.
- Keeps timeout failures non-mutating and reports a clear `SuggestionError`
  when no valid batch is available by the deadline; candidates returned after
  the shared deadline are rejected.
- Documents that BoTorch initial-condition generation and an in-flight
  optimizer call are cooperative rather than immediately cancellable, so a
  timeout error can return after the configured wall-clock limit.
- Lazily resolves heavy top-level public exports and session operations so
  version, help, validation, and fidelity-summary paths avoid Torch, BoTorch,
  GPyTorch, Matplotlib, Streamlit, and FastAPI imports.
- Adds Streamlit creation controls and Suggest-panel runtime settings without
  changing staged append or CSV safety behavior.

## v2.4.0 - Discrete And Batch Multi-Fidelity qMFKG

This release opens v2.4.x by extending the existing single-objective qMFKG
workflow without adding CSV columns or changing existing continuous-fidelity
configs.

- Adds optional ordered numeric `fidelity.levels` while keeping the fidelity
  variable continuous and user-facing in CSV logs.
- Maps Sobol/random initial fidelity coordinates into equal-width level bins.
- Supports qMFKG batches from one through four with shared batch acquisition
  values and row-specific posterior predictions.
- Uses joint one-shot optimization for continuous fidelity and BoTorch's
  conditioned greedy mixed fixed-feature optimization for discrete fidelity.
- Validates off-grid fidelity values before append or observation writes.
- Extends fidelity summaries and diagnostics with mode, configured levels, and
  exact per-level counts.
- Adds Streamlit creation and suggestion controls for continuous or ordered
  discrete fidelity and batch sizes up to four.
- Adds `configs/22_discrete_multi_fidelity_qmfkg.yaml`, its seed log, and an
  output-free tutorial notebook.

## v2.3.3 - Code Quality And Error-Handling Refactor

This patch closes v2.3.x with a behavior-preserving internal refactor. It adds
no BO capability, config key, CSV column, public method, command, endpoint, or
UI workflow.

- Decomposes suggestion dispatch, structural CSV validation, observation
  transitions, session next-action logic, and expression evaluation into
  focused private stages.
- Decomposes Streamlit campaign creation, Suggest, and Resolve workflows while
  preserving widget labels, keys, order, reruns, and staged-state contracts.
- Consolidates CLI, service, and Streamlit plot routing in an internal registry.
- Documents tensor shapes, double precision, model-space conventions,
  categorical encoding, and replicate-derived observation variance.
- Enables Ruff `C901` for production modules with a maximum complexity of 15.
- Derives built-distribution paths from project metadata in release tests.

## v2.3.2 - Contextual Replicate-Aware BO

This patch extends single-objective contextual LogEI campaigns with existing
replicate-aware model fitting and context-matched active repeat selection while
keeping config keys and canonical CSV columns unchanged.

- Allows contextual LogEI with replicates, review, deterministic cost, or all
  three sections together.
- Fits one group-mean row per replicate group across all contexts and passes
  replicate-derived `train_Yvar` when repeated observations provide variance.
- Restricts `uncertain_best` repeat candidates to groups matching every resolved
  context value after normal type normalization.
- Falls back to context-fixed exploration when no matching group is eligible and
  fills mixed repeat/exploration batches at one requested context.
- Adds `configs/21_contextual_replicate_logei.yaml` and
  `examples/21_contextual_replicate_campaign_log.csv`.
- Adds Streamlit contextual replicate creation controls without changing
  session, CLI, service, or API request shapes.

## v2.3.1 - Contextual Combination Workflow Hardening

This stabilization patch hardens the v2.3.0 contextual review and deterministic
cost workflow without changing BO behavior, configuration keys, or CSV schemas.

- Keeps staged contextual suggestions tied to their context values plus exact
  config, log, and suggestion-payload fingerprints.
- Adds combination-specific no-mutation coverage for changed budget state,
  invalid context values, invalid objective values, and invalid actual cost.
- Scopes Streamlit observation inputs to the loaded config/log identity so
  campaign switches cannot reuse values from another campaign.
- Shows active context values, remaining budget, staged cost, and review state
  more clearly in the Streamlit Suggest and Resolve panels.
- Expands CLI, service, API, and AppTest coverage for example `20` while keeping
  API endpoint shapes and backend public interfaces unchanged.

## v2.3.0 - Contextual Cost, Review, And Tutorial

This patch starts the v2.3 controlled-combinations line by allowing
single-objective contextual LogEI campaigns to combine with review metadata,
deterministic cost tracking, or both. It keeps CSV schemas unchanged and
preserves the v2.2.3 qLogNEI/qLogNEHVI behavior.

- Allows `context:` with `review.enabled: true`, deterministic `cost:`, or
  both for single-objective `bo.acquisition: log_ei` campaigns.
- Keeps contextual qLogNEI, contextual qLogNEHVI, contextual multi-objective,
  structured, multi-fidelity, and replicate-aware workflows rejected.
- Evaluates deterministic cost on the full candidate, including fixed context
  variables, and uses campaign-global budget accounting across contexts.
- Uses `source=cost_log_ei` for model-based contextual cost suggestions.
- Keeps duplicate detection based on the full design tuple, including context
  variables.
- Adds `configs/20_contextual_cost_review_logei.yaml`,
  `examples/20_contextual_cost_review_campaign_log.csv`, and
  `notebooks/20_contextual_cost_review_logei_campaign.ipynb`.
- Updates CLI, session, service, API, and Streamlit coverage for contextual
  review/cost workflows through existing methods and commands.

## v2.2.3 - Conservative qLogNEHVI For Coupled Multi-Objective BO

This patch implements the narrow qLogNEHVI scope validated in the v2.2.2
feasibility review. It keeps CSV schemas unchanged and avoids cost, replicate,
structured, contextual, multi-fidelity, decoupled, and asynchronous
multi-objective scope.

- Adds `bo.acquisition: qlog_nehvi` for coupled multi-objective campaigns with
  `2 <= m <= 4`.
- Adds `source=qlog_nehvi` for generated model-based rows in qLogNEHVI
  configs.
- Uses BoTorch `qLogNoisyExpectedHypervolumeImprovement` with observed encoded
  design points as `X_baseline` and active pending designs as `X_pending`.
- Supports review metadata: accepted suggestions become `X_pending`, pending
  review rows block, and rejected/deferred rows remain auditable and
  duplicate-protected.
- Adds `configs/19_multi_objective_qlognehvi.yaml` and
  `examples/19_multi_objective_qlognehvi_campaign_log.csv`.
- Keeps cost-aware, replicate-aware, structured, contextual, multi-fidelity,
  decoupled, and asynchronous qLogNEHVI workflows deferred.

## v2.2.2 - qLogNEHVI Feasibility Review

This patch keeps noisy multi-objective BO deferred while documenting and
testing the feasibility boundary for a possible conservative qLogNEHVI path.

- Adds `docs/QLOGNEHVI_FEASIBILITY.md`.
- Keeps `bo.acquisition: qlog_nehvi` unsupported with an explicit feasibility
  review `ConfigError`.
- Keeps `source=qlog_nehvi` invalid in CSV logs.
- Documents the recommended future scope for qLogNEHVI if it is implemented:
  coupled multi-objective only, `2 <= m <= 4`, no new CSV columns, no cost,
  replicates, structured stages, context, multi-fidelity, decoupled objectives,
  or asynchronous objective rows.
- Updates the roadmap and release checks so qLogNEHVI remains deferred in
  v2.2.2.

## v2.2.1 - qLogNEI Diagnostics, Tutorial, And App Workflow

This follow-up keeps qLogNEI behavior unchanged while adding read-only
inspection, diagnostics, tutorial, CLI, and Streamlit support around the v2.2.0
noisy/pending-aware foundation.

- Adds `qlog_nei_summary(config, df)` and `CampaignSession.qlog_nei_summary()`
  for pending-state inspection.
- Adds `bo-forge qlog-nei-summary`.
- Adds `plot --kind qlog-nei-diagnostics` and
  `CampaignSession.plot_qlog_nei_diagnostics()`.
- Includes qLogNEI summaries in campaign reports and the local Streamlit
  Overview/Data panels.
- Adds lazy Streamlit Reports routing for qLogNEI diagnostics.
- Adds a Streamlit campaign creation option for supported single-objective
  qLogNEI configs.
- Adds `notebooks/18_noisy_pending_qlognei_campaign.ipynb`.
- Keeps qLogNEI suggestion behavior, CSV schemas, config keys, and unsupported
  noisy combinations unchanged.
- Keeps qLogNEHVI, cost-aware qLogNEI, contextual qLogNEI, structured qLogNEI,
  and noisy multi-fidelity BO deferred.

## v2.2.0 - Noisy And Pending-Aware qLogNEI

This release starts the v2.2 noisy/pending-aware BO line with conservative
single-objective qLogNEI support. It keeps CSV schemas unchanged and preserves
existing LogEI, qLogEHVI, qMFKG, CLI, Streamlit, service, API, and notebook
behavior outside the new supported path.

- Adds `bo.acquisition: qlog_nei` for supported single-objective campaigns.
- Adds `source=qlog_nei` for generated model-based rows.
- Uses BoTorch `qLogNoisyExpectedImprovement` with observed rows as
  `X_baseline` and accepted pending suggestions as `X_pending`.
- Keeps review `pending` rows blocking; accepted review suggestions are active
  pending experiments, while rejected and deferred suggestions stay auditable
  but do not influence qLogNEI.
- Allows v2.1 model profiles with qLogNEI for supported single-objective
  configs.
- Allows replicate-derived `train_Yvar` only when replicate campaigns use
  `replicates.suggestion_policy: new_only`.
- Rejects qLogNEI with multi-objective, multi-fidelity, structured,
  contextual, cost-aware, or active-repeat replicate campaigns.
- Adds `configs/18_noisy_pending_qlognei.yaml` and
  `examples/18_noisy_pending_qlognei_campaign_log.csv`.
- Keeps qLogNEHVI, cost-aware qLogNEI, contextual qLogNEI, structured qLogNEI,
  and noisy multi-fidelity BO deferred.

## v2.1.3 - Model Profile Release Closeout

This final v2.1.x hardening patch closes the model-profile line without adding
new profiles, config keys, CSV columns, or modeling scope.

- Rejects duplicate requested profiles in `model_profile_comparison()` and
  `bo-forge model-compare` instead of silently deduplicating them.
- Preserves requested profile order for comparison diagnostics.
- Adds `fit_message` details for failed or insufficient model-comparison rows.
- Keeps process-local `last_fit_*` metadata restored even when a profile fit
  fails during comparison.
- Labels model-comparison plots as diagnostic only and shows profiles that have
  no metric bars because fitting failed or observed rows are insufficient.
- Updates the v2 roadmap graph with completed v2.1 patch nodes and leaves
  v2.2.x as the next planned noisy/pending-aware BO line.

## v2.1.2 - Model Profile Comparison Diagnostics

This read-only diagnostics patch adds model-profile comparison diagnostics without
changing model configuration, suggestion behavior, config keys, or CSV schemas.

- Adds `model_profile_comparison(config, df)` and
  `CampaignSession.model_profile_comparison()`.
- Adds `bo-forge model-compare` with repeatable `--profile` filters.
- Adds `plot --kind model-comparison` and Streamlit Reports routing for
  supported single-objective campaigns.
- Compares `default`, `smooth`, `rough`, and `robust` on current observed
  fitting rows and reports model-space RMSE, MAE, predicted uncertainty, fit
  status, fitting-row count, encoded dimension, and train-Y variance use.
- Preserves process-local `last_fit_*` metadata used by `model_summary()`.
- Keeps comparison diagnostic only; BO Forge does not automatically choose or
  change the configured profile.

## v2.1.1 - Model Profile Hardening And Tutorial

This focused follow-up hardens model-profile diagnostics and adds a lightweight
notebook walkthrough without changing model profiles, covariance behavior,
config keys, or CSV schemas.

- Ensures `model_summary()` only shows process-local `last_fit_*` metadata when
  the current fitting inputs match the most recent in-process fit.
- Reports `last_fit_status: not_recorded` and `fallback_status: not_recorded`
  when no matching fit metadata is available.
- Clarifies CLI and public API docs for process-local `last_fit_*` metadata.
- Adds `notebooks/17_model_profile_logei_campaign.ipynb` using the existing
  model-profile config and seed log.
- Keeps non-default model profiles limited to supported single-objective
  LogEI/qLogEI campaigns.

## v2.1.0 - Model Profiles And Diagnostics

This release adds curated single-objective model profiles and read-only model
diagnostics without changing CSV schemas or exposing raw BoTorch kernel
configuration.

- Adds optional `model.profile` config support with `default`, `smooth`,
  `rough`, and `robust` profiles.
- Keeps non-default profiles limited to single-objective LogEI/qLogEI campaigns;
  multi-objective, multi-fidelity, and structured campaigns use the default
  profile in v2.1.0.
- Adds RBF/ARD (`smooth`) and Matern-1.5/ARD (`rough`) covariance profiles for
  supported single-objective campaigns.
- Adds `model_summary(config, df)`, `CampaignSession.model_summary()`, and
  report Model Summary sections.
- Adds `bo-forge model-summary` and
  `bo-forge plot --kind model-diagnostics`.
- Adds Streamlit model-profile creation controls for supported
  single-objective campaigns, plus Model Summary and Model Diagnostics routing
  for loaded campaigns.
- Adds `configs/17_model_profile_logei.yaml` and
  `examples/17_model_profile_campaign_log.csv`.

## v2.0.0 - Stable Interface Hardening Baseline

This release starts the v2.x line as a hardening-only major baseline after
v1.5.3. It does not add BO algorithms, config keys, CSV columns, or new workflow
combinations.

- Preserves v1 YAML/CSV/session/CLI/notebook/Streamlit/service/API probe
  behavior as the compatibility baseline.
- Adds `docs/CAPABILITY_MATRIX.md` to document supported, read-only, rejected,
  and deferred feature combinations.
- Adds `ROADMAP_V2_X.md` as the active roadmap while keeping `ROADMAP_V1_X.md`
  as completed history.
- Fixes the source-distribution manifest license directive and strengthens
  release-readiness checks for manifest directives, wheel/sdist contents, and
  optional app/API extras.
- Keeps contextual multi-objective, structured-contextual,
  multi-fidelity-contextual, cost-aware contextual, replicate-aware contextual,
  database, auth, production API, and SaaS workflows deferred.

## v1.5.3 - Contextual BO Release Closeout

This patch closes the v1.5.x contextual BO line with Streamlit state-safety,
labeling, docs, and release-readiness polish. It does not add contextual
modeling scope, new config keys, new CSV columns, new public APIs, or new CLI
commands.

- Distinguishes app-created YAML defaults (`Default context: ...`) from
  per-batch suggestion values (`Suggestion context: ...`).
- Scopes contextual Streamlit widget state by campaign/config/log identity and
  context schema so campaign switches do not reuse stale values.
- Keeps staged contextual suggestions protected against context, config, log,
  and staged-payload changes before append.
- Adds AppTest coverage for context changes after staging, campaign switches,
  contextual-to-non-contextual loads, and app-created contextual append/observe
  round trips.
- Keeps contextual multi-objective, structured, multi-fidelity, cost-aware, and
  replicate-aware workflows deferred to a later minor release line.

## v1.5.2 - Streamlit Contextual Workflow

This patch adds Streamlit creation support for the existing conservative
contextual BO workflow. It does not change contextual model fitting, YAML/CSV
schema semantics, acquisition behavior, or supported contextual combinations.

- Adds `Campaign kind = Contextual LogEI` to the Streamlit create flow.
- Lets app users choose one or more configured variables as context variables.
- Adds optional typed default-value inputs for selected context variables.
- Generates YAML with `context.variables`, optional `context.default_values`,
  and `bo.acquisition: log_ei`.
- Keeps editable YAML preview, no-overwrite creation, canonical empty CSV logs,
  immediate load-after-create, and staged suggestion fingerprint safety.
- Keeps contextual multi-objective, structured, multi-fidelity, cost-aware, and
  replicate-aware workflows out of scope.

## v1.5.1 - Contextual Reports, Diagnostics, and Notebook

This patch adds the read-only inspection and tutorial layer for BO Forge's
conservative contextual BO workflow. It does not change contextual model fitting,
YAML/CSV schema, acquisition behavior, or supported contextual combinations.

- Adds `context_summary(config, df)` and `CampaignSession.context_summary()`.
- Adds `bo-forge context-summary`.
- Adds `CampaignSession.plot_context_diagnostics()` and
  `bo-forge plot --kind context-diagnostics`.
- Includes contextual summaries in campaign reports and the Streamlit app
  service/view data for loaded contextual campaigns.
- Adds `notebooks/16_contextual_logei_campaign.ipynb`, an output-free tutorial
  using the existing `configs/16_contextual_logei.yaml` and seed CSV log.
- Keeps contextual Streamlit campaign creation, contextual multi-objective,
  structured, multi-fidelity, cost-aware, and replicate-aware workflows out of
  scope.

## v1.5.0 - Contextual BO Core

This release adds BO Forge's conservative contextual BO foundation for
single-objective LogEI/qLogEI campaigns.

- Adds a top-level `context:` config section with context variable names and
  optional `default_values`.
- Keeps context variables as ordinary user-facing CSV variable columns; no new
  CSV columns are introduced.
- Fixes context variables at suggestion time while optimizing over the remaining
  decision variables.
- Adds `CampaignSession.suggest_next(..., context_values={...})` and
  `bo-forge suggest --context NAME=VALUE`.
- Adds contextual fixed-feature handling for continuous, integer, discrete, and
  categorical context variables.
- Adds minimal Streamlit loaded-campaign support for entering context values in
  the `Suggest` panel.
- Adds API/service dry-run support for contextual suggestions and staged-bundle
  context metadata.
- Adds `configs/16_contextual_logei.yaml` and
  `examples/16_contextual_logei_campaign_log.csv`.
- Keeps contextual multi-objective, structured, multi-fidelity, cost-aware, and
  replicate-aware workflows out of scope for v1.5.0.

## v1.4.3 - Streamlit Multi-Fidelity Workflow

This patch completes the Streamlit-facing v1.4 multi-fidelity workflow without
changing backend BO behavior, YAML/CSV semantics, public APIs, or CLI commands.

- Replaces the app creation checkbox model with a clearer `Campaign kind`
  selector for single-objective, multi-objective, and multi-fidelity qMFKG
  campaigns.
- Adds Streamlit-created single-objective continuous-fidelity qMFKG configs with
  a top-level `fidelity:` block, `bo.acquisition: qmf_kg`, forced
  `bo.batch_size: 1`, and responsive tutorial-style qMFKG defaults.
- Defaults the fidelity variable to a variable named `fidelity` when present,
  otherwise the last continuous variable, and defaults target fidelity to that
  variable's upper bound.
- Keeps review optional for app-created multi-fidelity campaigns while leaving
  cost, replicates, structured stages, multi-objective fields, and
  discrete/categorical fidelity workflows out of scope.
- Adds a qMFKG note and batch-size cap in the `Suggest` panel for loaded
  fidelity configs.

## v1.4.2 - Multi-Fidelity Tutorial Workflow

This patch adds a lightweight tutorial notebook for the existing v1.4
single-objective qMFKG workflow.

- Adds `notebooks/15_multi_fidelity_qmfkg_campaign.ipynb`.
- Demonstrates copying the seed log to an ignored working log, validating,
  inspecting `summary()`, `fidelity_summary()`, and `next_action()`, and running
  a sequential qMFKG loop to 15 observed rows.
- Shows explicit append, deterministic local observation simulation,
  `mark_observed()`, report export, and progress, diagnostics, and fidelity
  diagnostics plots.
- Keeps BO modelling, YAML/CSV schemas, Streamlit workflow semantics, CLI
  commands, and public APIs unchanged from v1.4.1.

## v1.4.1 - Multi-Fidelity Reporting and Diagnostics

This patch adds read-only reporting and diagnostics for the v1.4.0
single-objective qMFKG workflow.

- Adds `fidelity_summary(config, df)` and `CampaignSession.fidelity_summary()`.
- Adds `bo-forge fidelity-summary`.
- Adds `plot_fidelity_diagnostics()` and
  `bo-forge plot --kind fidelity-diagnostics`.
- Includes fidelity summaries in campaign reports and Streamlit/app-service
  view data for loaded fidelity campaigns.
- Keeps qMFKG modelling, YAML/CSV schemas, acquisition scope, and unsupported
  multi-fidelity combinations unchanged from v1.4.0.

## v1.4.0 - Single-Objective Multi-Fidelity qMFKG

This release adds BO Forge's first conservative multi-fidelity Bayesian
optimisation workflow.

- Adds a top-level `fidelity:` config section for one continuous fidelity
  variable, a target fidelity, affine fidelity cost settings, and qMFKG fantasy
  count.
- Adds `bo.acquisition: qmf_kg` for single-objective multi-fidelity campaigns.
- Fits BoTorch `SingleTaskMultiFidelityGP` models and optimizes
  `qMultiFidelityKnowledgeGradient` through BoTorch's one-shot KG workflow.
- Uses BoTorch's `AffineFidelityCostModel`,
  `InverseCostWeightedUtility`, `project_to_target_fidelity`,
  target-fidelity `PosteriorMean` current values, and
  `gen_one_shot_kg_initial_conditions`.
- Keeps the CSV schema unchanged: the fidelity variable remains an ordinary
  user-facing variable column and model-based suggestions use `source=qmf_kg`.
- Adds `configs/15_multi_fidelity_qmfkg.yaml` and
  `examples/15_multi_fidelity_qmfkg_campaign_log.csv`.
- Keeps multi-objective, structured, cost-aware, replicate-aware, batch,
  discrete/categorical, and Streamlit-created multi-fidelity workflows out of
  scope for v1.4.0.

## v1.3.4 - Streamlit Structured Campaign Workflow

This release wraps the existing structured-campaign backend/session workflow in
the local Streamlit workbench.

- Detects structured campaigns in Streamlit and displays configured stages with
  active/inactive variables.
- Adds a `Suggest` panel stage selector for stage-aware dry-run suggestions.
- Records the selected stage in the staged suggestion bundle.
- Blocks append if the staged suggestions, selected stage, config, or log changed
  after staging.
- Shows stage summaries in `Overview` and `Data`.
- Exposes the backend stage-diagnostics plot in `Reports`.
- Keeps suggestion generation non-mutating and append/review/observation actions
  explicit.
- Keeps backend BO behavior, YAML/CSV schemas, CLI behavior, notebooks,
  automatic stage transitions, Streamlit campaign creation semantics,
  multi-fidelity campaigns, contextual BO, database storage, cloud deployment,
  and authentication out of scope.

## v1.3.3 - Structured Campaign Example And Notebook

This release adds a lightweight structured-campaign tutorial on top of the
v1.3.2 stage reports and diagnostics.

- Adds `configs/14_structured_campaign_tutorial.yaml` with screening and
  refinement stages, mixed variables, and stage-aware constraints.
- Adds `examples/14_structured_campaign_tutorial_campaign_log.csv` as a small
  validated seed log.
- Adds `notebooks/14_structured_campaign_tutorial.ipynb` as an output-free
  teaching notebook covering load, validate, `stage_summary()`, stage-aware
  dry-run suggestions, explicit append, simulated observations, reports, stage
  diagnostics, and a compact CLI demo.
- Documents the tutorial in the quickstart and repository structure docs.
- Keeps backend modelling, automatic stage transitions, Streamlit structured
  workflow, multi-fidelity campaigns, contextual BO, and broad structured
  workflow changes out of scope.

## v1.3.2 - Stage Reports And Diagnostics

This release adds read-only structured-campaign inspection on top of the
v1.3.1 stage-aware suggestion path.

- Adds `stage_summary(config, df)` and `CampaignSession.stage_summary()` for
  deterministic stage counts, active/inactive variable lists, warnings, and
  transition-readiness guidance.
- Adds structured stage sections to campaign reports without changing
  non-structured report output.
- Adds `CampaignSession.plot_stage_diagnostics()` and
  `bo-forge plot --kind stage-diagnostics` for stage row counts and
  active-variable maps.
- Adds read-only `bo-forge stage-summary` CLI inspection.
- Reports best single-objective rows by stage and Pareto counts for
  multi-objective structured stages where meaningful.
- Keeps automatic stage transitions, new modelling features, notebooks,
  Streamlit structured workflow, multi-fidelity campaigns, contextual BO,
  database storage, and async execution out of scope.

## v1.3.1 - Stage-aware Suggestions And CLI

This release adds explicit stage-aware suggestion generation on top of the
v1.3.0 structured campaign core.

- Adds `stage=` support to `CampaignSession.suggest_next()` and the backend
  `suggest_next()` helper for structured campaigns.
- Adds `bo-forge suggest --stage STAGE_NAME` for dry-run and `--append`
  structured suggestions.
- Populates the canonical `stage` column on generated structured rows.
- Generates only active variables for the selected stage and leaves inactive
  variables blank.
- Requires an explicit stage when a structured campaign has multiple stages,
  while allowing safe inference for a single-stage structured campaign.
- Keeps duplicate checks stage-aware by evaluating candidate quality in the
  selected stage's active-variable space.
- Evaluates only constraints whose referenced variables are active for the
  selected stage.
- Keeps automatic stage transitions, stage reports, notebooks, Streamlit
  structured workflow, multi-fidelity campaigns, contextual BO, database
  storage, and async execution out of scope.

## v1.3.0 - Structured Campaign Core

This release adds the backend foundation for structured campaign logs with
named stages and stage-specific active variables.

- Adds optional `stages:` config support with unique stage names and validated
  variable references.
- Adds a canonical `stage` CSV column for structured campaign logs.
- Validates that every structured row uses a configured stage.
- Requires variables active for a row's stage to be filled and valid.
- Requires inactive variable cells to stay blank so public CSV logs remain
  unambiguous and editable.
- Evaluates constraints for a structured row only when every referenced
  variable is active in that row's stage.
- Rejects `stages:` + `cost:` configs in v1.3.0 because stage-aware cost
  evaluation remains deferred.
- Adds structured-campaign helper exports for stage detection and active
  variable lookup.
- Adds minimal session-summary fields for structured campaign stage metadata.
- Adds a minimal structured config and seed log example.
- Keeps stage-aware suggestion generation, automatic stage transitions,
  cost-aware structured campaigns, multi-fidelity campaigns, contextual BO,
  Streamlit structured workflows, database storage, and async execution out of
  scope.

## v1.2.3 - FastAPI Probe

This release adds an experimental optional FastAPI probe around the internal
`CampaignAppService` for local or trusted-network API exploration.

- Adds `bo_forge_app/api.py` with a `create_app(root=...)` FastAPI factory,
  root-bound path checks, JSON-safe DataFrame payloads, stateless staged-bundle
  conversion, and structured error responses.
- Adds `bo_forge_app/api_cli.py` and the `bo-forge-api` console command.
- Adds the optional `api` extra with FastAPI and Uvicorn dependencies while
  keeping core installs free of API imports.
- Exposes health, validation, summary, dry-run suggestion, staged append,
  review, and mark-observed endpoints.
- Keeps mutations delegated to `CampaignAppService` and existing CSV write
  paths, including staged-bundle fingerprint validation.
- Adds `docs/API_PROBE.md` as the canonical experimental API guide.
- Completes the v1.2 app/access track before the planned v1.3 structured
  campaign line.
- Does not add auth, CORS broadening, a database, report/plot endpoints,
  production deployment architecture, or new BO behavior.

## v1.2.2 - Python Backend Service Layer

This release adds an internal, non-HTTP Python service layer for the local
Streamlit workbench while preserving backend BO behavior and user-facing app
workflow semantics.

- Adds `bo_forge_app/service.py` with `CampaignAppService` as the Streamlit-facing
  workflow coordinator.
- Keeps BO behavior delegated to `CampaignSession`; notebooks, CLI commands,
  YAML/CSV schemas, launcher behavior, and public `bo_forge` imports are
  unchanged.
- Routes app workflow operations through service methods for load validation,
  panel view data, dry-run suggestions, staged append, review, mark-observed,
  report export, and plot dispatch.
- Preserves the existing staged-suggestion bundle dictionary shape and
  fingerprint semantics.
- Keeps display-only helpers in `streamlit_helpers.py` and does not document the
  service as a stable public API.

## v1.2.1 - Safe Streamlit Deployment Docs

This release adds canonical deployment and safety documentation for using the
existing Streamlit workbench beyond a single local terminal.

- Adds `docs/STREAMLIT_DEPLOYMENT.md` as the canonical guide for local-only,
  trusted-LAN, SSH/VPN, and externally authenticated reverse-proxy modes.
- Documents that BO Forge has no built-in auth, no multi-user state
  coordination, no database-backed campaign store, and is not hardened for
  direct public internet exposure.
- Clarifies that users with app access can interact with host-local files
  selected in the app.
- Recommends dedicated campaign working directories, copied CSV logs, CSV
  backups, and avoiding simultaneous writes.
- Keeps README, Quickstart, Installation, and Streamlit workflow docs concise
  with links back to the deployment guide.
- Updates release-readiness checks to assert the deployment guide exists,
  contains the required safety language, and ships in the source distribution.
- Does not change BO behavior, YAML/CSV schemas, launcher behavior,
  authentication, storage, or Streamlit workflow logic.

## v1.2.0 - App Launcher And LAN Access

This release improves local app startup and trusted-LAN access while preserving v1.1.4 backend, session, CLI, YAML/CSV, and Streamlit workflow behavior.

- Keeps `bo-forge-app` as the primary packaged Streamlit workbench launcher.
- Adds `python -m bo_forge_app` as an equivalent module launch path.
- Adds launcher-owned `--host`, `--port`, `--browser`, and `--no-browser` options.
- Rejects conflicting Streamlit server passthrough options so BO Forge launcher flags remain authoritative.
- Prints local and trusted-LAN access URLs before Streamlit starts.
- Adds explicit network safety warnings for wildcard or non-loopback hosts such as `0.0.0.0`, `::`, LAN IPs, and LAN hostnames: no built-in authentication, trusted LAN/VPN/SSH tunnel only, no public internet exposure, and host-file read/write behavior.
- Adds optional macOS `.command` creation through `bo-forge-app --make-launcher ~/Desktop/BO-Forge.command`.
- Keeps `--help` and launcher creation paths independent of Streamlit imports.
- Updates app, installation, quickstart, release, and repository docs for the new launcher surface.

## v1.1.4 - Streamlit Performance And Coherent UI

This release closes the v1.1.x line with Streamlit workflow completion and app performance polish while preserving v1.1.3 backend/session/CLI behavior.

- Replaces eager workflow tabs with a stateful active-panel selector so inactive panels do not render expensive backend views.
- Reorganizes the app into `Overview`, `Suggest`, `Resolve`, `Reports`, and `Data` panels.
- Replaces the large campaign file area with a compact campaign source bar and form-backed load/create controls.
- Adds Streamlit multi-objective coupled observation entry with one required value per objective and optional actual cost for cost-aware campaigns.
- Adds advanced app campaign creation for 2-4 objective configs with optional review, replicates, and deterministic cost sections.
- Moves raw summaries, next-action tables, full logs, and full data tables into the `Data` panel.
- Makes report text and Matplotlib plots render only after explicit user actions.
- Exposes backend multi-objective Pareto, Pareto-parallel, hypervolume, cost-progress, and replicate plot controls where supported.
- Simplifies Forge Suite CSS to reduce expensive backdrop, mask, and large decorative paint effects.

## v1.1.3 - Cost-Aware Multi-Objective qLogEHVI

This release adds deterministic cost-aware ranking to coupled multi-objective qLogEHVI campaigns while preserving v1.1.2 review and replicate behavior.

- Allows multi-objective configs to combine `objectives:` with `cost:`, `review:`, `replicates:`, or any combination of those sections.
- Adds multi-objective cost CSV columns: `cost_estimate`, `cost_actual`, and `utility`.
- Adds `cost_qlog_ehvi` model-based suggestions with batch-level utility `acquisition - cost.weight * total_batch_cost`.
- Keeps initial Sobol/random multi-objective suggestions source-compatible while filling `cost_estimate` and leaving `utility` blank.
- Extends multi-objective `mark_observed(..., objective_values={...}, actual_cost=...)` and CLI `--actual-cost` support for cost-enabled logs.
- Adds multi-objective cost summaries with current hypervolume, Pareto count, budget, reserved cost, and budget remaining.
- Makes cost-progress plots for multi-objective cost campaigns show cumulative effective cost against best-so-far hypervolume.
- Adds a three-objective cost-aware multi-objective config, seed log, and notebook demonstration.
- Keeps cost deterministic and variable-only; cost is not modeled as another objective and no learned cost surrogate is added.

## v1.1.2 - Multi-Objective Review And Replicate Support

This release adds noisy replicate-aware GP fitting plus review and replicate metadata support to coupled multi-objective qLogEHVI campaigns while keeping multi-objective cost-aware ranking deferred.

- Allows multi-objective configs to use `review.enabled: true`, `replicates.enabled: true`, or both.
- Keeps multi-objective configs with `cost:` rejected.
- Extends `replicates:` with optional noisy-BO controls for repeat policy, uncertainty threshold, repeat bounds, and noise floor.
- Fits replicate-enabled campaigns with group means and replicate-derived `train_Yvar` when empirical replicate variance is available.
- Adds a single-objective `uncertain_best` repeat policy that can intentionally suggest another row in the current best replicate group.
- Extends multi-objective CSV schemas with optional review and replicate metadata columns.
- Makes qLogEHVI suggestions fill review and replicate metadata when configured.
- Uses replicate group-mean objective vectors and per-objective replicate variance for multi-objective model fitting, while Pareto fronts, hypervolume, and hypervolume progress remain group-mean diagnostics.
- Adds per-objective multi-objective replicate summary columns such as `<objective>_mean`, `<objective>_std`, and `<objective>_sem`.
- Extends reports, CLI review/mark-observed/replicate-summary flows, and replicate plots for multi-objective review+replicate campaigns.
- Adds a minimal Streamlit guard so unsupported multi-objective observation entry is not shown as a single-objective form.

## v1.1.1 - Generalized 3+ Objective qLogEHVI Campaigns

This release generalizes the v1.1 multi-objective path from the initial two-objective qLogEHVI workflow to `m >= 2` coupled objectives.

- Accepts two or more configured objectives with finite user-facing reference points.
- Centralizes dynamic multi-objective CSV schema construction for objective and prediction metadata columns.
- Generalizes Pareto-front extraction, deterministic Pareto ordering, hypervolume, and hypervolume progress.
- Adds pairwise Pareto projections for `m >= 3` using one shared full-space Pareto set.
- Adds Pareto parallel-coordinate plotting for campaigns with three or more objectives.
- Adds read-only CLI `pareto-front` and `pareto-summary` commands plus `plot --kind pareto-parallel`.
- Adds a four-objective mixed constrained config, seed log, and notebook demonstration.
- Keeps coupled objective evaluation, shared-input multi-output `SingleTaskGP`, qLogEHVI, and existing mixed-variable repair semantics.
- Defers decoupled objective evaluation, `ModelListGP`, noisy MOBO acquisitions, scalarization, cost/review/replicate combinations for multi-objective campaigns, and Streamlit multi-objective workflow support.

## v1.1.0 - Two-Objective qLogEHVI Campaigns

This release adds BO Forge's first post-1.0 modelling expansion.

- Adds the first coupled two-objective YAML configs with required reference points.
- Adds strict coupled-objective CSV validation and `qlog_ehvi` suggestions.
- Adds Pareto-front extraction, Pareto summaries, and hypervolume progress.
- Extends `CampaignSession`, reports, diagnostics, and CLI `mark-observed` for multi-objective campaigns.
- Adds a mixed constrained two-objective config, seed log, and notebook.
- Defers higher-objective counts, decoupled objective evaluation, `ModelListGP`, cost/review/replicate combinations, and full Streamlit workflow polish.

## v1.0.0 - First Stable Public Release

This release hardens BO Forge for a first stable public release.

- Bumps package and documentation references to `1.0.0`.
- Hardens PyPI metadata, package discovery, and release documentation.
- Adds the `bo-forge-app` console command for launching the packaged Streamlit workbench.
- Adds public API and release checklist documentation.
- Keeps BO models, acquisitions, CSV schemas, campaign semantics, notebooks, and CLI behaviour unchanged from the v0.5.4 baseline.

## v0.5.x - Local Streamlit Workbench

The v0.5 line added a local Forge Suite-inspired Streamlit workbench around `CampaignSession`.

- Staged dry-run suggestions before append.
- App coverage for inspect, suggest, append, review, mark observed, reports, and plots.
- Forge Suite UI styling and practical campaign panels.
- In-app campaign creation with safe config/log writing.
- Final workbench polish and screenshots.

## v0.4.x - Practical Single-Objective Campaigns

The v0.4 line made BO Forge useful for realistic single-objective experimental campaigns.

- Mixed continuous, integer, discrete, and categorical variables.
- One-hot categorical encoding for model features.
- Constraints, duplicate handling, and suggestion quality summaries.
- Cost-aware ranking and human-review state.
- Replicate tracking and mean-aggregated model fitting.
- Deeper 15-step example notebooks.

## v0.3.x - CLI Workflow

The v0.3 line added the `bo-forge` command-line workflow.

- Validation, summary, status, next action, suggest, mark observed, report, and plot commands.
- `python -m bo_forge` module invocation.
- CLI error hints.
- `doctor` and `init-log` commands.

## v0.2.x - CampaignSession Notebook Engine

The v0.2 line introduced the higher-level `CampaignSession` workflow.

- One-line session creation from config and log.
- Summary, next action, reports, safe append, safe mark observed, reload, and plotting helpers.
- Figure export paths and higher-dimensional diagnostics.

## v0.1.x - MVP Backend Foundation

The v0.1 line established the CSV-backed BO campaign engine.

- Typed YAML configs and canonical CSV campaign logs.
- Sobol initial suggestions.
- BoTorch `SingleTaskGP` with LogEI/qLogEI.
- Maximise/minimise objective directions.
- Validation, duplicate avoidance, diagnostics, docs, examples, and tests.
