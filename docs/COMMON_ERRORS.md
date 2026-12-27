# 🛠️ Common Errors And Fixes

BO Forge tries to fail early with specific messages. Most errors come from hand-edited YAML or CSV files.

## 🚦 Quick Triage

- `Variable 'temperature' has lower >= upper`: check the YAML `lower` and `upper` values.
- `Campaign log must start with canonical columns`: make sure the CSV begins with `row_id,iteration,status,source`.
- `status='observed' but objective ... is blank`: fill the objective value or change the row back to `suggested`.
- `status='suggested' but objective ... is filled`: suggested rows must leave the objective blank until `mark_observed()` is called.
- `Cannot generate new suggestions while unresolved status='suggested' rows exist`: run the experiment and call `mark_observed()` before requesting another suggestion; in review-enabled campaigns, resolve `pending` or `accepted` review rows first.
- `Row ... has invalid source`: use only the sources supported by the config, such as `manual`, `sobol`, `random`, `log_ei`, `qlog_ei`, `qlog_nei`, `cost_log_ei`, `qmf_kg`, `qlog_ehvi`, `qlog_nehvi`, or `cost_qlog_ehvi`.
- `Duplicate row_id`: every row needs a unique `row_id`.
- `Variable ... is outside bounds`: check the variable value against the YAML bounds.
- `violates constraint`: check the row values against the YAML `constraints` block.
- `invalid replicate_group` or `invalid replicate_index`: check explicit replicate metadata.
- `require an explicit stage`, `unknown stage`, or `inactive variable`: check structured-campaign `stages:`, pass `--stage` for structured suggestions, and keep inactive variable cells blank.
- `Contextual suggestions require values`: pass every configured context value through `context.default_values`, `context_values={...}`, the app context inputs, API `context_values`, or CLI `--context NAME=VALUE`.
- `Non-default model profiles`: use `model.profile: default` for multi-objective, multi-fidelity, or structured campaigns.
- `Lifecycle preview is stale`: inspect a new lifecycle preview and apply that exact
  preview with a reason. Config, CSV, or manifest changed since the previous preview.
- `Explicit v2 migration is required`: restore a coherent v1 campaign, migrate it,
  then make formatting-only YAML edits and preview acceptance.
- `Resolve the observation queue before forking`: finish active suggestions and pending
  reviews. Rejected/deferred rows are retained as inherited history.
- `Provenance archive ...`: restore the exact referenced sibling snapshot from backup;
  do not substitute a mutable parent path or silently recreate history.
- `Provenance manifest ...`: restore a readable supported-schema manifest that matches
  its recorded config/log paths. Malformed or unsupported manifests raise
  `ProvenanceError`; config/log hash mismatches raise `LogConflictError` without
  mutating campaign files. Keep a managed CSV and its `.manifest.json` sidecar
  together when moving or restoring files; a fresh schema-v1 load cannot infer that a
  missing sidecar was deleted from a formerly managed campaign.
- `provenance manifest is required`: either restore/initialize the sidecar or omit
  `--require-provenance` only when legacy-compatible loading is intentional.
- `pending_previous_state` or `pending_resulting_state`: run `bo-forge provenance`
  to inspect the state, then `bo-forge provenance-recover` explicitly. Ordinary
  load and mutation paths do not repair pending transactions. An unknown pending
  state must be restored to the recorded previous or intended resulting CSV hash.

## ⚙️ Config Errors

### `Config file must contain a YAML mapping at the top level.`

The YAML file is empty or starts with a list.

Fix: make the top level a mapping with `campaign_name`, `objective`, `variables`, and `bo`.

### `Variable 'temperature' has lower >= upper`

The variable bounds are reversed or equal.

Fix: set `lower` below `upper`.

```yaml
lower: 300
upper: 800
```

### `Objective 'activity' has invalid direction`

The objective direction is not supported.

Fix: use exactly one of:

```yaml
direction: maximize
```

or:

```yaml
direction: minimize
```

### `Variable '...' has unsupported type`

The variable type is not recognised.

Fix: use one of:

```text
continuous
integer
discrete
categorical
```

### `unsupported keys for type='categorical'`

The YAML contains keys that do not belong to that variable type.

Fix: use `lower`/`upper` for `continuous` and `integer`, and `values` for `discrete` and `categorical`.

### `duplicate discrete value after numeric parsing`

Discrete values are compared numerically, so `1` and `1.0` are duplicates.

Fix: remove duplicate numeric choices.

### `whitespace-padded categorical value`

Categorical labels are exact strings.

Fix: remove leading/trailing spaces from the YAML or CSV value.

### `Constraint '...' references unknown variable`

The constraint expression uses a name that is not one of the configured variables.

Fix: use exact variable names from the YAML `variables` list.

### `context.variables references unknown variable`

A contextual campaign lists a context variable that is not present in the
top-level `variables:` list.

Fix: declare the context variable under `variables:` first, then reference it
from `context.variables`.

### `Contextual campaigns require at least one decision variable`

Every configured variable was listed as context, so there is nothing left for BO
Forge to optimize.

Fix: leave at least one configured variable out of `context.variables`.

### `Contextual suggestions require values for all context variables`

At suggestion time, BO Forge needs fixed values for every configured context
variable.

Fix: provide defaults in YAML or pass context values explicitly:

```yaml
context:
  variables: [feedstock_acidity]
  default_values:
    feedstock_acidity: 0.5
```

```python
campaign.suggest_next(context_values={"feedstock_acidity": 0.25})
```

```bash
bo-forge suggest \
  --config configs/16_contextual_logei.yaml \
  --log examples/16_contextual_logei_campaign_log.csv \
  --context feedstock_acidity=0.25
```

### `context cannot be combined with ...`

Contextual BO support allows single-objective `bo.acquisition: log_ei`
campaigns to combine `context:` with `review.enabled: true`, deterministic
`cost:`, replicates, or all three.

Fix: do not combine `context:` with `objectives:`, `stages:`, `fidelity:`,
`bo.acquisition: qlog_nei`, or `bo.acquisition: qlog_nehvi`. For contextual
active repeats, ensure the requested context has an eligible observed replicate
group; otherwise BO Forge falls back to context-fixed exploration.

### `Non-default model profiles ...`

v2.3.x model profiles are deliberately conservative.

Fix: use `model.profile: smooth`, `rough`, or `robust` only for
single-objective campaigns configured with `bo.acquisition: log_ei` or
`qlog_nei`. Use
`model.profile: default` for multi-objective, multi-fidelity, and structured
campaigns.

### `bo.acquisition='qlog_nei' cannot be combined with ...`

v2.3.x qLogNEI support is deliberately conservative.

Fix: use `bo.acquisition: qlog_nei` only for single-objective, non-structured,
non-contextual, non-fidelity, non-cost campaigns. Replicate campaigns must use
`replicates.suggestion_policy: new_only`.

### `bo.acquisition='qlog_nehvi' cannot be combined with ...`

qLogNEHVI support is deliberately narrow. It is only supported for
coupled multi-objective campaigns with `2 <= m <= 4`.

Fix: remove `cost:`, `replicates:`, `stages:`, `context:`, or `fidelity:`
from qLogNEHVI configs, or use `bo.acquisition: qlog_ehvi` for deterministic
coupled multi-objective campaigns. `source=qlog_nehvi` is valid only for
qLogNEHVI configs. See
[QLOGNEHVI_FEASIBILITY.md](QLOGNEHVI_FEASIBILITY.md).

### `model_profile_comparison() does not support ...`

Model-profile comparison is a read-only diagnostic for supported
single-objective model-profile workflows. It is not automatic model selection.

Fix: run `bo-forge model-compare` only on single-objective, non-structured,
non-multi-fidelity campaigns. Multi-objective, structured, and multi-fidelity
campaigns should use their dedicated diagnostics instead.

### `Constraint '...' uses unsupported syntax`

The constraint expression contains something outside the safe expression subset, such as a function call or attribute access.

Fix: use only variable names, constants, arithmetic, unary `+`/`-`, boolean logic, comparisons, and parentheses.

### `Cost expression references unknown variable`

The cost expression uses a name that is not a configured variable.

Fix: use exact variable names from the YAML `variables` list.

### `Cost expression must evaluate to a numeric value`

The cost expression returns a final boolean or string instead of a finite non-negative number.

Fix: make the final expression numeric. Boolean arithmetic inside a numeric expression is allowed, for example:

```yaml
expression: "1.0 + 2.0 * (solvent == 'Water')"
```

### `Config must define either 'objective' or 'objectives', not both`

Single-objective campaigns use `objective:`. Multi-objective campaigns use `objectives:`.

Fix: keep exactly one objective section.

### `objectives must contain at least two objectives`

BO Forge supports coupled multi-objective campaigns with at least two objectives. The primary tested range in v1.4.0 is two to four objectives.

Fix: define at least two objective mappings, each with `name`, `direction`, and `reference_point`.

### `reference_point`

Multi-objective reference points must be numeric and finite.

Fix: set a user-facing value that is meaningfully worse than the region of interest for that objective.

### `Duplicate stage name`

Structured campaign stage names must be unique.

Fix: give every item in `stages:` a distinct non-empty `name`.

### `Stage '...' references unknown variable`

A structured stage lists a variable that is not present in the top-level
`variables:` list.

Fix: use exact configured variable names in every stage's `variables:` list.

### `Structured campaigns with cost are not supported`

v1.4.0 validates structured logs, suggestions, reports, diagnostics, and the
structured tutorial workflow, but
cost-aware structured campaigns are deferred because inactive variables are
intentionally blank.

Fix: remove either `stages:` or `cost:` from the config.

### `Structured campaign suggestions require an explicit stage`

Structured campaigns with more than one configured stage need an explicit stage
selection for suggestion generation.

Fix: call `campaign.suggest_next(stage="screen")` or pass
`bo-forge suggest --stage screen` using one configured stage name.

### `Unknown structured campaign stage`

The requested suggestion stage is not present in the config's `stages:` list.

Fix: check the configured stage names and pass one exact stage name.

### `stage-summary requires a structured campaign config`

`bo-forge stage-summary` is only defined when the YAML config has a `stages:`
section.

Fix: use `summary` for non-structured campaigns, or add a valid `stages:`
section before using structured stage diagnostics.

### `bo.acquisition='qmf_kg' requires a 'fidelity' config section`

qMFKG is only available for explicit multi-fidelity configs.

Fix: add a valid `fidelity:` section or use `bo.acquisition: log_ei` for a
standard single-objective campaign.

### `fidelity.variable ... must be a continuous variable`

The fidelity variable must be one configured continuous variable.

Fix: define the fidelity column as a bounded continuous variable:

```yaml
variables:
  - name: fidelity
    type: continuous
    lower: 0.2
    upper: 1.0

fidelity:
  variable: fidelity
  target: 1.0
```

### `fidelity cannot be combined with ...`

Multi-fidelity support remains deliberately conservative.

Fix: do not combine `fidelity:` with `objectives:`, `stages:`, `context:`,
`cost:`, or `replicates.enabled: true`. Multi-objective, structured,
contextual, cost-aware, and replicate-aware multi-fidelity workflows are
deferred.

### `qMFKG supports batch_size from 1 through 4`

BO Forge supports qMFKG batches up to four candidates. Larger batches are
intentionally rejected because runtime and memory grow quickly. Continuous
batches use joint one-shot optimization; ordered discrete batches use
conditioned greedy mixed optimization.

Fix: request `batch_size` 1, 2, 3, or 4.

### `qMFKG acquisition optimization timed out`

The optional `fidelity.optimizer_timeout_seconds` deadline expired after model
fitting before BO Forge obtained a valid candidate batch. One deadline covers
target-value optimization and all candidate retries. BO Forge rejects candidate
batches returned after the deadline.

Fix: raise or remove the timeout, reduce batch size, fidelity levels,
`num_fantasies`, `bo.num_restarts`, or `bo.raw_samples`, or relax restrictive
constraints. A timeout is a safety limit, not a candidate-quality guarantee or
an immediate-cancellation mechanism. BoTorch initial-condition generation and
an in-flight optimizer call can finish after the configured limit before BO
Forge reports the timeout. Failed suggestions do not mutate the CSV.

### `fidelity.levels must be ...`

Ordered discrete fidelity requires at least two finite, strictly increasing
levels inside the fidelity variable bounds. Adjacent levels must also be far
enough apart that the `1e-9` CSV matching tolerance cannot overlap. The highest
level must equal `fidelity.target`.

Fix: sort and deduplicate the numeric levels, separate near-equal levels, keep
them in bounds, and set the target to the final level.

### `has off-grid fidelity value`

A discrete-fidelity config was loaded with a CSV value that is not one of
`fidelity.levels` within numeric tolerance.

Fix: correct the CSV fidelity value to a configured level. Config-aware append
and observation paths reject this before writing.

### `has ambiguous fidelity value`

A discrete-fidelity CSV value matched more than one configured level within the
numeric tolerance. BO Forge rejects the row because coverage, duplicate checks,
and diagnostics require one unambiguous level.

Fix: use the exact configured fidelity level. If the configured levels are too
close to distinguish, separate them and validate the YAML again.

## 🧾 CSV Schema Errors

### `Campaign log is missing required columns`

The CSV header does not match the config.

Fix: check the canonical column order in `CSV_SCHEMA.md`, including the exact objective and variable names from YAML.

### `Campaign log columns are not in canonical order`

The right columns are present but ordered incorrectly.

Fix: reorder the CSV header to:

```text
row_id,iteration,status,source,<variables...>,<objective>,predicted_mean,predicted_std,acquisition
```

For structured campaigns, `stage` belongs immediately after `source`.

### `Row '...' has unknown stage`

The CSV row has a `stage` value that does not match the configured `stages:`.

Fix: use one of the configured stage names.

### `inactive variable`

A structured-campaign row has a filled value for a variable that is not active
in that row's stage.

Fix: leave inactive variable cells blank. BO Forge intentionally rejects
ignored inactive values so hand-edited CSV logs remain unambiguous.

### `Duplicate row_id`

Two rows use the same identifier.

Fix: give every row a unique `row_id`.

### `Row '...' has invalid status`

The status is not recognised.

Fix: use only:

```text
suggested
observed
```

### `Row '...' has invalid source`

The source is not recognised.

Fix: use only:

```text
manual
sobol
random
log_ei
qlog_ei
qlog_nei
cost_log_ei
qmf_kg
qlog_ehvi
cost_qlog_ehvi
```

### `review_status is not 'accepted'`

In review-enabled campaigns, a suggested row must be accepted before it can be marked observed.

Fix: call `review_suggestion(..., decision="accept")` or use the CLI `bo-forge review --decision accept` before `mark_observed()`.

### `review_note containing a newline`

Review notes must stay on one CSV row.

Fix: use a one-line note. `review_suggestion()` strips leading and trailing whitespace.

### `invalid replicate_group`

The replicate group is blank, whitespace-padded, or contains a newline.

Fix: use a simple one-line identifier such as `group_0`.

### `invalid replicate_index`

The replicate index is negative, non-integer, blank, or non-numeric.

Fix: use zero-based integer values within each group, such as `0`, `1`, and `2`.

### `Duplicate replicate row`

Two rows have the same `(replicate_group, replicate_index)` pair.

Fix: make each `replicate_index` unique within its group.

### `Rows with the same design must share one replicate_group`

Replicate-aware duplicate rows are allowed only when they are explicitly grouped.

Fix: put repeated measurements of the same design in one shared `replicate_group`, or remove the duplicate design row.

## 🎯 Objective-State Errors

### `status='observed' but objective ... is blank`

The row says the experiment has been observed, but no result is present.

Fix: enter the objective value, or change the row back to `suggested`.

For multi-objective campaigns, every observed row must contain all configured objective values. Partial objective rows are not supported in v1.1.

### `status='suggested' but objective ... is filled`

A suggested row already has a result value.

Fix: use `mark_observed()` to perform the transition, or manually set `status=observed` only if the rest of the row is valid.

For multi-objective campaigns, suggested rows must leave every objective column blank until all coupled objective values are available.

### `Cannot mark row '...' observed because status is 'observed'`

The row already has a result.

Fix: if that result is wrong, replace it with `campaign.correct_observation(row_id, value, reason="...")` or `bo-forge correct-observation`. Editing the CSV by hand makes a provenance-managed campaign refuse to load.

### `objective_value is not valid for multi-objective campaign logs`

The single-value transition path is only for single-objective campaigns.

Fix: pass objective values keyed by name:

```python
campaign.mark_observed(
    row_id="...",
    objective_values={"yield_score": 71.2, "waste_score": 13.4},
)
```

With the CLI, repeat `--objective` once per objective:

```bash
bo-forge mark-observed ... --objective yield_score=71.2 --objective waste_score=13.4
```

### `Cannot generate new suggestions while unresolved status='suggested' rows exist`

BO Forge refuses to suggest more experiments while there is an outstanding suggestion.

Fix: run that experiment and call `mark_observed()`. If the run failed or will not happen, close it with `campaign.withdraw_suggestion(row_id, reason="...")` or `bo-forge withdraw`. You can also use review decisions when review is enabled. `review_status=rejected` and `review_status=deferred` rows do not block new suggestions.

### `Row '...' violates constraint`

The row is structurally valid, but the configured feasibility rules reject its variable values.

Fix: change the row values or update the constraint if the campaign definition is wrong. Constraints apply to all rows, including `manual`, `sobol`, `random`, `log_ei`, `qlog_ei`, `qlog_nei`, and `cost_log_ei`.

### `Could not generate enough feasible, non-duplicate suggestions`

BO Forge exhausted its bounded retry loop while filtering infeasible, exact-duplicate, or near-duplicate candidates.
The acquisition optimizer does not see constraints, so after repeated rejections
BO Forge scores a bounded Sobol pool of feasible candidates instead. This error
means that pool also had no candidate passing every check.

Fix: check whether constraints are too restrictive, whether the feasible design space is exhausted, or whether `bo.min_normalized_distance` is too large.

### `remaining budget may be too small`

The cost-aware suggestion loop could not find enough feasible candidates within the remaining budget.

Fix: check `campaign.cost_summary()`, the configured `cost.budget`, and the cost expression. Observed rows consume actual cost when present; accepted pending suggestions reserve estimated cost.

Initial-design failures also report `minimum_rejected_candidate_cost` and
`available_for_next_candidate` when candidates were rejected by the budget.

### `Campaign log changed after it was loaded`

Another process changed the CSV after the current `CampaignSession` or app
loaded it. BO Forge rejects the stale mutation instead of overwriting newer
campaign state.

Fix: reload the campaign, inspect the latest rows, then retry the intended
append, review, or observation transition.

The same protection applies to suggestion generation. If the config or log
changes while an app/API dry-run is optimizing candidates, BO Forge discards
the result instead of staging candidates computed from an older snapshot.

### `Campaign log ... is busy`

Another same-machine BO Forge process held the campaign log mutation lock for
longer than the 10-second wait limit.

Fix: wait for the other write to finish and retry. Do not remove lock files or
edit the CSV during an active write. BO Forge does not coordinate writers on
different hosts sharing a network filesystem, or processes running as different
operating-system accounts on one machine, because each account has its own lock
directory.

### `Staged batch is stale`

The API stage was created from config/log bytes that are no longer current, or
an append returned an error after the log changed and retry safety could not be
proven.

Fix: inspect the current campaign log and generate a new dry-run batch. Do not
retry the stale stage.

## 🔢 Numeric And Bounds Errors

### `non-numeric value for variable`

A variable cell contains text or an empty value.

Fix: enter a numeric value in original user units.

For `categorical` variables, use one of the exact configured labels instead.

### `variable ... outside bounds`

A CSV variable value falls outside the YAML bounds.

Fix: correct the CSV value or widen the YAML bounds if the campaign definition was wrong.

### `non-numeric objective`

An observed objective cell contains text.

Fix: replace it with a numeric result.

### `negative value for column 'cost_estimate'`

Cost columns must be finite and non-negative.

Fix: correct the cost value, or leave `cost_actual` blank until the experiment has been run.

### `cost_estimate inconsistent with cost expression`

A filled `cost_estimate` does not match the deterministic YAML `cost.expression`.

Fix: update `cost_estimate` to the expression result for that row, or leave realised deviations in `cost_actual`.

### `objective_std` or `objective_sem` is blank/NaN

For single-replicate groups, BO Forge reports `objective_std = NaN` and `objective_sem = NaN` by definition.

Fix: add more observed rows to the same `replicate_group` if you need a group-level standard deviation or SEM.

## ✅ Fast Validation Check

Run this from the repository root:

```python
from bo_forge import CampaignConfig, load_campaign_log, validate_campaign_data

config = CampaignConfig.from_yaml("configs/01_simple_2d_maximise_logei.yaml")
df = load_campaign_log("examples/01_simple_2d_maximise_logei_campaign_log.csv", config)
validate_campaign_data(config, df)
```

No output means the config and log passed validation.
