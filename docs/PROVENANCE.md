# Campaign Provenance

BO Forge can initialize a campaign with a versioned provenance manifest while
keeping the YAML configuration and CSV log as the campaign source data.

## Managed And Legacy Campaigns

Create a managed campaign with:

```bash
bo-forge init-log --config configs/my_campaign.yaml --log work/my_campaign.csv
```

The command creates both `work/my_campaign.csv` and
`work/my_campaign.csv.manifest.json`. It refuses to overwrite either file. Campaigns
created in Streamlit use the same initialization path.

If loading a newly initialized session fails, cleanup removes only files still
matching the exact initialization bytes. A later writer's committed state is preserved.

Existing CSV campaigns without a manifest remain legacy campaigns. They load, suggest,
append, review, observe, report, and plot as before under the default `compatible`
resume policy. BO Forge does not silently create a manifest for them. Explicit adoption
starts tracking at the current state and records that earlier history is unknown.

Manifest presence identifies a managed campaign. Keep the CSV and its manifest together
when moving, restoring, or backing up a campaign. A newly loaded CSV whose sidecar was
deleted or omitted is indistinguishable from a genuine legacy campaign
under compatible loading. Use `provenance_policy="required"` whenever sidecar absence
must fail closed:

```python
campaign = CampaignSession.from_files(
    "configs/my_campaign.yaml",
    "work/my_campaign.csv",
    provenance_policy="required",
)
```

The CLI equivalent is `--require-provenance`; Streamlit exposes a `Require provenance
manifest` toggle. `CampaignSession.initialize()` always returns a managed session using
the required policy, and `reload()` preserves the session's selected policy. A present
manifest is always enforced under either policy; there is no ignore-invalid-manifest
mode.

After another process appends, reviews, or observes rows, an explicit `reload()` can
refresh a coherent managed session. Until that refresh, mutations from its stale
snapshot remain blocked. Lifecycle changes require a new `CampaignSession.from_files()`
instead; `reload()` does not acknowledge adoption, migration, or config acceptance.

Inspect either kind with:

```bash
bo-forge provenance --config configs/my_campaign.yaml --log work/my_campaign.csv
```

Python callers can use `campaign.provenance_summary()` or the top-level
`provenance_summary(config_path, log_path)` helper.

The ordered summary preserves `provenance_status` and `integrity_status` and adds:

- `resume_status`: `ready`, `legacy`, `recovery_required`, or `blocked`;
- a stable `reason_code` and concrete `recovery_action`;
- semantic config-match state;
- the current environment identity, whether it matches the latest event, and the
  changed environment sections.

Environment differences are informational. They do not block resume and inspection
does not update the manifest.

## Manifest Location And Format

The sidecar is stored beside the canonical log as `<log>.manifest.json`. Supported schema
versions 1 and 2 use UTF-8 JSON with stable key ordering, two-space indentation, and a final newline.
New campaigns use v2; existing v1 campaigns remain readable and mutable without upgrading.
It records:

- an immutable UUID campaign ID and UTC creation/update timestamps;
- relative config and log references, never embedded author-home paths. A config under
  the author home uses a `~/...` reference when its manifest is outside that home;
- the exact config text, its byte SHA-256, and its normalized semantic SHA-256;
- the current log SHA-256 and row count;
- acquisition, model profile, seed, initial-design, sampling, restart, batch, distance,
  and applicable fidelity-optimizer settings;
- deduplicated process environment snapshots;
- an append-only mutation event ledger;
- an optional `pending_transaction` used for interrupted-write recovery.

The semantic config identity is built from the fully parsed configuration, including
defaults and ordered variables, objectives, and stages. Constraint and cost expressions
are represented by canonical expression syntax trees. Comments, YAML formatting, and
mapping-key order can change the byte hash without changing semantic identity. A real
configured-value change changes semantic identity.

## Event Ledger

Schema version 1 records these explicit operations:

- `initialize`;
- `append_suggestions`;
- `review_suggestion`;
- `mark_observed`.

Schema v2 also records `adopt`, `migrate`, `accept_config`, and `fork`. It adds
`origin` (kind, history, baseline hash/count, optional parent) and `archives`.
An adopted ledger begins with `adopt`; a child ledger begins with `fork`. Neither
fabricates historical initialization, suggestion, review, or observation events.

Schema v2 also records these row changes:

- `correct_observation`, with the reason and the previous and corrected value of every
  changed cell;
- `withdraw_suggestion`, with the reason a suggested run was closed without a result;
- `import_results`, with the number of rows filled in and added from a results file.

BO Forge v3.4.4 and earlier do not know these operations and refuse to load a campaign
after its first correction, withdrawal, or import.

Each event has a monotonic sequence, UUID, UTC timestamp, ordered affected row IDs,
previous/resulting log hashes, environment ID, and bounded operation metadata. Dry-run
suggestions, validation, summaries, reports, plots, and other reads do not create events.

Environment snapshots include BO Forge, Python, platform, direct scientific dependency
versions, and Git commit/dirty state when discoverable. Git discovery failures are
recorded as `unknown` and never block a campaign. Environments are deduplicated by a
canonical SHA-256 and are diagnostic snapshots, not complete reproducibility guarantees.

## Managed Mutations And Recovery

Append, review, and observation mutations use the existing canonical log lock. BO Forge
validates the current config, CSV, manifest, expected log fingerprint, and recorded
hashes before writing. It then records a pending transaction, atomically replaces and
post-validates the CSV, and finalizes the event.

Ordinary write or validation failures roll back the CSV and manifest together using
atomic replacement. If rollback cannot restore the CSV, BO Forge retains the recovery
backup and reports its path instead of deleting the last known-good bytes. If the process
is interrupted between replacements, the files can retain a pending transaction.
Read-only provenance inspection reports that state but does not repair it. Ordinary load,
reload, suggestion, report, plot, append, review, and observation operations raise
`ProvenanceRecoveryRequired` when the CSV matches a recoverable pending state. Recovery
must be requested explicitly:

```bash
bo-forge provenance-recover \
  --config configs/my_campaign.yaml \
  --log work/my_campaign.csv \
  --expected-log-fingerprint CURRENT_LOG_SHA256
```

```python
from bo_forge import recover_provenance

summary = recover_provenance(
    "configs/my_campaign.yaml",
    "work/my_campaign.csv",
    expected_log_fingerprint=current_fingerprint,
)
```

Under the canonical campaign lock, explicit recovery:

- finalizes the event when the CSV matches the intended resulting hash;
- cancels the pending transaction when the CSV matches the prior hash;
- fails closed without writing when the CSV matches neither hash.

Recovery never changes YAML or CSV bytes. It only finalizes or cancels the existing
manifest transaction, is idempotent when no transaction is pending, and accepts an
optional expected log fingerprint. Reload the campaign after successful recovery.

Campaign load and managed mutation both fail with `LogConflictError` when current config
or log bytes no longer match the manifest. Byte-only YAML edits are classified
separately from semantic changes, but both remain blocking. Recovery hints distinguish
v2 formatting acceptance from the v1 prerequisite:
restore the recorded YAML, explicitly migrate, then reapply formatting and preview
`provenance-accept-config`. Recover pending transactions before changing config formatting.
For a required manifest missing from an existing legacy campaign, preview `provenance-adopt`
rather than initializing over the existing CSV. No hint authorizes an automatic repair.

`bo-forge provenance` and
the provenance API remain read-only diagnostic paths: they report `mismatch` or
`pending_recovery`, and the CLI exits nonzero until the managed state is finalized and
valid. `ProvenanceError` covers unreadable, malformed, unsupported,
required-but-missing, or path-invalid manifests. Recoverable pending transactions use
the public `ProvenanceRecoveryRequired` subclass of `LogConflictError`.

Stable reason codes are `manifest_required`, `manifest_invalid`,
`manifest_path_mismatch`, `config_bytes_changed_semantics_same`,
`config_semantics_changed`, `log_missing`, `log_hash_changed`,
`log_row_count_changed`, `pending_previous_state`, `pending_resulting_state`, and
`pending_unknown_state`.

## Explicit Lifecycle Operations

All four helpers default to read-only preview. Applying requires a nonempty reason
and the preview's `expected_identities`; config, log, manifest (including absence),
operation, destination, and config changes must still match under the campaign lock.

```python
from bo_forge import adopt_provenance, migrate_provenance, accept_provenance_config, fork_campaign

preview = adopt_provenance("campaign.yaml", "campaign.csv")
adopt_provenance(
    "campaign.yaml", "campaign.csv", apply=True,
    reason="Start tracking the validated existing dataset",
    expected_identities=preview["expected_identities"],
)
```

- **Adoption** refuses every existing manifest, even malformed ones. It records the
  current baseline and a new identity; earlier history is explicitly unknown.
- **Migration** preserves v1 campaign ID, creation time, and all events, archives the
  exact previous manifest, then appends `migrate`. Preview rejects missing or invalid
  initialization row-count metadata before preparing archives. Already-v2 migration
  is a read-only no-op.
- **Formatting acceptance** requires schema v2, unchanged CSV, equal parsed semantics,
  and no pending transaction. It archives the old manifest and exact config snapshot.
  A v1 campaign must be coherent and explicitly migrated before editing its YAML.
- **Forking** takes `destination` and optional `config_changes`, a mapping limited to
  `campaign_name`, `bo`, and `model`. BO/model mappings merge with current settings.
  All other definitions remain equal; existing config and CSV validation still applies.
  Active suggestions and pending reviews must be resolved before forking; rejected
  and deferred rows remain inherited audit data. The destination's parent must
  exist and the destination must not exist, including an empty directory or symlink.
  The child contains `campaign.yaml`, a byte-identical `campaign.csv`, a new manifest,
  and an exact parent-manifest snapshot. Inherited rows keep their IDs, metadata,
  and historical predictions; those predictions were not generated by the child.

Fork directory publication uses atomic no-overwrite rename on the supported macOS/Linux
platforms. Failed preparation can leave a hidden `.preparing-...` directory or an
unreferenced archive; it never publishes a partial destination as a usable campaign.
Source YAML, CSV, and the active manifest remain unchanged on failed lifecycle actions.
Once adoption publishes its manifest, the operation is committed. Failure to remove
the temporary link does not turn that success into an error; a harmless temporary
file may remain.

Archives use `<manifest>.<sha256>.archive.json` or `.yaml` sibling filenames and
read-only file modes. They are content-addressed and never overwritten. Move/back up
the config, CSV, manifest, and **all referenced sibling archives** together, preserving
relative layout. Child lineage inspection uses its captured parent snapshot, so moving
or deleting the original parent does not break the child. It does not recursively browse
parent campaigns. Missing, altered, or symlinked referenced archives fail validation.
Recorded child configuration differences are checked against the captured parent and
child configurations, including semantic preservation of protected definitions.
Filesystem permissions are advisory, not a tamper-proof security boundary.

Older BO Forge versions that only support schema v1 cannot open v2 campaigns. Preserve
archives for evidence; do not replace an active manifest with an old archive to bypass
current hashes. Loaded sessions and staged suggestions become stale after lifecycle
changes even if CSV bytes did not change; reopen with `CampaignSession.from_files()`
before continuing. The Streamlit lifecycle flow reopens the campaign after applying.

## Trust Boundary

The manifest is integrity and lineage metadata. It is not signed, tamper-proof, an
authorization mechanism, or a durable security audit log. Anyone who can modify the
campaign files can potentially modify the manifest as well. Continue to protect working
directories, back up campaign files, avoid unsupported multi-host writes, and follow the
trusted-deployment guidance in [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md) and
[API_SECURITY.md](API_SECURITY.md).
