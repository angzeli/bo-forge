"""Ledger-backed changes to rows whose suggestion or result is already recorded."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

from bo_forge._campaign.log_schema import _is_blank, _validate_structural_log
from bo_forge.config import CampaignConfig
from bo_forge.errors import LogWriteError, ProvenanceError
from bo_forge.io import format_csv_float
from bo_forge.logs import (
    _assert_expected_log_fingerprint,
    _campaign_log_lock,
    _canonical_log_path,
    _finite_objective_value,
    _parse_actual_cost,
    _read_csv,
    _write_campaign_log,
)
from bo_forge.validation import validate_campaign_data


def correct_observation(
    log_path: str | Path,
    row_id: str,
    *,
    config: CampaignConfig,
    reason: str,
    objective_value: float | None = None,
    objective_values: Mapping[str, float] | None = None,
    actual_cost: float | None = None,
    expected_log_fingerprint: str | None = None,
) -> None:
    """Replace recorded results on one observed row, keeping the old values in the ledger."""
    reason = _one_line_reason(reason)
    corrected = _corrected_cells(row_id, config, objective_value, objective_values, actual_cost)

    def edit(df: pd.DataFrame) -> dict[str, object]:
        index = _row_index(df, row_id, action="correct", status="observed")
        previous = {
            column: None if _is_blank(df.at[index, column]) else float(df.at[index, column])
            for column in corrected
        }
        changes = {
            column: {"previous": previous[column], "corrected": float(value)}
            for column, value in corrected.items()
            if previous[column] != float(value)
        }
        if not changes:
            raise LogWriteError(f"Row '{row_id}' already records these values.")
        for column in changes:
            df.at[index, column] = corrected[column]
        return {"reason": reason, "changes": changes}

    _change_row(log_path, row_id, config, "correct_observation", expected_log_fingerprint, edit)


def withdraw_suggestion(
    log_path: str | Path,
    row_id: str,
    *,
    config: CampaignConfig,
    reason: str,
    actual_cost: float | None = None,
    expected_log_fingerprint: str | None = None,
) -> None:
    """Close one suggested row that will not get a result, keeping it in the log."""
    reason = _one_line_reason(reason)
    cost_text = _cost_text(row_id, config, actual_cost)

    def edit(df: pd.DataFrame) -> dict[str, object]:
        index = _row_index(df, row_id, action="withdraw", status="suggested")
        df.at[index, "status"] = "withdrawn"
        if cost_text is not None:
            df.at[index, "cost_actual"] = cost_text
        return {"reason": reason, "actual_cost_recorded": cost_text is not None}

    _change_row(log_path, row_id, config, "withdraw_suggestion", expected_log_fingerprint, edit)


def _change_row(
    log_path: str | Path,
    row_id: str,
    config: CampaignConfig,
    operation: str,
    expected_log_fingerprint: str | None,
    edit: Callable[[pd.DataFrame], dict[str, object]],
) -> None:
    """Apply an in-place edit under the log lock and record the metadata it returns."""
    path = _canonical_log_path(log_path)
    with _campaign_log_lock(path):
        expected_managed = _assert_expected_log_fingerprint(path, expected_log_fingerprint)
        _require_v2_ledger(path, operation)
        df = _read_csv(path)
        _validate_structural_log(df)
        validate_campaign_data(config, df)
        df = _text_frame(df)
        metadata = edit(df)
        _validate_structural_log(df)
        validate_campaign_data(config, df)
        _write_campaign_log(
            path,
            df,
            config=config,
            operation=operation,
            affected_row_ids=[row_id],
            metadata=metadata,
            expected_managed=expected_managed,
        )


def _corrected_cells(
    row_id: str,
    config: CampaignConfig,
    objective_value: float | None,
    objective_values: Mapping[str, float] | None,
    actual_cost: float | None,
) -> dict[str, str]:
    """Return replacement CSV text by column; objectives left out keep their value."""
    if objective_value is not None:
        if objective_values is not None:
            raise LogWriteError("Pass either objective_value or objective_values, not both.")
        if config.is_multi_objective:
            raise LogWriteError(
                "objective_value is not valid for multi-objective campaigns; pass "
                "objective_values with the objectives to correct."
            )
        objective_values = {config.objective_names[0]: objective_value}
    objective_values = objective_values or {}
    unknown = sorted(set(objective_values) - set(config.objective_names))
    if unknown:
        raise LogWriteError(
            f"Unknown objective(s) {unknown}. Expected one of {config.objective_names}."
        )
    corrected = {
        name: format_csv_float(_finite_objective_value(row_id, name, value))
        for name, value in objective_values.items()
    }
    cost_text = _cost_text(row_id, config, actual_cost)
    if cost_text is not None:
        corrected["cost_actual"] = cost_text
    if not corrected:
        raise LogWriteError("Nothing to correct: pass an objective value or actual cost.")
    return corrected


def _cost_text(row_id: str, config: CampaignConfig, actual_cost: float | None) -> str | None:
    cost_text = _parse_actual_cost(row_id, actual_cost)
    if cost_text is not None and config.cost is None:
        raise LogWriteError(
            f"Cannot record actual_cost for row '{row_id}' because the campaign has no "
            "cost section."
        )
    return cost_text


def _one_line_reason(reason: str) -> str:
    cleaned = str(reason).strip()
    if not cleaned:
        raise LogWriteError("A reason is required; it is kept in the provenance ledger.")
    if "\n" in cleaned or "\r" in cleaned:
        raise LogWriteError("The reason cannot contain newline characters.")
    return cleaned


def _require_v2_ledger(path: Path, operation: str, *, allow_unmanaged: bool = False) -> None:
    """Refuse campaigns that cannot record this operation, before anything is written."""
    from bo_forge._campaign.provenance import load_manifest

    manifest = load_manifest(path)
    if manifest is None:
        if allow_unmanaged:
            return
        raise ProvenanceError(
            f"{operation} needs a provenance manifest to record what changed and why.",
            reason_code="manifest_required",
            recovery_action="Start tracking this campaign with bo-forge provenance-adopt.",
        )
    if manifest["schema_version"] < 2:
        raise ProvenanceError(
            f"{operation} needs a schema-v2 provenance manifest.",
            reason_code="manifest_schema_unsupported",
            recovery_action="Upgrade this campaign with bo-forge provenance-migrate.",
        )


def _row_index(df: pd.DataFrame, row_id: str, *, action: str, status: str) -> object:
    matches = df.index[df["row_id"].astype(str) == row_id]
    if matches.empty:
        raise LogWriteError(f"Cannot {action} row '{row_id}' because row_id was not found.")
    actual = str(df.at[matches[0], "status"])
    if actual != status:
        raise LogWriteError(
            f"Cannot {action} row '{row_id}' because status is '{actual}', not '{status}'."
        )
    return matches[0]


def _text_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Hold numbers as their CSV text, so setting one cell leaves the others' text alone."""
    return pd.DataFrame({
        column: pd.Series(
            [format_csv_float(value) if isinstance(value, float) else value
             for value in df[column]],
            index=df.index, dtype=object,
        )
        for column in df.columns
    })
