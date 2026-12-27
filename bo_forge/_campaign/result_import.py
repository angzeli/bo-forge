"""All-or-nothing import of experiment results from a CSV into a campaign log."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from bo_forge._campaign.log_schema import _is_blank, _validate_structural_log
from bo_forge._campaign.row_changes import _require_v2_ledger, _text_frame
from bo_forge.config import CampaignConfig, VariableConfig
from bo_forge.errors import LogValidationError, LogWriteError
from bo_forge.io import format_csv_float
from bo_forge.logs import (
    _apply_observation,
    _assert_expected_log_fingerprint,
    _campaign_log_lock,
    _canonical_log_path,
    _parse_actual_cost,
    _validate_mark_observed_transition,
    _write_campaign_log,
    load_campaign_log,
)
from bo_forge.validation import canonical_columns, next_iteration, validate_campaign_data

# Spreadsheets save rounded numbers, so a re-saved design may differ in its last digits.
_DESIGN_TOLERANCE = 1e-6


def import_results(
    log_path: str | Path,
    results_path: str | Path,
    *,
    config: CampaignConfig,
    apply: bool = False,
    expected_log_fingerprint: str | None = None,
) -> pd.DataFrame:
    """Return what each results row does to the log, writing every row only with apply=True."""
    path = _canonical_log_path(log_path)
    results = _read_results(Path(results_path).expanduser(), config)
    with _campaign_log_lock(path):
        expected_managed = _assert_expected_log_fingerprint(path, expected_log_fingerprint)
        _require_v2_ledger(path, "import_results", allow_unmanaged=True)
        plan = _ImportPlan(config, _text_frame(load_campaign_log(path, config)))
        for line, row in results.iterrows():
            plan.add_row(int(line), row.to_dict())
        df = plan.updated_log()
        changed = plan.row_ids("fill") + plan.row_ids("add")
        if apply:
            if not changed:
                raise LogWriteError("The results file has no new results to import.")
            _write_campaign_log(
                path,
                df,
                config=config,
                operation="import_results",
                affected_row_ids=changed,
                metadata={
                    "filled_row_count": len(plan.row_ids("fill")),
                    "added_row_count": len(plan.row_ids("add")),
                },
                expected_managed=expected_managed,
            )
    return plan.table(df)


def _read_results(path: Path, config: CampaignConfig) -> pd.DataFrame:
    """Read results as text indexed by file line, without empty lines."""
    try:
        results = pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise LogValidationError(f"Could not read results file '{path}': {exc}") from exc
    results.columns = [str(column).strip() for column in results.columns]
    allowed = canonical_columns(config)
    unsupported = [column for column in results.columns if column not in allowed]
    if unsupported:
        raise LogValidationError(
            f"Results file has unsupported columns: {unsupported}. Expected columns from "
            f"{allowed}."
        )
    results = results.fillna("").map(str.strip)
    results.index = results.index + 2  # The header is line 1.
    results = results.loc[(results != "").any(axis=1)]
    if results.empty:
        raise LogValidationError(f"Results file '{path}' has no rows.")
    missing = [name for name in config.objective_names if name not in results.columns]
    if missing:
        raise LogValidationError(f"Results file is missing objective columns: {missing}.")
    return results


class _ImportPlan:
    """The log being updated, and what each results row does to it."""

    def __init__(self, config: CampaignConfig, df: pd.DataFrame) -> None:
        self.config = config
        self.df = df
        self.iteration = next_iteration(df)
        self.index_by_row_id = {str(row_id): index for index, row_id in df["row_id"].items()}
        self.actions: list[tuple[str, str]] = []
        self.new_rows: list[dict[str, object]] = []
        self.assigned_lines: dict[str, int] = {}

    def add_row(self, line: int, row: dict[str, str]) -> None:
        row_id = row.get("row_id", "")
        if row_id and row_id in {seen for _, seen in self.actions}:
            raise LogValidationError(f"Results line {line}: row_id '{row_id}' is repeated.")
        objectives = self._objectives(line, row)
        if row_id in self.index_by_row_id:
            self._use_logged_row(line, row_id, row, objectives)
        else:
            self._add_manual_row(line, row_id, row, objectives)

    def _objectives(self, line: int, row: dict[str, str]) -> dict[str, float]:
        """Return every objective, or nothing when the row has no result yet."""
        blank = [name for name in self.config.objective_names if not row[name]]
        if len(blank) == len(self.config.objective_names):
            return {}
        if blank:
            raise LogValidationError(
                f"Results line {line}: objective(s) {blank} are blank. Fill in every "
                "objective, or none if the run is not finished."
            )
        return {name: _number(line, name, row[name]) for name in self.config.objective_names}

    def _use_logged_row(
        self, line: int, row_id: str, row: dict[str, str], objectives: dict[str, float],
    ) -> None:
        index = self.index_by_row_id[row_id]
        self._check_design(line, row_id, index, row)
        cost = row.get("cost_actual", "")
        if not objectives:
            self.actions.append(("skip", row_id))
            return
        if self.df.at[index, "status"] == "observed":
            self._check_recorded_result(line, row_id, index, objectives, cost)
            self.actions.append(("skip", row_id))
            return
        cost_text = _parse_actual_cost(row_id, _number(line, "cost_actual", cost)) if cost else None
        _validate_mark_observed_transition(
            self.df,
            index=index,
            row_id=row_id,
            objective_columns=self.config.objective_names,
            actual_cost_text=cost_text,
        )
        _apply_observation(
            self.df, index=index, objective_values=objectives, actual_cost_text=cost_text,
        )
        self.actions.append(("fill", row_id))

    def _check_design(
        self, line: int, row_id: str, index: object, row: dict[str, str],
    ) -> None:
        names = [name for name in ("stage", "replicate_group") if name in self.df.columns]
        differs = [name for name in names
                   if row.get(name) and row[name] != str(self.df.at[index, name])]
        differs += [
            variable.name for variable in self.config.variables
            if row.get(variable.name) and not _same_design_value(
                line, variable, row[variable.name], self.df.at[index, variable.name],
            )
        ]
        if differs:
            name = differs[0]
            logged = self.df.at[index, name]
            raise LogValidationError(
                f"Results line {line}: '{name}' is {row[name]}, but row '{row_id}' in the "
                f"log has {'no value' if _is_blank(logged) else logged}. Check that the "
                "result belongs to this row."
            )

    def _check_recorded_result(
        self, line: int, row_id: str, index: object, objectives: dict[str, float], cost: str,
    ) -> None:
        given = dict(objectives)
        if cost:
            given["cost_actual"] = _number(line, "cost_actual", cost)
        for column, value in given.items():
            logged = self.df.at[index, column]
            if _is_blank(logged) or not math.isclose(float(logged), value):
                raise LogValidationError(
                    f"Results line {line}: row '{row_id}' already records {column}="
                    f"{logged or 'blank'}, not {format_csv_float(value)}. Use "
                    "correct-observation to change a recorded result."
                )

    def _add_manual_row(
        self, line: int, row_id: str, row: dict[str, str], objectives: dict[str, float],
    ) -> None:
        label = f"row_id '{row_id}' is not in the log and" if row_id else "the row"
        if not objectives:
            raise LogValidationError(f"Results line {line}: {label} has no result.")
        added: dict[str, object] = dict.fromkeys(self.df.columns, "")
        # Keep values for variables the stage does not use, so validation refuses the row.
        added |= {name: row.get(name, "") for name in self.config.variable_names}
        for variable in self._active_variables(row):
            value = row.get(variable.name, "")
            if not value:
                raise LogValidationError(
                    f"Results line {line}: {label} has no value for '{variable.name}'."
                )
            if variable.type != "categorical":
                value = format_csv_float(_number(line, variable.name, value))
            added[variable.name] = value
        if not row_id:
            row_id = f"manual-{self.iteration}-{len(self.new_rows) + 1}"
            self.assigned_lines[row_id] = line
        added |= {name: format_csv_float(value) for name, value in objectives.items()}
        added |= {"row_id": row_id, "iteration": self.iteration,
                  "status": "observed", "source": "manual"}
        if self.config.is_structured_campaign:
            added["stage"] = row.get("stage", "")
        if self.config.review.enabled:
            added["review_status"] = "accepted"
        if self.config.replicates.enabled:
            added["replicate_group"] = row.get("replicate_group", "") or row_id
            added["replicate_index"] = row.get("replicate_index", "") or 0
        if row.get("cost_actual"):
            added["cost_actual"] = _parse_actual_cost(
                row_id, _number(line, "cost_actual", row["cost_actual"]),
            )
        self.new_rows.append(added)
        self.actions.append(("add", row_id))

    def _active_variables(self, row: dict[str, str]) -> list[VariableConfig]:
        if not self.config.is_structured_campaign:
            return list(self.config.variables)
        # An unknown stage is left for campaign validation to report.
        active = {name for stage in self.config.stages if stage.name == row.get("stage")
                  for name in stage.variables}
        return [variable for variable in self.config.variables if variable.name in active]

    def updated_log(self) -> pd.DataFrame:
        """Return the validated log, naming the results line when a new row is refused."""
        added = pd.DataFrame(self.new_rows, columns=self.df.columns, dtype=object)
        df = added if self.df.empty else pd.concat([self.df, added], ignore_index=True)
        try:
            _validate_structural_log(df)
            validate_campaign_data(self.config, df)
        except LogValidationError as exc:
            for row_id, line in self.assigned_lines.items():
                if f"'{row_id}'" in str(exc):
                    raise LogValidationError(f"Results line {line}: {exc}") from exc
            raise
        return df

    def row_ids(self, action: str) -> list[str]:
        return [row_id for name, row_id in self.actions if name == action]

    def table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return one row per results row, in file order, with its values after the import."""
        columns = [*(["stage"] if self.config.is_structured_campaign else []),
                   *self.config.variable_names, *self.config.objective_names,
                   *(["cost_actual"] if self.config.cost is not None else [])]
        rows = df.set_index(df["row_id"].astype(str))[columns]
        result = rows.loc[[row_id for _, row_id in self.actions]].reset_index()
        result.insert(0, "action", [action for action, _ in self.actions])
        return result


def _number(line: int, column: str, text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise LogValidationError(f"Results line {line}: '{column}' is not a number: {text!r}.")
    return value


def _same_design_value(line: int, variable: VariableConfig, value: str, logged: object) -> bool:
    if variable.type == "categorical" or _is_blank(logged):
        return value == str(logged)
    return math.isclose(
        _number(line, variable.name, value), float(logged),
        rel_tol=_DESIGN_TOLERANCE, abs_tol=_DESIGN_TOLERANCE * _range(variable),
    )


def _range(variable: VariableConfig) -> float:
    if variable.lower is None or variable.upper is None:
        return 0.0
    return float(variable.upper) - float(variable.lower)
