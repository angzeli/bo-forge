"""Campaign creation and mutation commands, including non-writing suggestion previews."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from os.path import expanduser
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from bo_forge._campaign.exports import _publish_export_atomic, _validate_export_destination
from bo_forge._cli.common import _add_config_log_arguments, _load_session
from bo_forge._cli.errors import _CLIOutputError
from bo_forge._cli.output import _print_table, emit
from bo_forge.errors import LogWriteError, SuggestionError

if TYPE_CHECKING:
    from bo_forge.session import CampaignSession


def _register_init_config_command(subparsers: argparse._SubParsersAction) -> None:
    """Register the starter config ahead of init-log, in workflow order."""
    init_config_parser = subparsers.add_parser(
        "init-config",
        help="Write a starter campaign YAML config to edit.",
    )
    init_config_parser.add_argument(
        "--config", required=True, type=Path, help="New campaign YAML config path.",
    )
    init_config_parser.set_defaults(handler=_cmd_init_config)


def _register_init_log_command(subparsers: argparse._SubParsersAction) -> None:
    """Register initialization separately to retain its position after doctor."""
    init_log_parser = subparsers.add_parser(
        "init-log",
        help="Create an empty canonical campaign CSV log and provenance manifest.",
    )
    _add_config_log_arguments(init_log_parser, include_provenance_policy=False)
    init_log_parser.set_defaults(handler=_cmd_init_log)


def _register_mutation_commands(subparsers: argparse._SubParsersAction) -> None:
    """Register explicit campaign suggestion and mutation commands."""
    suggest_parser = subparsers.add_parser("suggest", help="Generate campaign suggestions.")
    _add_config_log_arguments(suggest_parser)
    suggest_parser.add_argument("--batch-size", type=int, help="Override configured batch size.")
    suggest_parser.add_argument(
        "--stage",
        help="Structured campaign stage name for stage-aware suggestions.",
    )
    suggest_parser.add_argument(
        "--context",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Context variable value for contextual campaigns; repeat as needed.",
    )
    suggest_parser.add_argument("--output", type=Path, help="Optional suggestions CSV output path.")
    suggest_parser.add_argument(
        "--append",
        action="store_true",
        help="Append generated suggestions to the canonical campaign log.",
    )
    suggest_parser.set_defaults(handler=_cmd_suggest)

    review_parser = subparsers.add_parser(
        "review",
        help="Accept, reject, or defer one suggested row.",
    )
    _add_config_log_arguments(review_parser)
    review_parser.add_argument("--row-id", required=True, help="Suggested row_id to review.")
    review_parser.add_argument(
        "--decision",
        choices=["accept", "reject", "defer"],
        required=True,
        help="Review decision.",
    )
    review_parser.add_argument("--note", default="", help="Optional one-line review note.")
    review_parser.set_defaults(handler=_cmd_review)

    mark_parser = subparsers.add_parser(
        "mark-observed",
        help="Mark one pending suggestion as observed.",
    )
    _add_config_log_arguments(mark_parser)
    mark_parser.add_argument("--row-id", required=True, help="Suggested row_id to mark observed.")
    mark_parser.add_argument(
        "--objective-value",
        type=float,
        help="Observed objective value in user-facing units.",
    )
    mark_parser.add_argument(
        "--objective",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Observed multi-objective value; repeat once per objective.",
    )
    mark_parser.add_argument(
        "--actual-cost",
        type=float,
        help="Optional observed experiment cost for cost-aware campaigns.",
    )
    mark_parser.set_defaults(handler=_cmd_mark_observed)
    _register_row_change_commands(subparsers)


def _register_row_change_commands(subparsers: argparse._SubParsersAction) -> None:
    """Register changes to rows that are already in the log."""
    correct_parser = subparsers.add_parser(
        "correct-observation",
        help="Correct a recorded result and keep the old value in the ledger.",
    )
    _add_config_log_arguments(correct_parser)
    correct_parser.add_argument("--row-id", required=True, help="Observed row_id to correct.")
    correct_parser.add_argument(
        "--objective-value", type=float, help="Correct objective value in user-facing units.",
    )
    correct_parser.add_argument(
        "--objective",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Correct multi-objective value; repeat for each objective to change.",
    )
    correct_parser.add_argument(
        "--actual-cost", type=float, help="Correct experiment cost for cost-aware campaigns.",
    )
    correct_parser.add_argument(
        "--reason", required=True, help="One-line reason kept in the provenance ledger.",
    )
    correct_parser.set_defaults(handler=_cmd_correct_observation)

    withdraw_parser = subparsers.add_parser(
        "withdraw",
        help="Close a suggested run that will not get a result.",
    )
    _add_config_log_arguments(withdraw_parser)
    withdraw_parser.add_argument("--row-id", required=True, help="Suggested row_id to close.")
    withdraw_parser.add_argument(
        "--actual-cost", type=float, help="Cost already spent, counted against the budget.",
    )
    withdraw_parser.add_argument(
        "--reason", required=True, help="One-line reason kept in the provenance ledger.",
    )
    withdraw_parser.set_defaults(handler=_cmd_withdraw)

    import_parser = subparsers.add_parser(
        "import-results",
        help="Preview or import experiment results from a CSV.",
    )
    _add_config_log_arguments(import_parser)
    import_parser.add_argument(
        "--input", required=True, type=Path, help="Results CSV to read.",
    )
    import_parser.add_argument(
        "--apply", action="store_true", help="Write the results instead of previewing them.",
    )
    import_parser.set_defaults(handler=_cmd_import_results)


def _cmd_init_config(args: argparse.Namespace) -> int:
    from bo_forge._cli.starter_config import EXAMPLE_CONFIGS_URL, STARTER_CONFIG_YAML

    config_path = Path(expanduser(args.config))
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive creation: a config a campaign already depends on is never replaced.
            handle = config_path.open("x", encoding="utf-8")
        except FileExistsError as exc:
            raise _CLIOutputError(f"Config file already exists: {config_path}") from exc
        with handle:
            handle.write(STARTER_CONFIG_YAML)
    except OSError as exc:
        raise _CLIOutputError(f"Could not write config file {config_path}: {exc}") from exc
    print(f"Created starter campaign config: {config_path}")
    print("Edit the objective and variables, then create the campaign log:")
    log_path = config_path.with_suffix(".csv")
    print(f"  bo-forge init-log --config {config_path} --log {log_path}")
    print(f"More example configs: {EXAMPLE_CONFIGS_URL}")
    return 0


def _cmd_init_log(args: argparse.Namespace) -> int:
    from bo_forge._campaign.provenance import manifest_path_for_log
    from bo_forge.session import CampaignSession

    campaign = CampaignSession.initialize(args.config, args.log)
    print(f"Created empty campaign log: {campaign.log_path}")
    print(f"Created provenance manifest: {manifest_path_for_log(campaign.log_path)}")
    return 0


def _cmd_suggest(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    if args.output is not None:
        try:
            _validate_export_destination(
                expanduser(args.output), campaign.config_path, campaign.log_path,
            )
        except OSError as exc:
            raise _CLIOutputError(str(exc)) from exc
    context_values = _parse_context_values(args.context)
    suggestions = campaign.suggest_next(
        batch_size=args.batch_size,
        stage=args.stage,
        context_values=context_values,
    )

    _print_contextual_replicate_fallback_note(campaign, suggestions)

    if getattr(args, "format", "text") == "json":
        emit(args, suggestions)
        return 0

    print(f"Generated {len(suggestions)} suggestion(s).")
    if args.output is None:
        _print_table(suggestions)
    else:
        output_path = _write_csv(suggestions, args.output, campaign)
        print(f"Wrote suggestions CSV: {output_path}")

    if args.append:
        campaign.append_suggestions(suggestions)
        print(f"Appended suggestions to campaign log: {args.log}")
    return 0


def _print_contextual_replicate_fallback_note(
    campaign: CampaignSession,
    suggestions: pd.DataFrame,
) -> None:
    config = campaign.config
    if (
        config.context is None
        or not config.replicates.enabled
        or config.replicates.suggestion_policy != "uncertain_best"
        or suggestions.empty
        or suggestions["source"].isin({"sobol", "random"}).any()
    ):
        return
    existing_groups = set(campaign.df["replicate_group"].astype(str))
    selected_repeat = suggestions["replicate_group"].astype(str).isin(existing_groups).any()
    if not selected_repeat:
        print(
            "Note: No active repeat was selected for the requested context; "
            "BO Forge returned context-fixed exploration suggestions.",
            file=sys.stderr,
        )


def _parse_context_values(items: Sequence[str]) -> dict[str, str] | None:
    if not items:
        return None
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SuggestionError(
                f"Malformed --context value '{item}'. Expected NAME=VALUE."
            )
        name, raw_value = item.split("=", 1)
        name = name.strip()
        if not name:
            raise SuggestionError(
                f"Malformed --context value '{item}'. Context variable name is blank."
            )
        if name in parsed:
            raise SuggestionError(f"Duplicate --context value for variable '{name}'.")
        parsed[name] = raw_value
    return parsed


def _cmd_review(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    campaign.review_suggestion(args.row_id, args.decision, args.note)
    print(
        f"Reviewed row {args.row_id} as {args.decision} in campaign log: {args.log}"
    )
    return 0


def _cmd_mark_observed(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    objective_values = _parse_cli_objective_values(args.objective)
    if args.objective_value is not None and objective_values:
        raise LogWriteError("Pass either --objective-value or --objective, not both.")
    if campaign.config.is_multi_objective:
        if args.objective_value is not None:
            raise LogWriteError(
                "--objective-value is not valid for multi-objective campaigns; "
                "use repeated --objective name=value arguments."
            )
        if args.actual_cost is not None and campaign.config.cost is None:
            raise LogWriteError("--actual-cost requires a config with a cost section.")
        campaign.mark_observed(
            args.row_id,
            objective_values=objective_values,
            actual_cost=args.actual_cost,
        )
    else:
        if objective_values:
            raise LogWriteError(
                "--objective is not valid for single-objective campaigns; use --objective-value."
            )
        campaign.mark_observed(
            args.row_id,
            objective_value=args.objective_value,
            actual_cost=args.actual_cost,
        )
    print(f"Marked row {args.row_id} as observed in campaign log: {args.log}")
    return 0


def _cmd_correct_observation(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    campaign.correct_observation(
        args.row_id,
        objective_value=args.objective_value,
        objective_values=_parse_cli_objective_values(args.objective) or None,
        actual_cost=args.actual_cost,
        reason=args.reason,
    )
    print(f"Corrected row {args.row_id} in campaign log: {args.log}")
    return 0


def _cmd_withdraw(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    campaign.withdraw_suggestion(args.row_id, actual_cost=args.actual_cost, reason=args.reason)
    print(f"Withdrew row {args.row_id} in campaign log: {args.log}")
    return 0


def _cmd_import_results(args: argparse.Namespace) -> int:
    campaign = _load_session(args)
    table = campaign.import_results(args.input, apply=args.apply)
    fill, add, skip = (int((table["action"] == name).sum()) for name in ("fill", "add", "skip"))
    if args.apply:
        print(f"Filled {fill} and added {add} row(s) in campaign log: {args.log}")
        return 0
    _print_table(table)
    print(f"Preview: {fill} to fill, {add} to add, {skip} to skip. "
          "Nothing was written; add --apply to import.")
    return 0


def _write_csv(df: pd.DataFrame, path: Path, campaign: CampaignSession) -> Path:
    try:
        output_path = Path(expanduser(path))
        _validate_export_destination(output_path, campaign.config_path, campaign.log_path)
        _publish_export_atomic(
            output_path,
            lambda prepared: df.to_csv(prepared, index=False),
            prefix=".suggestions-",
            config_path=campaign.config_path,
            log_path=campaign.log_path,
        )
    except OSError as exc:
        raise _CLIOutputError(f"Could not write suggestions CSV '{path}': {exc}") from exc
    return path


def _parse_cli_objective_values(values: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for item in values:
        if "=" not in item:
            raise LogWriteError(
                f"Malformed --objective value '{item}'. Expected NAME=VALUE."
            )
        name, raw_value = item.split("=", 1)
        name = name.strip()
        if not name:
            raise LogWriteError(
                f"Malformed --objective value '{item}'. Objective name is blank."
            )
        if name in parsed:
            raise LogWriteError(f"Duplicate --objective value for objective '{name}'.")
        try:
            parsed_value = float(raw_value)
        except ValueError as exc:
            raise LogWriteError(
                f"Objective value for '{name}' must be numeric: value={raw_value!r}."
            ) from exc
        if not math.isfinite(parsed_value):
            raise LogWriteError(
                f"Objective value for '{name}' must be finite: value={raw_value!r}."
            )
        parsed[name] = parsed_value
    return parsed
