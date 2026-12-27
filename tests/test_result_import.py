"""All-or-nothing results import: matching rows are filled, other rows are added."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bo_forge._campaign import provenance as io
from bo_forge.cli import run
from bo_forge.errors import BOForgeError, LogConflictError, LogValidationError
from bo_forge.session import CampaignSession
from tests._cli_support import (
    base_args,
    write_cost_review_config,
    write_mixed_config,
    write_multi_objective_cost_config,
    write_replicate_config,
)
from tests.test_row_changes import as_schema_v1, snapshot, start

ROOT = Path(__file__).parents[1]


def results(tmp_path, text):
    path = tmp_path / "results.csv"
    path.write_text(text, encoding="utf-8")
    return path


def structured(tmp_path):
    config = tmp_path / "campaign.yaml"
    config.write_bytes((ROOT / "configs/13_structured_campaign_core.yaml").read_bytes())
    return CampaignSession.initialize(config, tmp_path / "campaign.csv")


def test_import_fills_matching_rows_and_adds_the_rest(tmp_path):
    session, (first, second) = start(tmp_path)
    source = results(tmp_path, f"row_id,x,score\n{first},,71.2\n,0.5,10\nlab-7,0.25,3.5\n")
    before = snapshot(tmp_path)

    preview = session.import_results(source)

    assert preview["action"].tolist() == ["fill", "add", "add"]
    assert preview["row_id"].tolist() == [first, "manual-1-1", "lab-7"]
    assert snapshot(tmp_path) == before
    assert session.pending_suggestions()["row_id"].tolist() == [first, second]

    imported = session.import_results(source, apply=True)

    pd.testing.assert_frame_equal(imported, preview)
    df = session.df.set_index("row_id")
    assert df.loc[[first, "manual-1-1", "lab-7"], "score"].astype(float).tolist() == [71.2, 10, 3.5]
    assert df.loc[["manual-1-1", "lab-7"], "source"].tolist() == ["manual", "manual"]
    assert df.loc[first, "source"] == "sobol"
    assert df.loc[second, "status"] == "suggested"
    event = io.load_manifest(session.log_path)["events"][-1]
    assert event["operation"] == "import_results"
    assert event["affected_row_ids"] == [first, "manual-1-1", "lab-7"]
    assert event["metadata"] == {"filled_row_count": 1, "added_row_count": 2}
    # The rows that were already there keep their exact text apart from the result.
    old, new = (text.decode().splitlines() for text in
                (before["campaign.csv"], session.log_path.read_bytes()))
    assert new[2] == old[2]
    assert new[1] == old[1].replace(",suggested,", ",observed,").replace(",,,,", ",71.2,,,", 1)


def test_past_experiments_can_start_a_campaign(tmp_path):
    session = CampaignSession.initialize(
        write_mixed_config(tmp_path / "campaign.yaml"), tmp_path / "campaign.csv",
    )
    names = session.config.variable_names
    values = {variable.name: [variable.values[0], variable.values[-1]]
              if variable.values else [variable.lower, variable.upper]
              for variable in session.config.variables}
    source = tmp_path / "history.csv"
    # A byte order mark and trailing empty rows are what Excel writes.
    pd.DataFrame({**values, session.config.objective.name: [1.5, 2.5]}).to_csv(
        source, index=False, encoding="utf-8-sig",
    )
    with source.open("a") as handle:
        handle.write("," * len(names) + "\n\n")

    session.import_results(source, apply=True)

    assert session.observed_data()["row_id"].tolist() == ["manual-0-1", "manual-0-2"]
    assert len(session.suggest_next(batch_size=1)) == 1


def test_exported_suggestions_can_be_filled_in_and_imported_repeatedly(tmp_path):
    session, (first, second) = start(tmp_path)
    sheet = session.df.astype(object)
    # Spreadsheets save rounded numbers; the logged design must win.
    sheet["x"] = [f"{float(value):.9g}" for value in sheet["x"]]
    sheet.loc[0, "score"] = 4
    source = tmp_path / "sheet.csv"
    sheet.to_csv(source, index=False)
    designs = session.df["x"].tolist()

    assert session.import_results(source, apply=True)["action"].tolist() == ["fill", "skip"]
    sheet.loc[1, "score"] = 5
    sheet.to_csv(source, index=False)
    assert session.import_results(source, apply=True)["action"].tolist() == ["skip", "fill"]

    assert session.df["score"].astype(float).tolist() == [4, 5]
    assert session.df["x"].tolist() == designs
    assert session.df["row_id"].tolist() == [first, second]
    with pytest.raises(BOForgeError, match="no new results"):
        session.import_results(source, apply=True)


@pytest.mark.parametrize("text,message", [
    ("row_id,x,score\n{first},,1\n,0.5,abc\n", "line 3: 'score' is not a number: 'abc'"),
    ("row_id,x,score\n{first},,1\n,5,2\n", "line 3: Row 'manual-1-1' has variable 'x' outside"),
    ("row_id,x,score\n{first},,1\n,,2\n", "line 3: the row has no value for 'x'"),
    ("row_id,x,score\n{first},,1\n,0.5,\n", "line 3: the row has no result"),
    ("row_id,score\n{first},1\ntypo,2\n", "line 3: row_id 'typo' is not in the log and has no"),
    ("row_id,x,score\n{first},,1\n{first},,2\n", "line 3: row_id '.*' is repeated"),
    ("row_id,x,score\n{first},0.9999,1\n", "line 2: 'x' is 0.9999, but row"),
    ("x,score\n0.5,1\n0.5,2\n", "have the same design"),
    ("row_id,x,score,notes\n{first},,1,ok\n", r"unsupported columns: \['notes'\]"),
    ("row_id,x\n{first},0.5\n", r"missing objective columns: \['score'\]"),
    ("row_id,x,score\n", "has no rows"),
    ("", "Could not read results file"),
])
@pytest.mark.parametrize("apply", [False, True])
def test_one_bad_row_stops_the_whole_import(tmp_path, text, message, apply):
    session, (first, _) = start(tmp_path)
    source = results(tmp_path, text.format(first=first))
    before = snapshot(tmp_path)

    with pytest.raises(LogValidationError, match=message):
        session.import_results(source, apply=apply)
    assert snapshot(tmp_path) == before


def test_recorded_and_withdrawn_rows_are_not_overwritten(tmp_path):
    session, (first, second) = start(tmp_path)
    session.mark_observed(first, 712)
    session.withdraw_suggestion(second, reason="Failed")
    before = session.log_path.read_bytes()

    with pytest.raises(BOForgeError, match="already records score=712, not 71.2.*correct-obs"):
        session.import_results(results(tmp_path, f"row_id,score\n{first},71.2\n"), apply=True)
    with pytest.raises(BOForgeError, match="status is 'withdrawn'"):
        session.import_results(results(tmp_path, f"row_id,score\n{second},5\n"), apply=True)
    assert session.log_path.read_bytes() == before


def test_import_respects_review_and_records_cost(tmp_path):
    session = CampaignSession.initialize(
        write_cost_review_config(tmp_path / "campaign.yaml"), tmp_path / "campaign.csv",
    )
    session.append_suggestions(session.suggest_next(batch_size=1))
    row_id = session.df["row_id"].iloc[0]
    source = results(tmp_path, f"row_id,x,score,cost_actual\n{row_id},,1,2.5\n,0.5,2,1.5\n")
    with pytest.raises(BOForgeError, match="review_status is 'pending'"):
        session.import_results(source, apply=True)

    session.review_suggestion(row_id, "accept")
    session.import_results(source, apply=True)

    assert session.df["review_status"].tolist() == ["accepted", "accepted"]
    costs = dict(session.cost_summary().itertuples(index=False))
    assert costs["total_observed_cost"] == 4


def test_multi_objective_rows_need_every_objective(tmp_path):
    session, (row_id,) = start(tmp_path, write_multi_objective_cost_config, rows=1)
    header = "row_id,temperature,yield_score,waste_score\n"
    with pytest.raises(LogValidationError, match=r"line 2: objective\(s\) \['waste_score'\]"):
        session.import_results(results(tmp_path, f"{header}{row_id},,60,\n"))

    session.import_results(results(tmp_path, f"{header}{row_id},,60,12\n,55,70,9\n"), apply=True)

    assert len(session.pareto_front()) == 1
    assert len(session.observed_data()) == 2


def test_repeats_of_one_design_share_a_replicate_group(tmp_path):
    session, _ = start(tmp_path, write_replicate_config)
    names = ",".join(session.config.variable_names)
    design = ",".join(str(session.df[name].iloc[0]) for name in session.config.variable_names)
    group = session.df["replicate_group"].iloc[0]
    objective = session.config.objective.name
    source = results(
        tmp_path, f"replicate_group,replicate_index,{names},{objective}\n{group},1,{design},2\n",
    )

    session.import_results(source, apply=True)

    assert session.df["replicate_group"].tolist().count(group) == 2


def test_structured_rows_use_the_variables_of_their_stage(tmp_path):
    session = structured(tmp_path)
    stage = session.config.stages[0]
    active = [variable for variable in session.config.variables
              if variable.name in stage.variables]
    row = {variable.name: variable.values[0] if variable.values else variable.lower
           for variable in active}
    row[session.config.objective.name] = 1.5
    source = tmp_path / "results.csv"
    pd.DataFrame([{"stage": "unknown", **row}]).to_csv(source, index=False)
    with pytest.raises(LogValidationError, match="line 2: .*unknown stage 'unknown'"):
        session.import_results(source, apply=True)

    pd.DataFrame([{"stage": stage.name, **row}]).to_csv(source, index=False)
    session.import_results(source, apply=True)

    assert session.df["stage"].tolist() == [stage.name]
    assert len(session.observed_data()) == 1


def test_added_rows_cannot_fill_variables_their_stage_does_not_use(tmp_path):
    session = structured(tmp_path)
    source = results(
        tmp_path,
        "stage,precursor_ratio,annealing_temperature,electrolyte,activity\nscreen,0.5,500,KOH,1\n",
    )
    before = snapshot(tmp_path)

    with pytest.raises(
        LogValidationError, match="line 2: .*inactive variable 'annealing_temperature'",
    ):
        session.import_results(source, apply=True)
    assert snapshot(tmp_path) == before


def test_a_result_must_name_the_stage_and_group_of_its_logged_row(tmp_path):
    session = structured(tmp_path)
    session.append_suggestions(session.suggest_next(batch_size=1, stage="screen"))
    row_id = session.df["row_id"].iloc[0]
    with pytest.raises(LogValidationError, match="line 2: 'stage' is refine, but row .* screen"):
        session.import_results(results(tmp_path, f"row_id,stage,activity\n{row_id},refine,1\n"))
    session.import_results(
        results(tmp_path, f"row_id,stage,activity\n{row_id},screen,1\n"), apply=True,
    )
    assert session.df["status"].tolist() == ["observed"]

    (tmp_path / "groups").mkdir()
    session, (first, second) = start(tmp_path / "groups", write_replicate_config)
    objective = session.config.objective.name
    with pytest.raises(LogValidationError, match="line 2: 'replicate_group' is"):
        session.import_results(results(
            tmp_path, f"row_id,replicate_group,{objective}\n{first},{second},1\n",
        ))


def test_import_needs_a_current_log_and_a_ledger_that_can_record_it(tmp_path):
    session, (first, second) = start(tmp_path)
    source = results(tmp_path, f"row_id,score\n{first},1\n")
    CampaignSession.from_files(session.config_path, session.log_path).mark_observed(second, 3)
    with pytest.raises(LogConflictError):
        session.import_results(source, apply=True)

    as_schema_v1(session.log_path)
    old = CampaignSession.from_files(session.config_path, session.log_path)
    with pytest.raises(BOForgeError, match="schema-v2"):
        old.import_results(source, apply=True)

    # Without a manifest there is no ledger to update, and the CSV holds the whole result.
    io.manifest_path_for_log(session.log_path).unlink()
    legacy = CampaignSession.from_files(session.config_path, session.log_path)
    legacy.import_results(source, apply=True)
    assert legacy.df["status"].tolist() == ["observed", "observed"]


def test_import_command_previews_then_applies(tmp_path, capsys):
    session, (first, _) = start(tmp_path)
    source = results(tmp_path, f"row_id,x,score\n{first},,1\n,0.5,2\n")
    command = ["import-results", *base_args(session.config_path, session.log_path),
               "--input", str(source)]
    before = snapshot(tmp_path)

    assert run(command) == 0
    out = capsys.readouterr().out
    assert first in out and "manual-1-1" in out
    assert "Preview: 1 to fill, 1 to add, 0 to skip. Nothing was written" in out
    assert snapshot(tmp_path) == before

    assert run([*command, "--apply"]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"Filled 1 and added 1 row(s) in campaign log: {session.log_path}\n"
    assert captured.err == ""
    assert run([*command[:-1], str(tmp_path / "missing.csv")]) == 1
    assert "Could not read results file" in capsys.readouterr().err
