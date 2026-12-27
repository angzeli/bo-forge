"""Ledger-backed corrections to rows that are already in a managed campaign log."""

from __future__ import annotations

import pytest

from bo_forge._campaign import provenance as io
from bo_forge.cli import run
from bo_forge.errors import LogConflictError, LogWriteError
from bo_forge.session import CampaignSession
from tests._cli_support import (
    base_args,
    write_config,
    write_cost_review_config,
    write_multi_objective_cost_config,
)


def snapshot(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def start(tmp_path, writer=write_config, *, rows=2):
    """Return a managed session with suggested rows, accepted when review is enabled."""
    session = CampaignSession.initialize(
        writer(tmp_path / "campaign.yaml"), tmp_path / "campaign.csv",
    )
    session.append_suggestions(session.suggest_next(batch_size=rows))
    if session.config.review.enabled:
        for row_id in session.df["row_id"]:
            session.review_suggestion(row_id, "accept")
    return session, session.df["row_id"].tolist()


def as_schema_v1(log):
    manifest = io.load_manifest(log)
    manifest.update(schema_version=1)
    del manifest["origin"], manifest["archives"]
    io._write_json_atomic(io.manifest_path_for_log(log), manifest)


def test_correction_replaces_the_value_and_keeps_the_old_one_in_the_ledger(tmp_path):
    session, (first, second) = start(tmp_path)
    # Every row observed, so pandas reads the objective column as numbers.
    session.mark_observed(first, 712)
    session.mark_observed(second, 10)
    before = session.log_path.read_text().splitlines()

    df = session.correct_observation(first, 71.2, reason=" Decimal point typo ")

    assert df.set_index("row_id")["score"].to_dict() == {first: 71.2, second: 10}
    assert float(session.best_observation()["score"].iloc[0]) == 71.2
    after = session.log_path.read_text().splitlines()
    changed = [index for index, line in enumerate(after) if line != before[index]]
    assert changed == [1]
    assert after[1] == before[1].replace(",712,", ",71.2,")
    event = io.load_manifest(session.log_path)["events"][-1]
    assert event["operation"] == "correct_observation"
    assert event["affected_row_ids"] == [first]
    assert event["metadata"] == {
        "reason": "Decimal point typo",
        "changes": {"score": {"previous": 712.0, "corrected": 71.2}},
    }
    reopened = CampaignSession.from_files(
        session.config_path, session.log_path, provenance_policy="required",
    )
    assert reopened.suggest_next(batch_size=1)["status"].tolist() == ["suggested"]


def test_correction_can_change_one_objective_and_add_a_missing_cost(tmp_path):
    session, (row_id,) = start(tmp_path, write_multi_objective_cost_config, rows=1)
    session.mark_observed(row_id, objective_values={"yield_score": 60, "waste_score": 12})

    session.correct_observation(
        row_id, objective_values={"waste_score": 1.2, "yield_score": 60}, actual_cost=3,
        reason="Read from the wrong column",
    )

    row = session.df.iloc[0]
    assert (float(row["yield_score"]), float(row["waste_score"])) == (60, 1.2)
    assert float(row["cost_actual"]) == 3
    assert io.load_manifest(session.log_path)["events"][-1]["metadata"]["changes"] == {
        "waste_score": {"previous": 12.0, "corrected": 1.2},
        "cost_actual": {"previous": None, "corrected": 3.0},
    }


@pytest.mark.parametrize("arguments,message", [
    ({"objective_value": 5, "reason": "  "}, "reason is required"),
    ({"objective_value": 5, "reason": "a\nb"}, "newline"),
    ({"reason": "typo"}, "Nothing to correct"),
    ({"objective_value": 712, "reason": "typo"}, "already records these values"),
    ({"objective_value": float("nan"), "reason": "typo"}, "must be finite"),
    ({"objective_values": {"yield": 5}, "reason": "typo"}, "Unknown objective"),
    ({"objective_value": 5, "actual_cost": 1, "reason": "typo"}, "no cost section"),
    ({"objective_value": 5, "objective_values": {"score": 5}, "reason": "typo"}, "not both"),
])
def test_refused_corrections_leave_the_campaign_unchanged(tmp_path, arguments, message):
    session, (row_id, _) = start(tmp_path)
    session.mark_observed(row_id, 712)
    before = snapshot(tmp_path)

    with pytest.raises(LogWriteError, match=message):
        session.correct_observation(row_id, **arguments)
    assert snapshot(tmp_path) == before


def test_only_existing_observed_rows_can_be_corrected(tmp_path):
    session, (row_id, _) = start(tmp_path)
    before = snapshot(tmp_path)

    with pytest.raises(LogWriteError, match="status is 'suggested', not 'observed'"):
        session.correct_observation(row_id, 5, reason="typo")
    with pytest.raises(LogWriteError, match="row_id was not found"):
        session.correct_observation("missing", 5, reason="typo")
    assert snapshot(tmp_path) == before


def test_correction_refuses_a_log_changed_by_another_writer(tmp_path):
    session, (first, second) = start(tmp_path)
    session.mark_observed(first, 712)
    other = CampaignSession.from_files(session.config_path, session.log_path)
    other.mark_observed(second, 3)
    before = snapshot(tmp_path)

    with pytest.raises(LogConflictError):
        session.correct_observation(first, 71.2, reason="typo")
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("schema,action", [
    ("none", "provenance-adopt"), ("v1", "provenance-migrate"),
])
def test_campaigns_without_a_v2_ledger_are_told_how_to_get_one(tmp_path, capsys, schema, action):
    session, (row_id, _) = start(tmp_path)
    session.mark_observed(row_id, 712)
    if schema == "v1":
        as_schema_v1(session.log_path)
    else:
        io.manifest_path_for_log(session.log_path).unlink()
    before = snapshot(tmp_path)

    assert run(["correct-observation", *base_args(session.config_path, session.log_path),
                "--row-id", row_id, "--objective-value", "71.2", "--reason", "typo"]) == 1
    assert action in capsys.readouterr().err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("log_replaced", [False, True])
def test_interrupted_correction_is_recoverable(tmp_path, monkeypatch, log_replaced):
    session, (row_id, _) = start(tmp_path)
    session.mark_observed(row_id, 712)
    original_log = session.log_path.read_bytes()
    pending = []
    build = io._manifest_with_pending_transaction
    monkeypatch.setattr(io, "_manifest_with_pending_transaction", lambda *args, **kwargs: (
        pending.append(build(*args, **kwargs)) or pending[-1]
    ))
    session.correct_observation(row_id, 71.2, reason="typo")
    # Recreate the files as they are when the process stops between the two writes.
    io._write_json_atomic(io.manifest_path_for_log(session.log_path), pending[0])
    if not log_replaced:
        session.log_path.write_bytes(original_log)

    assert run(["provenance-recover",
                *base_args(session.config_path, session.log_path)]) == 0

    recovered = CampaignSession.from_files(session.config_path, session.log_path)
    expected = 71.2 if log_replaced else 712
    assert float(recovered.best_observation()["score"].iloc[0]) == expected


def test_cli_points_from_mark_observed_to_the_correction(tmp_path, capsys):
    session, (row_id, _) = start(tmp_path, write_cost_review_config)
    common = [*base_args(session.config_path, session.log_path), "--row-id", row_id]
    assert run(["mark-observed", *common, "--objective-value", "712"]) == 0
    assert run(["mark-observed", *common, "--objective-value", "71.2"]) == 1
    assert "correct-observation" in capsys.readouterr().err

    assert run(["correct-observation", *common, "--objective-value", "71.2",
                "--actual-cost", "2.5", "--reason", "Decimal point typo"]) == 0

    captured = capsys.readouterr()
    assert captured.out == f"Corrected row {row_id} in campaign log: {session.log_path}\n"
    assert captured.err == ""
    row = session.reload().set_index("row_id").loc[row_id]
    assert (float(row["score"]), float(row["cost_actual"])) == (71.2, 2.5)
