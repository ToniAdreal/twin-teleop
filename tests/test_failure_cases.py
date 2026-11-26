import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import EvalConfig, evaluate_trajectory  # noqa: E402
from telemetry import TelemetryFrame  # noqa: E402

TOOL = Path(__file__).resolve().parents[1] / "tools" / "make_failure_cases.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("make_failure_cases", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_joint_limit_check_disabled_by_default():
    frames = [
        TelemetryFrame(timestamp_us=i * 20_000, positions=(9.0,), torques=(1.0,))
        for i in range(3)
    ]
    report = evaluate_trajectory(frames)
    assert "joint_within_limit" not in report.checks
    assert "peak_abs_position_rad" not in report.evidence


def test_joint_limit_check_trips_when_configured():
    frames = [
        TelemetryFrame(timestamp_us=i * 20_000, positions=(3.0,), torques=(1.0,))
        for i in range(3)
    ]
    report = evaluate_trajectory(frames, EvalConfig(max_abs_position_rad=2.5))
    assert report.checks["joint_within_limit"] is False
    assert report.evidence["peak_abs_position_rad"] == pytest.approx(3.0)
    assert report.passed is False


def test_all_scenario_verdicts_match_expected():
    records = load_tool().evaluate_scenarios()
    assert [r["scenario"] for r in records] == [
        "nominal",
        "joint_limit_exceeded",
        "telemetry_packet_loss",
        "latency_spike",
    ]
    assert all(r["verdict_matches_expected"] for r in records)


def test_failure_attribution_is_specific():
    by_name = {r["scenario"]: r for r in load_tool().evaluate_scenarios()}
    assert by_name["nominal"]["failed_checks"] == []
    assert by_name["joint_limit_exceeded"]["failed_checks"] == ["joint_within_limit"]
    assert by_name["telemetry_packet_loss"]["failed_checks"] == ["gap_within_limit"]
    assert by_name["latency_spike"]["failed_checks"] == ["gap_within_limit"]
    # Packet loss and latency spike share a failing check but are told
    # apart by the evidence: lost frames vs. a full frame count.
    loss = by_name["telemetry_packet_loss"]
    spike = by_name["latency_spike"]
    assert loss["dropped_frames"] == 25
    assert loss["evidence"]["frame_count"] == 75
    assert spike["dropped_frames"] == 0
    assert spike["evidence"]["frame_count"] == 100
    assert spike["evidence"]["max_gap_us"] == 420_000
    assert loss["evidence"]["max_gap_us"] == 520_000


def test_scenarios_are_deterministic():
    tool = load_tool()
    assert tool.evaluate_scenarios() == tool.evaluate_scenarios()


def test_export_evidence_json_and_csv(tmp_path):
    tool = load_tool()
    records = tool.evaluate_scenarios()
    json_path, csv_path = tool.export_evidence(records, tmp_path)
    payload = json.loads(json_path.read_text())
    assert payload["scenario_count"] == 4
    assert payload["all_verdicts_match_expected"] is True
    assert payload["records"][1]["scenario"] == "joint_limit_exceeded"
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text())))
    assert len(rows) == 4
    assert rows[0]["scenario"] == "nominal"
    assert rows[0]["actual_passed"] == "True"
    assert rows[2]["dropped_frames"] == "25"
    assert rows[3]["max_gap_us"] == "420000"


def test_tool_main_writes_files_and_returns_zero(tmp_path):
    tool = load_tool()
    out = tmp_path / "evidence"
    assert tool.main(["--out-dir", str(out)]) == 0
    assert (out / "failure_evidence.json").exists()
    assert (out / "failure_evidence.csv").exists()
