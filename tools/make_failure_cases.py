"""Failure-mode scenario pack + machine-readable evaluation evidence export.

Builds a small, deterministic set of teleoperation failure scenarios,
runs each through the deterministic harness in ``src/evaluate.py`` and
exports the results as evidence files (JSON + CSV) that a project page,
a test, or a reviewer can consume without re-running anything:

    python3 tools/make_failure_cases.py --out-dir failure_evidence
    # writes failure_evidence/failure_evidence.json
    #        failure_evidence/failure_evidence.csv

Scenarios (all synthetic, all labelled as such, none is recorded
hardware data):

- ``nominal``            control case: smooth 6-joint motion inside all
                         limits; expected verdict PASS.
- ``joint_limit_exceeded`` joint 0 is driven past the configured travel
                         limit; expected verdict FAIL on
                         ``joint_within_limit``.
- ``telemetry_packet_loss`` a burst of consecutive frames is dropped,
                         leaving a timestamp gap above the limit;
                         expected verdict FAIL on ``gap_within_limit``.
                         The dropped-frame count is recorded.
- ``latency_spike``      every frame is still delivered, but one
                         inter-arrival interval spikes far above the
                         gap limit (a delayed frame, then the stream
                         resumes); expected verdict FAIL on
                         ``gap_within_limit`` with the full frame
                         count retained, which is what distinguishes a
                         latency spike from packet loss in the evidence.

Exit code is 0 only if every scenario's actual verdict matches its
expected verdict, so the tool doubles as a regression gate.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import EvalConfig, evaluate_trajectory  # noqa: E402
from telemetry import TelemetryFrame  # noqa: E402

JOINTS = 6
FRAMES = 100
DT_US = 20_000  # 50 Hz
BASE_TS_US = 1_000_000
JOINT_LIMIT_RAD = 2.5

CSV_FIELDS = [
    "scenario",
    "description",
    "expected_passed",
    "actual_passed",
    "verdict_matches_expected",
    "failed_checks",
    "frame_count",
    "dropped_frames",
    "max_gap_us",
    "peak_torque_nm",
    "peak_joint_velocity_rad_s",
    "peak_abs_position_rad",
]


def _base_frames() -> list[TelemetryFrame]:
    """Smooth deterministic 6-joint motion, comfortably inside limits."""
    frames = []
    for i in range(FRAMES):
        positions = tuple(
            round(0.5 * math.sin(i / 25.0 + j * 0.7), 4) for j in range(JOINTS)
        )
        torques = tuple(
            round(1.0 * math.cos(i / 30.0 + j * 0.5), 4) for j in range(JOINTS)
        )
        frames.append(
            TelemetryFrame(
                timestamp_us=BASE_TS_US + i * DT_US,
                positions=positions,
                torques=torques,
            )
        )
    return frames


def _config() -> EvalConfig:
    return EvalConfig(max_abs_position_rad=JOINT_LIMIT_RAD)


def build_scenarios() -> dict[str, dict]:
    """Return {name: {frames, config, expected_passed, description, dropped_frames}}."""
    base = _base_frames()

    # Joint over-travel: add a smooth extra ramp to joint 0 in the 2nd
    # half, reaching ~3.03 rad. The ramp is gentle enough (<= ~4.4 rad/s
    # combined with the base motion) that only the joint-limit check
    # trips, keeping the failure attribution clean.
    over = []
    for i, f in enumerate(base):
        pos = list(f.positions)
        if i >= FRAMES // 2:
            pos[0] = round(pos[0] + 3.4 * (i - FRAMES // 2 + 1) / (FRAMES // 2), 4)
        over.append(
            TelemetryFrame(f.timestamp_us, tuple(pos), f.torques)
        )

    # Packet loss: drop a consecutive burst of 25 frames (500 ms of data).
    drop_lo, drop_hi = 40, 65
    loss = [f for i, f in enumerate(base) if not (drop_lo <= i < drop_hi)]

    # Latency spike: keep every frame, but frame 50 and everything after
    # it arrives 400 ms late. The observable harness signature is exactly
    # one over-limit inter-arrival gap with no frames lost, which is what
    # distinguishes it from packet loss in the evidence.
    spike = []
    for i, f in enumerate(base):
        ts = f.timestamp_us + (400_000 if i >= 50 else 0)
        spike.append(TelemetryFrame(ts, f.positions, f.torques))

    return {
        "nominal": {
            "frames": base,
            "config": _config(),
            "expected_passed": True,
            "dropped_frames": 0,
            "description": "Control case: smooth 6-joint motion inside all limits.",
        },
        "joint_limit_exceeded": {
            "frames": over,
            "config": _config(),
            "expected_passed": False,
            "dropped_frames": 0,
            "description": (
                f"Joint 0 driven to about 3.03 rad, past the {JOINT_LIMIT_RAD} rad "
                "travel limit, in the second half of the run."
            ),
        },
        "telemetry_packet_loss": {
            "frames": loss,
            "config": _config(),
            "expected_passed": False,
            "dropped_frames": drop_hi - drop_lo,
            "description": (
                "25 consecutive frames (500 ms at 50 Hz) dropped mid-stream, "
                "leaving an over-limit timestamp gap."
            ),
        },
        "latency_spike": {
            "frames": spike,
            "config": _config(),
            "expected_passed": False,
            "dropped_frames": 0,
            "description": (
                "No frames lost, but delivery slips 400 ms at frame 50: one "
                "over-limit inter-arrival gap, then normal intervals resume."
            ),
        },
    }


def evaluate_scenarios() -> list[dict]:
    """Run every scenario through the harness; return evidence records."""
    records = []
    for name, sc in build_scenarios().items():
        report = evaluate_trajectory(sc["frames"], sc["config"])
        failed = sorted(k for k, ok in report.checks.items() if not ok)
        records.append(
            {
                "scenario": name,
                "description": sc["description"],
                "source": "synthetic-scenario",
                "expected_passed": sc["expected_passed"],
                "actual_passed": report.passed,
                "verdict_matches_expected": report.passed == sc["expected_passed"],
                "failed_checks": failed,
                "checks": report.checks,
                "evidence": report.evidence,
                "dropped_frames": sc["dropped_frames"],
            }
        )
    return records


def records_to_csv_text(records: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for r in records:
        ev = r["evidence"]
        writer.writerow(
            {
                "scenario": r["scenario"],
                "description": r["description"],
                "expected_passed": r["expected_passed"],
                "actual_passed": r["actual_passed"],
                "verdict_matches_expected": r["verdict_matches_expected"],
                "failed_checks": ";".join(r["failed_checks"]),
                "frame_count": ev.get("frame_count", ""),
                "dropped_frames": r["dropped_frames"],
                "max_gap_us": ev.get("max_gap_us", ""),
                "peak_torque_nm": ev.get("peak_torque_nm", ""),
                "peak_joint_velocity_rad_s": ev.get(
                    "peak_joint_velocity_rad_s", ""
                ),
                "peak_abs_position_rad": ev.get("peak_abs_position_rad", ""),
            }
        )
    return buf.getvalue()


def export_evidence(records: list[dict], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "failure_evidence.json"
    csv_path = out / "failure_evidence.csv"
    payload = {
        "tool": "tools/make_failure_cases.py",
        "source": "synthetic-scenario",
        "scenario_count": len(records),
        "all_verdicts_match_expected": all(
            r["verdict_matches_expected"] for r in records
        ),
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    csv_path.write_text(records_to_csv_text(records))
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default="failure_evidence",
        help="directory for failure_evidence.json / .csv (default: failure_evidence)",
    )
    args = parser.parse_args(argv)
    records = evaluate_scenarios()
    json_path, csv_path = export_evidence(records, args.out_dir)
    for r in records:
        verdict = "PASS" if r["actual_passed"] else "FAIL"
        expect = "PASS" if r["expected_passed"] else "FAIL"
        print(
            f"{r['scenario']}: verdict={verdict} expected={expect} "
            f"failed_checks={','.join(r['failed_checks']) or '-'}"
        )
    print(f"wrote {json_path} and {csv_path}")
    return 0 if all(r["verdict_matches_expected"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
