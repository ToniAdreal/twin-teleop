# TwinTeleop — Robot Teleoperation Telemetry & Digital-Twin Replay

Seed project of Toni Adreal's embodied-AI portfolio line (started 2026-10-26).

A minimal, runnable re-implementation of the telemetry layer behind a robot
teleoperation digital twin, distilled from production experience at
CyberOrigin (space-computing / robot teleoperation platform, 2025):

- **Binary telemetry frames** — compact little-endian frames carrying
  multi-axis manipulator joint positions (rad) and joint torques (N·m) with a
  microsecond timestamp and CRC16 integrity check, designed for
  WebSocket `ArrayBuffer` transport at high frequency with <30 ms
  end-to-end latency budgets.
- **Parser + validator** (`src/telemetry.py`) — decode/encode frames, reject
  truncated or corrupted frames deterministically.
- **Replay utilities** (`src/replay.py`) — read/write concatenated frame
  streams, turn a recorded stream into per-joint time series for a
  Three.js digital-twin front end, and generate a deterministic replay
  schedule at a fixed Hz for a transport layer (e.g. WebSocket) to follow.
- **Trajectory evaluation harness** (`src/evaluate.py`) — deterministic
  PASS/FAIL scoring of replayed trajectories (timestamp monotonicity,
  gap, torque, joint-velocity and optional target-pose checks) with an
  auditable evidence record, VerifyGate-style: same frames + same
  thresholds always produce the same verdict.

## Quickstart / setup

Requirements: Python 3 (the code in `src/` targets Python 3.10+ syntax and
uses only the standard library at runtime). No install step and no
`requirements.txt`: the modules are imported straight from `src/`.

```bash
git clone https://github.com/ToniAdreal/twin-teleop
cd twin-teleop

# 1. Run the test suite (needs pytest, see dependency table below)
python3 -m pytest tests/ -q

# 2. Export a time series for the viewer: either the labelled synthetic
#    demo, or a recorded concatenated-frame stream you supply
python3 tools/export_timeseries.py --demo viewer/sample_timeseries.json
# python3 tools/export_timeseries.py recording.bin viewer/sample_timeseries.json

# 3. Serve the repo root and open the static-file viewer
python3 -m http.server 8000
# then open http://localhost:8000/viewer/
```

The static-file flow above always works offline as a fallback; the
viewer's live WebSocket mode is described under "Live digital twin
(WebSocket replay)" below.

## Third-party dependencies and services

Everything actually used by the code in this repo, and nothing else:

| Dependency / service | Where it is used | Required? | Notes |
| --- | --- | --- | --- |
| Python 3 standard library only | `src/telemetry.py`, `src/replay.py`, `src/stream.py`, `src/evaluate.py`, `src/model_assist.py`, `tools/export_timeseries.py` | Yes (runtime) | No third-party Python packages are imported by `src/` or by `tools/export_timeseries.py`. |
| pytest | `tests/` | Tests only | Test runner; not imported by any runtime module. Install with `python3 -m pip install pytest` if your environment does not already provide it. |
| Three.js 0.160.0 | `viewer/index.html`, `viewer/viewer.js` | Viewer only | Loaded in the browser from the jsDelivr CDN (`https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js`) via an import map. Nothing is vendored and nothing is installed. The viewer therefore needs network access to that CDN, except for reading its local JSON data file. |
| Nebius Token Factory (external API service) | `src/model_assist.py` | Optional | OpenAI-compatible `/v1/chat/completions` endpoint. Used only when you call the model-assist layer with `TWINTELEOP_MODEL_BASE_URL`, `TWINTELEOP_MODEL_NAME` and `TWINTELEOP_MODEL_API_KEY` set in the environment. No API key or credential is stored in this repo. Without a key the module raises before making any request and the deterministic harness verdict stands on its own. Default model: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`. Real call evidence: `NEBIUS_RUNTIME_CALL.md`. |
| matplotlib, Pillow | `tools/make_demo_video.py` only | Optional, demo video only | Used only to render demo-video frames from repo data. Not needed to run the codec, replay, evaluation, streaming, viewer or tests. That script also expects DejaVu fonts at the `/usr/share/fonts/truetype/dejavu/` paths hard-coded in it. |

No other third-party dependencies or services are used. In particular
there is no ROS 2, Isaac Sim, database, or cloud runtime dependency in
the delivered code (see the honesty note below).

## Live digital twin (WebSocket replay)

The viewer can follow a replayed session in real time instead of only
playing a static file. Start the replay server (it wraps the stdlib
WebSocket server in `src/stream.py`), then connect the viewer to it:

```bash
# terminal 1: replay server — labelled synthetic demo stream, or a
# recorded stream file instead of --demo
python3 tools/serve_replay.py --demo --port 8765
# python3 tools/serve_replay.py recording.bin --port 8765 --hz 50

# terminal 2: static file server for the viewer page
python3 -m http.server 8000
# open http://localhost:8000/viewer/?ws=ws://127.0.0.1:8765
# (or paste the ws:// URL into the viewer's Live WebSocket field)
```

How it works: the server streams the recorded binary telemetry frames
at the requested rate; `viewer/viewer.js` decodes each frame in the
browser with a JavaScript port of the `src/telemetry.py` codec
(including the CRC16 check, so corrupted frames are dropped, not
rendered) and poses the arm from the newest frame as it arrives. The
HUD readout shows the live frame count, the frame timestamp and the
joint values. When the stream ends (the server serves one client,
then closes), the viewer reports the total frames received and the
static-file playback remains available. A cross-language test
(`tests/test_serve_replay.py`) verifies the JS decoder against frames
produced by the real Python encoder, and an end-to-end test streams
the demo frames through the real server over a socket.

## Failure-mode scenarios and evidence export

`tools/make_failure_cases.py` builds four deterministic synthetic
scenarios (labelled synthetic, not recorded hardware data), runs each
through the harness in `src/evaluate.py`, and exports machine-readable
evidence (JSON + CSV) with the expected verdict, the actual verdict,
the failing checks and the evidence numbers for each case:

```bash
python3 tools/make_failure_cases.py --out-dir failure_evidence
# writes failure_evidence/failure_evidence.json and .csv
```

Scenarios: `nominal` (control, PASS), `joint_limit_exceeded` (joint 0
driven past the configured travel limit; the harness gained an opt-in
`max_abs_position_rad` check for this), `telemetry_packet_loss` (25
consecutive frames dropped) and `latency_spike` (no frames lost, one
400 ms delivery slip). Packet loss and latency spike fail the same gap
check but are told apart in the evidence by the dropped-frame count
and the retained frame count. The tool exits non-zero if any actual
verdict differs from its expected verdict.

## Run the tests

```bash
cd twin-teleop
python3 -m pytest tests/ -q
```

## Roadmap (built in public, one verifiable milestone at a time)

1. [x] Binary frame codec + CRC + unit tests
2. [x] Replay utilities: stream I/O, per-joint time series, fixed-Hz
       deterministic replay schedule (13 tests passing, verified in an
       isolated copy on 2026-10-26)
3. [x] Trajectory evaluation harness (v1): deterministic PASS/FAIL
       scoring of replayed trajectories with evidence records
4. [x] WebSocket streaming server replaying recorded frames at fixed Hz
       (stdlib-only RFC 6455 server in `src/stream.py`, binary frames a
       Three.js front end can consume; 16 tests passing, verified in an
       isolated copy on 2026-10-27)
5. [x] NVIDIA open-model trajectory assessment via Nebius Token Factory
       (`src/model_assist.py`, OpenAI-compatible client, stdlib-only):
       the deterministic harness verdict is narrated — never overturned —
       by `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` served on Token Factory.
       Real call evidence (2026-10-28, HTTP 200) in
       `NEBIUS_RUNTIME_CALL.md`; hermetic stub-server tests in
       `tests/test_model_assist.py`. This satisfies the Nebius x NVIDIA
       hackathon's "must run on Token Factory + use an NVIDIA open model"
       requirement for the Physical AI track submission.
6. [~] Three.js digital-twin viewer (v0, 2026-10-29): `tools/export_timeseries.py`
       exports a recorded stream (or a labelled synthetic demo) to JSON;
       `viewer/` renders a 2-link planar arm from the joint angles with
       play/pause + scrub (Three.js via CDN; serve the repo root to run).
       InstancedMesh multi-joint rendering + 60 FPS tuning still pending.
       Live mode added 2026-11-25: the viewer now also connects directly
       to the WebSocket replay server (`tools/serve_replay.py`) and
       follows streamed frames in real time, decoding the binary codec
       (with CRC) in the browser; the static file stays as the fallback.
7. [ ] World-model / policy evaluation: extend the harness to learned
       policies / predicted trajectories

## Honesty note

This is a from-scratch portfolio re-implementation of patterns used in
production; it contains no proprietary CyberOrigin code or data.
