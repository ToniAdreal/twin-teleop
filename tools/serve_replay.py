"""Serve a TwinTeleop telemetry replay over WebSocket for the live viewer.

Wraps ``src/stream.py`` (the stdlib RFC 6455 replay server) in a small
CLI so the digital-twin viewer can connect directly to a live frame
stream instead of only reading a static JSON file:

    # synthetic demo stream (labelled synthetic, 6 joints, 5 s at 50 Hz)
    python3 tools/serve_replay.py --demo --port 8765

    # a recorded concatenated-frame stream
    python3 tools/serve_replay.py recording.bin --port 8765 --hz 50

Then open the viewer with the stream URL, e.g.
``viewer/?ws=ws://127.0.0.1:8765`` (serve the repo root separately with
``python3 -m http.server 8000``), or paste the URL into the viewer's
WebSocket field and press Connect.

The server serves one client, streams every frame at the requested
rate, sends a Close frame and exits its serving thread. This CLI keeps
the process alive until Ctrl-C (or ``--duration`` seconds elapse).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from replay import read_stream  # noqa: E402
from stream import TelemetryServer  # noqa: E402
from telemetry import TelemetryFrame  # noqa: E402


def demo_frames(n: int = 250, joints: int = 6, hz: float = 50.0) -> list[TelemetryFrame]:
    """Deterministic synthetic demo trajectory (labelled synthetic).

    6 joints so the stream has the same shape as real recorded
    telemetry; the viewer drives its arm from the first two joints.
    """
    dt_us = round(1_000_000 / hz)
    frames = []
    for i in range(n):
        positions = tuple(
            round(0.6 * math.sin(i / 25.0 + j * 0.7), 4) for j in range(joints)
        )
        torques = tuple(
            round(1.0 * math.cos(i / 30.0 + j * 0.5), 4) for j in range(joints)
        )
        frames.append(
            TelemetryFrame(
                timestamp_us=1_000_000 + i * dt_us,
                positions=positions,
                torques=torques,
            )
        )
    return frames


def start_server(
    frames: list[TelemetryFrame],
    hz: float = 50.0,
    host: str = "127.0.0.1",
    port: int = 0,
) -> TelemetryServer:
    server = TelemetryServer(frames, hz=hz, host=host, port=port).start()
    if not server.wait_ready():
        raise RuntimeError("telemetry server did not start")
    return server


def load_frames(args: argparse.Namespace) -> list[TelemetryFrame]:
    if args.demo:
        return demo_frames(hz=args.hz)
    if not args.stream:
        raise SystemExit("a recorded stream path is required unless --demo is given")
    return read_stream(args.stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", nargs="?", help="recorded .bin stream")
    parser.add_argument("--demo", action="store_true",
                        help="serve the labelled synthetic demo stream instead")
    parser.add_argument("--hz", type=float, default=50.0, help="replay rate (default 50)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--duration", type=float, default=None,
                        help="stop after N seconds (default: run until Ctrl-C "
                             "or until the single client has been served)")
    args = parser.parse_args(argv)
    frames = load_frames(args)
    server = start_server(frames, hz=args.hz, host=args.host, port=args.port)
    source = "synthetic-demo" if args.demo else args.stream
    print(
        f"serving {len(frames)} frames ({source}) at {args.hz} Hz on "
        f"ws://{args.host}:{server.port} -- connect the viewer to that URL",
        flush=True,
    )
    try:
        deadline = None if args.duration is None else time.monotonic() + args.duration
        while not server.wait_done(timeout=0.2):
            if deadline is not None and time.monotonic() >= deadline:
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
