import importlib.util
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stream import websocket_accept  # noqa: E402
from telemetry import TelemetryFrame, encode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "serve_replay.py"


def load_tool():
    spec = importlib.util.spec_from_file_location("serve_replay", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_frames_deterministic_and_shaped():
    tool = load_tool()
    a, b = tool.demo_frames(), tool.demo_frames()
    assert a == b
    assert len(a) == 250
    assert all(len(f.positions) == 6 for f in a)
    assert [f.timestamp_us for f in a] == sorted(f.timestamp_us for f in a)


def _ws_client(port):
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = "dGhlIHNhbXBsZSBub25jZQ=="
    sock.sendall(
        (
            "GET /replay HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
    )
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += sock.recv(4096)
    head, leftover = resp.split(b"\r\n\r\n", 1)
    assert b"101" in head.split(b"\r\n", 1)[0]
    assert websocket_accept(key).encode("ascii") in head
    return sock, leftover


def _read_exact(sock, buf, n):
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed early")
        buf += chunk
    return buf[:n], buf[n:]


def _read_messages(sock, buf=b""):
    messages = []
    while True:
        head, buf = _read_exact(sock, buf, 2)
        opcode = head[0] & 0x0F
        length = head[1] & 0x7F
        if length == 126:
            raw, buf = _read_exact(sock, buf, 2)
            length = int.from_bytes(raw, "big")
        elif length == 127:
            raw, buf = _read_exact(sock, buf, 8)
            length = int.from_bytes(raw, "big")
        payload, buf = _read_exact(sock, buf, length) if length else (b"", buf)
        if opcode == 0x8:
            break
        messages.append(payload)
    return messages


def test_serve_replay_streams_demo_frames_over_websocket():
    tool = load_tool()
    frames = tool.demo_frames(n=5)
    server = tool.start_server(frames, hz=200.0)
    try:
        sock, leftover = _ws_client(server.port)
        try:
            payloads = _read_messages(sock, leftover)
        finally:
            sock.close()
        assert payloads == [encode(f) for f in frames]
    finally:
        server.wait_done(timeout=10)
        server.stop()


def test_viewer_has_live_websocket_wiring():
    js = (ROOT / "viewer" / "viewer.js").read_text()
    html = (ROOT / "viewer" / "index.html").read_text()
    assert "new WebSocket(url)" in js
    assert "decodeTelemetryFrame" in js
    assert "getBigUint64" in js  # u64 timestamp, little-endian like telemetry.py
    assert "crc16Ccitt" in js
    for element_id in ("ws-url", "ws-connect", "ws-status"):
        assert f'id="{element_id}"' in html
        assert f'getElementById("{element_id}")' in js
    assert "?ws=" in html  # documented deep-link into live mode


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_viewer_js_decodes_a_real_python_frame(tmp_path):
    """Cross-language check: the viewer's JS decoder must decode a frame
    produced by the real Python encoder, CRC included."""
    frame = TelemetryFrame(
        timestamp_us=1_726_000_000_123_456,
        positions=(0.0, 0.5, -1.25, 2.0, 0.125, -0.75),
        torques=(1.5, -2.5, 0.25, 0.0, 3.75, -0.5),
    )
    js = (ROOT / "viewer" / "viewer.js").read_text()
    start = js.index("export function crc16Ccitt")
    end = js.index("// Exposed for smoke checks")
    functions = js[start:end].replace("export function", "function")
    harness = tmp_path / "decode_check.mjs"
    harness.write_text(
        functions
        + f"""
const hex = "{encode(frame).hex()}";
const buf = new Uint8Array(hex.match(/../g).map((h) => parseInt(h, 16))).buffer;
const out = decodeTelemetryFrame(buf);
console.log(JSON.stringify(out));
// A corrupted frame must be rejected (CRC), like the Python decoder.
const bad = new Uint8Array(buf.slice(0));
bad[14] ^= 0xff;
let rejected = false;
try {{ decodeTelemetryFrame(bad.buffer); }} catch (e) {{ rejected = true; }}
console.log("corrupt_rejected=" + rejected);
"""
    )
    proc = subprocess.run(
        ["node", str(harness)], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    out = json.loads(lines[0])
    assert out["timestampUs"] == frame.timestamp_us
    assert out["positions"] == pytest.approx(frame.positions)
    assert out["torques"] == pytest.approx(frame.torques)
    assert lines[1] == "corrupt_rejected=true"
