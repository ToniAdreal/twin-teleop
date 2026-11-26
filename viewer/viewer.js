// TwinTeleop digital-twin viewer.
//
// Two input modes:
// 1. Static file (v0 behaviour, kept as the offline fallback): loads
//    viewer/sample_timeseries.json (produced by
//    tools/export_timeseries.py) and plays it back with play/pause +
//    scrub.
// 2. Live WebSocket replay: connect to the repo's own replay server
//    (tools/serve_replay.py, which wraps src/stream.py) and the arm
//    follows each binary telemetry frame as it arrives — a real-time
//    digital twin of the replayed session. Use the ?ws= query
//    parameter (e.g. ?ws=ws://127.0.0.1:8765) or the Connect field.
//
// Scope kept honest: the arm is still a 2-link planar arm driven by
// the first two joints of each frame; no InstancedMesh batching and
// no 60 FPS tuning yet — those stay on the roadmap until measured.
import * as THREE from "three";

// --- Binary telemetry frame decoding (mirrors src/telemetry.py) ---
// Layout (little-endian): magic "TT" (2s), version u8, joint_count u8,
// timestamp_us u64, positions N x f32, torques N x f32, crc16 u16
// (CRC-16/CCITT-FALSE over all preceding bytes).
export function crc16Ccitt(bytes, crc = 0xffff) {
  for (const byte of bytes) {
    crc ^= byte << 8;
    for (let k = 0; k < 8; k++) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

export function decodeTelemetryFrame(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes.length < 14) throw new Error("frame too short");
  if (bytes[0] !== 0x54 || bytes[1] !== 0x54) throw new Error("bad magic");
  if (bytes[2] !== 1) throw new Error("bad version");
  const n = bytes[3];
  const expected = 12 + 8 * n + 2;
  if (bytes.length !== expected) throw new Error("frame length mismatch");
  const view = new DataView(buffer);
  const stored = view.getUint16(expected - 2, true);
  if (crc16Ccitt(bytes.subarray(0, expected - 2)) !== stored) {
    throw new Error("crc mismatch");
  }
  const positions = [];
  const torques = [];
  for (let j = 0; j < n; j++) {
    positions.push(view.getFloat32(12 + 4 * j, true));
    torques.push(view.getFloat32(12 + 4 * n + 4 * j, true));
  }
  return {
    timestampUs: Number(view.getBigUint64(4, true)),
    positions,
    torques,
  };
}
// Exposed for smoke checks / debugging in the browser console.
window.TwinTeleopDecode = decodeTelemetryFrame;

const LINK1 = 2.0;
const LINK2 = 1.5;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / (window.innerHeight - 90), 0.1, 100);
camera.position.set(0, 3.5, 6);
camera.lookAt(0, 1.2, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight - 90);
document.body.appendChild(renderer.domElement);
scene.add(new THREE.AmbientLight(0xffffff, 0.8));
const light = new THREE.DirectionalLight(0xffffff, 1.2);
light.position.set(3, 6, 4);
scene.add(light);

const mat = new THREE.MeshStandardMaterial({ color: 0x58a6ff });
const base = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.45, 0.3, 24), mat);
base.position.y = 0.15;
scene.add(base);

function linkMesh(len) {
  const g = new THREE.Group();
  const m = new THREE.Mesh(new THREE.BoxGeometry(0.22, len, 0.22), mat);
  m.position.y = len / 2;
  g.add(m);
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.16, 16, 12), mat);
  tip.position.y = len;
  g.add(tip);
  return g;
}
const shoulder = new THREE.Group();
shoulder.position.y = 0.3;
const link1 = linkMesh(LINK1);
const elbow = new THREE.Group();
elbow.position.y = LINK1;
const link2 = linkMesh(LINK2);
elbow.add(link2);
link1.add(elbow);
shoulder.add(link1);
scene.add(shoulder);

const grid = new THREE.GridHelper(10, 20, 0x30363d, 0x21262d);
scene.add(grid);

const playBtn = document.getElementById("play");
const scrub = document.getElementById("scrub");
const readout = document.getElementById("readout");
const wsUrlInput = document.getElementById("ws-url");
const wsBtn = document.getElementById("ws-connect");
const wsStatus = document.getElementById("ws-status");
let series = null;
let idx = 0;
let playing = true;
let last = performance.now();

// Live-mode state: latest decoded frame from the WebSocket stream.
let liveFrame = null;
let liveCount = 0;
let liveUrl = null;
let liveSocket = null;

function connectLive(url) {
  if (liveSocket) liveSocket.close();
  liveUrl = url;
  liveFrame = null;
  liveCount = 0;
  wsStatus.textContent = `connecting to ${url} ...`;
  const sock = new WebSocket(url);
  sock.binaryType = "arraybuffer";
  liveSocket = sock;
  sock.addEventListener("open", () => {
    wsStatus.textContent = `live: connected to ${url}`;
  });
  sock.addEventListener("message", (ev) => {
    try {
      liveFrame = decodeTelemetryFrame(ev.data);
      liveCount += 1;
    } catch (e) {
      wsStatus.textContent = `live: dropped a bad frame (${e.message})`;
    }
  });
  sock.addEventListener("close", () => {
    wsStatus.textContent =
      `live: stream ended (${liveCount} frames received from ${url}); ` +
      "static file playback is still available";
    liveSocket = null;
  });
  sock.addEventListener("error", () => {
    wsStatus.textContent =
      `live: could not connect to ${url} (is tools/serve_replay.py running?)`;
  });
}

wsBtn.addEventListener("click", () => {
  const url = wsUrlInput.value.trim();
  if (url) connectLive(url);
});
const wsParam = new URLSearchParams(window.location.search).get("ws");
if (wsParam) {
  wsUrlInput.value = wsParam;
  connectLive(wsParam);
}

playBtn.addEventListener("click", () => {
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
});
scrub.addEventListener("input", () => {
  idx = Math.floor((scrub.value / 100) * (series.joints[0].t_s.length - 1));
  playing = false;
  playBtn.textContent = "Play";
});

function frame() {
  requestAnimationFrame(frame);
  if (liveFrame) {
    // Live digital-twin mode: pose follows the most recent streamed
    // frame directly; the static series and scrub bar do not apply.
    const j0 = liveFrame.positions[0] ?? 0;
    const j1 = liveFrame.positions.length > 1 ? liveFrame.positions[1] : 0;
    shoulder.rotation.z = -j0;
    elbow.rotation.z = -j1;
    readout.textContent =
      `LIVE ws=${liveUrl}  frames=${liveCount}  ` +
      `t_us=${liveFrame.timestampUs}  joints=${liveFrame.positions.length}  ` +
      `j0=${j0.toFixed(3)} rad  j1=${j1.toFixed(3)} rad`;
    renderer.render(scene, camera);
    return;
  }
  if (!series) return;
  const n = series.joints[0].t_s.length;
  if (playing) {
    const now = performance.now();
    const dt = (now - last) / 1000;
    last = now;
    // Advance one sample per rendered frame slice is wrong for wall-clock
    // fidelity; instead step by elapsed time mapped to the series clock.
    const tEnd = series.joints[0].t_s[n - 1];
    const tNow = (series.joints[0].t_s[idx] + dt) % (tEnd + 1e-9);
    idx = series.joints[0].t_s.findIndex((t) => t >= tNow);
    if (idx < 0) idx = n - 1;
  } else {
    last = performance.now();
  }
  const j0 = series.joints[0].position[idx];
  const j1 = series.joints.length > 1 ? series.joints[1].position[idx] : 0;
  // Planar arm in the XY plane: shoulder rotates about Z, elbow relative.
  shoulder.rotation.z = -j0;
  elbow.rotation.z = -j1;
  scrub.value = Math.round((idx / (n - 1)) * 100);
  readout.textContent =
    `t=${series.joints[0].t_s[idx].toFixed(2)}s  j0=${j0.toFixed(3)} rad  ` +
    `j1=${j1.toFixed(3)} rad  source=${series.source}`;
  renderer.render(scene, camera);
}

fetch("./sample_timeseries.json")
  .then((r) => r.json())
  .then((data) => {
    series = data;
    scrub.max = 100;
  })
  .catch((e) => {
    if (!liveFrame) {
      readout.textContent = "Failed to load sample_timeseries.json: " + e;
    }
  });

// The render loop runs regardless of which input mode delivers data:
// live frames take precedence, the static series is the fallback.
frame();
