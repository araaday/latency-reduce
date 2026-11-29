<div align="center">

<h1>⚡ latency-reduce</h1>

<p>
  <strong>6.3× faster VLM-driven robot manipulation via Overhead SAM 3.1, 2D Planar Homography, and an Asynchronous Gemini Memory DB.</strong>
</p>

<p>
  <a href="https://github.com/araaday/latency-reduce"><img src="https://img.shields.io/badge/status-experimental-orange?style=flat-square" alt="Status" /></a>
  <a href="https://www.typescriptlang.org/"><img src="https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" /></a>
  <a href="https://nodejs.org/api/sqlite.html"><img src="https://img.shields.io/badge/SQLite-node%3Asqlite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="node:sqlite" /></a>
  <a href="https://ai.google.dev/"><img src="https://img.shields.io/badge/Gemini-Dual--Model%20Loop-4285F4?style=flat-square&logo=google&logoColor=white" alt="Gemini" /></a>
  <a href="https://api.meta.ai/"><img src="https://img.shields.io/badge/Meta%20SAM%203.1-Hosted%20API-0668E1?style=flat-square&logo=meta&logoColor=white" alt="Meta SAM 3.1" /></a>
  <a href="https://mujoco.org/"><img src="https://img.shields.io/badge/Sim-MuJoCo%20SO--101-7B2CBF?style=flat-square" alt="MuJoCo" /></a>
</p>

<p>
  <a href="#-benchmarks">Benchmarks</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-cli-reference">CLI Reference</a> •
  <a href="#-mujoco-simulation--teleport-api">MuJoCo Sim</a> •
  <a href="#-programmatic-api">API</a>
</p>

</div>

---

## 🧠 Why This Exists

Frontier VLM robot agents are remarkably capable—and painfully slow. Every time you ask a cold agent to *"pick up the block"*, it burns **9–11 minutes, 14–21 turns, and ~870k tokens** rediscovering the exact same physical truths from scratch:

- Which camera is fixed overhead vs. mounted on the wrist
- Which direction `+X` and `+Y` point in image coordinates
- How low `Z` can safely go before colliding with the table
- Where the object actually sits in robot world millimeters

**`latency-reduce`** eliminates that amnesia without taking control away from the main reasoning model. It pairs a **zero-dependency SQLite episodic memory (`node:sqlite`)**, **Meta SAM 3.1** on a fixed overhead camera, and a **fast background Gemini observer** (`thinking_level: low`) that feeds calibrated priors, live per-turn object deltas, and adaptive reasoning budgets into the main Gemini control loop—then distills new rig facts and playbooks **asynchronously off the critical path**.

> **Core philosophy:** Memory is strictly an *advisory prior*, never a hardcoded script. The main Gemini agent owns every motion decision and automatically escalates to `high` reasoning the instant anything diverges from expectation.

---

## 📊 Benchmarks

Measured end-to-end on the SO-101 arm task `"pickup the block that you see"` (real recorded runs from `.agent-memory/benchmarks.jsonl` and baseline run `6632165c`):

| Run Mode | Scenario | Effort | Turns | Lookup (SAM+BG) | Main Model | Arm Motion | **Total Wall Time** | Output Tokens | Input Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`6632165c`) | `cold` | `high` | 21 | — | — | — | **554.0s** *(9m 14s)* | — | — |
| **Cold Start** (`c997009a`) | `cold` | `high` | 14 | 2.7s | 600.6s | 37.8s | **641.9s** *(10m 42s)* | 54,737 *(50.6k reasoning)* | 873,059 |
| **Memory ON** (`b603f612`) | `partial_change` | `medium→high` | **4** | 7.0s | **86.9s** | **7.2s** | **101.5s** *(1m 41s)* | **5,746** *(5.2k reasoning)* | **60,736** |

<div align="center">

| ⚡ Wall-Clock Speedup | 📉 Turn Reduction | 🪙 Output Token Savings | 🧠 Input Token Savings |
| :---: | :---: | :---: | :---: |
| **6.3× faster** *(−84.2%)* | **14 → 4 turns** *(−71%)* | **−89.5%** | **−93.0%** |

</div>

---

## ✨ Key Capabilities

- **🎯 Hosted Meta SAM 3.1 Perception (`sam-3.1`)** — Zero-SDK SSE streaming client over `POST /v1/responses` with custom `<|box;...|>` / `<|mask;...|>` token parsing, normalized centroid tracking, and concurrent multi-concept segmentation (`segmentMany`).
- **📐 Zero-Parallax 2D Planar Homography** — Fits an exact 8-DOF planar homography (`A^T A h = A^T b`) from 4 tabletop calibration points (falling back to 2D affine with 3 points) to handle angled overhead cameras accurately. Includes `calibrate-block` at tabletop height (`Z = 4mm`) so fixed-finger TCP offset is baked straight into the mapping.
- **⚡ Parallel Pre-Run Scene Router** — Fires SAM 3.1 (overhead) and Background Gemini (overhead + wrist + reference keyframe) in parallel before Turn 1, classifying the workspace into `cold` / `no_change` / `partial_change` / `major_change` with geometric safety guards.
- **🎚️ Adaptive Reasoning + Instant Auto-Escalation** — Starts `no_change` runs at `low` effort and `partial_change` at `medium`, then automatically escalates to `high` on any tool error, `pose_limited`/`unreachable` response, empty-air gripper close (`measured_angle_degrees < 5°`), or per-turn scene contradiction.
- **📡 Live Per-Turn Perception Feed** — After every `action_sequence`, runs SAM 3.1 + Background Gemini concurrently (~3–4s) to detect nudges (`stationary` / `nudged_or_moved` / `lifted_or_displaced`), surface memory contradictions, and update world XY targets without ever issuing action commands.
- **🧬 Off-Critical-Path Async Distillation + Self-Calibration** — After the run finishes, Background Gemini asynchronously distills durable rig facts, failure pitfalls, and playbooks into SQLite (`0ms` added to wall time). Clean first-attempt grasps automatically append new anchor points and refit the homography.
- **🗄️ Zero-Dependency `node:sqlite` Memory DB** — Single-file WAL-mode SQLite store (`.agent-memory/memory.db`) scoped by SHA-256 rig fingerprint (`profile | arm | overheadCamera`), plus saved keyframes and JSONL benchmark logs.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    CAM["📷 Overhead + Wrist Cameras"] --> PAR

    subgraph PAR["Pre-Run Router (Parallel, ~3–7s)"]
        direction LR
        SAM["Meta SAM 3.1<br/>(Overhead Box + Centroid)"]
        BG["Background Gemini<br/>(thinking_level: low)<br/>Visual Diff vs. Keyframe"]
    end

    DB[("🗄️ SQLite Memory DB<br/>rig_facts · calibrations<br/>episodes · playbooks")] <--> PAR
    SAM --> HOMO["📐 2D Planar Homography<br/>pixel (u,v) → TCP [X, Y] mm"]
    HOMO --> CLASS
    BG --> CLASS

    CLASS{"Scene Classifier<br/>+ Safety Guards"}
    CLASS -->|no_change| LOW["Main Gemini · effort: LOW"]
    CLASS -->|partial_change| MED["Main Gemini · effort: MEDIUM"]
    CLASS -->|major_change / cold| HIGH["Main Gemini · effort: HIGH"]

    LOW & MED & HIGH --> LOOP["🦾 SO-101 action_sequence"]
    LOOP -->|"anomaly / missed grasp (<5°)"| ESC["⬆️ Auto-Escalate → HIGH"]
    ESC --> LOOP

    LOOP -->|"post-motion frame"| TURN["📡 Live Per-Turn Update<br/>(SAM 3.1 ∥ BG Gemini)"]
    TURN -->|"factual delta + TCP XY"| LOOP

    LOOP -->|"run finished"| DISTILL["🧬 Async Background Writer<br/>(0ms on critical path)<br/>Distills Facts, Playbooks & Anchors"]
    DISTILL --> DB
```

### Adaptive Routing & Safety Rules

| Classified Scenario | Trigger Condition | Initial Reasoning | Prompt Prior Injected |
| :--- | :--- | :---: | :--- |
| **`no_change`** | SAM centroid shift `≤ 0.018`, area diff `≤ 25%`, BG confirms | `low` | Exact anchor XY, rig facts, playbook, **previous winning sequence** |
| **`partial_change`** | Same object shifted/rotated, area diff `≤ 65%` | `medium` | Calibrated target XY + world shift `(dX, dY)` mm, recent anchors, rig facts, playbook |
| **`major_change`** | 0 SAM detections, area diff `> 65%`, obstacle, or BG anomaly | `high` | Rig facts + playbook only (fresh spatial exploration) |
| **`cold`** | Empty DB for rig fingerprint | User default (`high`) | Live SAM detection only (no prior bias) |

> **Safety Guard:** Geometric shifts from SAM 3.1 always override optimistic semantic guesses—the router will never classify a run as `no_change` if SAM detects a spatial shift or zero matches.

---

## 🚀 Quick Start

### Prerequisites

- **Node.js 22.5+** (uses built-in `node:sqlite` and `process.loadEnvFile`)
- **pnpm** + **tsx** (from the parent `rua` workspace)
- Running Hebbian RUA station (physical SO-101 hardware or the included MuJoCo sim)
- API keys for **Google Gemini** and **Meta Model API (SAM 3.1)**

### 1. Configure Environment

Add your keys to `.env` in the repository root:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
MODEL_API_KEY=your_meta_model_api_key

# Optional overrides
# HEBBIAN_STATION_URL=http://127.0.0.1:8765
# HEBBIAN_OVERHEAD_CAMERA=overhead
# AGENT_MEMORY_DIR=.agent-memory
# META_MODEL_API_BASE_URL=https://api.meta.ai/v1
```

### 2. Calibrate the Overhead Camera

Pick the calibration mode matching your setup (run from the workspace root):

```bash
# Recommended: Zero-parallax 4-point tabletop homography using the actual block at Z=4mm
# (bakes fixed-finger TCP offset directly into pixel -> world XY)
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts calibrate-block --overhead overhead

# Alternative: 4-point auto-calibration tracking the gripper itself at Z=55mm
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts calibrate --overhead overhead
```

### 3. Verify SAM 3.1 Localization

```bash
# Snap the live overhead camera and project detections into calibrated world mm
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts sam "wooden block" --overhead overhead

# Or test offline against any local JPEG
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts sam "wooden block" --image path/to/frame.jpg
```

### 4. Run Warm vs. Cold & Benchmark

```bash
# Optional: seed initial rig facts & baseline (9m14s / 21 turns) from a previous .agent-runs/<id>
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts seed --overhead overhead

# Run WITH Memory DB + SAM 3.1 + Live Per-Turn Updates
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts run "pickup the block that you see" \
  --overhead overhead --extra-cameras wrist

# Run cold baseline WITHOUT memory for A/B comparison
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts run "pickup the block that you see" \
  --overhead overhead --extra-cameras wrist --memory off

# Print the side-by-side latency & speedup table
pnpm exec tsx --conditions=development latency-reduction/src/cli.ts compare
```

---

## 🛠️ CLI Reference

All commands run via `pnpm exec tsx --conditions=development latency-reduction/src/cli.ts <command>` (or via `pnpm --filter @hebbian/latency-reduction <script>`):

| Command | Description |
| :--- | :--- |
| `run "<task>"` | Run the Gemini agent with Memory DB + SAM 3.1 (`--memory auto`) or cold baseline (`--memory off`) |
| `calibrate` | 4-point auto-calibration at `Z=55mm` tracking `"robot gripper"` |
| `calibrate-block` | Zero-parallax 4-point tabletop homography at `Z=4mm` holding the target block (`--already-holding` skips handoff) |
| `sam "<prompt>"` | One-shot Meta SAM 3.1 segmentation on live overhead frame (or `--image <path>`) with calibrated XY projection |
| `seed` | Import an existing `.agent-runs/<id>` directory into SQLite as baseline + rig facts + playbook |
| `memory show` | Inspect stored rig facts, playbooks, and recent episodes |
| `memory reset` | Wipe all SQLite tables and saved keyframe JPEGs |
| `memory clear-cal` | Clear only stored overhead calibration points and homography |
| `home` | Move arm to canonical default start pose `[200, 0, 75] mm` (`jaw_yaw=90°`, `grip=0.8`) |
| `release` | Gently lower to `Z=12mm` at current XY, open gripper, and return to start pose |
| `compare` | Render side-by-side latency, turn count, token usage, and speedup report |

<details>
<summary><strong>Full CLI Flags &amp; Options</strong></summary>

#### Common Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--server <url>` | `HEBBIAN_STATION_URL` / station default | Hebbian RUA station URL |
| `--arm <name>` | Station's sole arm | Target robot arm name |
| `--overhead <name>` | `overhead` | Fixed overhead camera name |
| `--extra-cameras <csv>` | `""` | Additional cameras for main model (e.g. `wrist`) |
| `--optional-cameras <csv>` | `""` | Non-required cameras |
| `--memory-dir <path>` | `.agent-memory` | Directory for `memory.db`, `frames/`, `logs/`, `benchmarks.jsonl` |

#### `run` Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--memory <auto\|off>` | `auto` | Enable memory router or run cold baseline |
| `--model <id>` | `gemini-4-neon` | Main planning & control Gemini model |
| `--bg-model <id>` | `gemini-4-argon` | Fast background observer & distiller model (`thinking_level: low`) |
| `--reasoning <level>` | `high` | Base effort: `low \| medium \| high \| xhigh` |
| `--fast` | `false` | Use Gemini Priority tier (`service_tier: "priority"`) |
| `--no-adaptive` | `false` | Disable scenario-based reasoning effort scaling |
| `--no-sam` | `false` | Skip Meta SAM 3.1 calls |
| `--no-per-turn` | `false` | Disable live SAM 3.1 + BG Gemini updates after each arm move |
| `--no-learn` | `false` | Do not distill run outcomes into SQLite afterward |
| `--scenario <kind>` | auto | Force `no_change \| partial_change \| major_change` for benchmarking |
| `--max-turns <n>` | unlimited | Cap main-model turns |
| `--record` | `false` | Record station MCAP telemetry during the run |

#### `sam` / `calibrate` / `seed` Options
| Flag | Description |
| :--- | :--- |
| `--image <path>` | Local JPEG path for `sam` instead of live camera capture |
| `--save-image <path>` | Save the captured overhead JPEG during `sam` |
| `--debug` | Print raw SAM 3.1 `output_text` token stream |
| `--prompt <phrase>` | Custom prompt for `calibrate` (`"robot gripper"`) or `calibrate-block` (`"wooden block"`) |
| `--already-holding` | Skip the 4-second handoff pause during `calibrate-block` |
| `--run-dir <path>` | Source `.agent-runs/<id>` directory for `seed` |

</details>

---

## 🧪 MuJoCo Simulation & Teleport API

No physical arm at your desk? `sim/run_sim.py` spins up an SO-101 MuJoCo environment (`sim/environment.xml`) with a **30mm freejoint wooden cube**, an unobstructed elevated 3/4 `overview` camera + `wrist` camera, and a **live HTTP control server** so you can reposition the block between `no_change` / `partial_change` benchmark runs without restarting the simulator.

```bash
# Launch MuJoCo sim pointing at your station socket directory
uv run python latency-reduction/sim/run_sim.py /path/to/station/sockets \
  --block-x 0.22 --block-y 0.02 --control-port 8798
```

```bash
# Query current block position (mm)
curl http://127.0.0.1:8798/block

# Teleport the wooden block to a new tabletop coordinate mid-session!
curl -X POST http://127.0.0.1:8798/block \
  -H "Content-Type: application/json" \
  -d '{"x_mm": 235, "y_mm": -35}'
```

### Offline Dry-Run Harness (Zero Robot Motion)

Validate 2D homography accuracy, live SAM 3.1 latency, Background Gemini classification, and prompt token budgets against saved keyframes without moving the arm or invoking Main Gemini:

```bash
pnpm exec tsx --conditions=development latency-reduction/src/dry-run.ts
```

---

## 📦 Programmatic API

`@hebbian/latency-reduction` exports all core primitives from `src/index.ts`:

```ts
import {
  runLatencyOptimizedAgent,
  MemoryDb,
  MetaSam31Client,
  BackgroundGeminiClient,
  buildMemoryBrief,
  formatLatencyComparison,
  DEFAULT_MAIN_MODEL,
  DEFAULT_BACKGROUND_MODEL,
  DEFAULT_META_BASE_URL,
} from "@hebbian/latency-reduction";

const { metrics, brief, backgroundLearningDone } = await runLatencyOptimizedAgent({
  stationUrl: "http://127.0.0.1:8765",
  task: "pickup the block that you see",
  overheadCamera: "overhead",
  extraCameras: ["wrist"],
  optionalCameras: [],
  mainModel: DEFAULT_MAIN_MODEL,
  backgroundModel: DEFAULT_BACKGROUND_MODEL,
  reasoningEffort: "high",
  inferenceMode: "standard",
  memoryMode: "auto",
  learn: true,
  useSam: true,
  livePerTurnUpdates: true,
  adaptiveReasoning: true,
  memoryDir: ".agent-memory",
  geminiApiKey: process.env.GEMINI_API_KEY!,
  metaApiKey: process.env.MODEL_API_KEY,
  metaBaseUrl: DEFAULT_META_BASE_URL,
  record: false,
});

console.log(`${metrics.detectedScenario}: ${(metrics.totalWallMs / 1000).toFixed(1)}s in ${metrics.turns} turns`);
await backgroundLearningDone;
```

---

## 🗄️ SQLite Memory Schema

Stored at `.agent-memory/memory.db` in WAL mode with strict Zod validation on every read/write:

<details>
<summary><strong>Inspect the 5 Tables</strong></summary>

| Table | Purpose |
| :--- | :--- |
| `rig_facts` | Durable hardware & camera priors (`camera_axes`, `vantage_pose`, `surface_z`, `gripper`, `workspace_limits`, `general`) with Bayesian-style `confidence`, `confirm_count`, and `contradict_count` decay (`× 0.6`) |
| `calibrations` | Fitted 2D affine + 8-DOF planar homography transform, RMSE (mm), and calibration mode (`tcp_grasp` vs `gripper_pcb`) per rig fingerprint |
| `calibration_points` | Individual `(u, v) ↔ (x_mm, y_mm, z_mm)` correspondences from `auto_calibrate`, `grasp_episode` (clean first-attempt self-calibration), or `manual` entry |
| `episodes` | Full episode history: task, target concept, overhead keyframe path, SAM 3.1 detections, achieved grasp pose/yaw/contact angle, winning sequence, and full latency/token telemetry |
| `playbooks` | Distilled task strategies with ordered steps, learned pitfalls, safe grasp `Z` (mm), expected `stopped_short` opening ranges, and success/fail counters |

</details>

---

## 📂 Project Structure

```text
latency-reduction/
├── src/
│   ├── cli.ts                # Full CLI (run, calibrate, calibrate-block, sam, seed, memory, compare, home, release)
│   ├── loop.ts               # Main Gemini control loop, adaptive effort, auto-escalation & async distillation
│   ├── router.ts             # Parallel pre-run scene router & live per-turn perception updates
│   ├── sam31.ts              # Zero-dependency Meta SAM 3.1 SSE client + <|box|>/<|mask|> parser
│   ├── background-gemini.ts  # Fast Gemini Interactions client (thinking_level: low) for scene diff & distillation
│   ├── calibration.ts        # 2D affine & 8-DOF planar homography solver + 4-point auto-calibration routines
│   ├── db.ts                 # Built-in node:sqlite WAL Memory DB + episode/playbook Jaccard retrieval
│   ├── prompt.ts             # Cache-stable Camera Context, Memory Brief & Live Turn Feed formatters
│   ├── compare.ts            # Side-by-side latency, turn, token & speedup reporter
│   ├── seed.ts               # Importer for historical .agent-runs/<id> baselines
│   ├── logger.ts             # Structured turn-by-turn console & raw file trace logger
│   ├── dry-run.ts            # Offline benchmark harness against saved frames + homography verification
│   ├── env.ts                # Model defaults & .env / API key resolution
│   ├── types.ts              # Zod schemas & TypeScript domain types
│   └── index.ts              # Package entrypoint
├── sim/
│   ├── run_sim.py            # SO-101 MuJoCo runner with live HTTP block teleport server
│   └── environment.xml       # Tabletop + 30mm freejoint wooden cube MuJoCo scene
├── package.json
└── tsconfig.json
```

---

## 🗺️ Roadmap

- [x] Hosted Meta SAM 3.1 SSE client & token grammar parser
- [x] Zero-parallax 4-point tabletop planar homography (`calibrate-block`)
- [x] Parallel pre-run scene router (`no_change` / `partial_change` / `major_change`)
- [x] Adaptive reasoning effort + automatic escalation on missed grasps & faults
- [x] Live per-turn SAM 3.1 + Background Gemini factual feed updates
- [x] Off-critical-path async memory distillation & clean-anchor self-calibration
- [x] MuJoCo SO-101 harness with live HTTP block teleporting
- [ ] Multi-object relational tracking (pick-and-place / stacking with target + destination SAM masks)
- [ ] Oriented bounding-box / mask PCA for automatic jaw yaw initialization
- [ ] Cross-rig transfer of generic playbooks while keeping rig-specific calibrations isolated

---

<div align="center">
  <sub>Built for low-latency embodied agents on <a href="https://github.com/araaday/latency-reduce">Hebbian RUA + SO-101</a>.</sub>
</div>
