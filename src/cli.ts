#!/usr/bin/env -S pnpm exec tsx --conditions=development

import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import {
  createRobotTools,
  createStationConnection,
  DEFAULT_STATION_URL,
} from "hebbian-rua";
import type {
  InferenceMode,
  ReasoningEffort,
} from "../../examples/typescript/agent/src/providers/types.js";
import {
  autoCalibrateOverhead,
  autoCalibrateWithBlock,
  pixelToWorldMm,
} from "./calibration.js";
import { formatLatencyComparison } from "./compare.js";
import { MemoryDb } from "./db.js";
import {
  DEFAULT_BACKGROUND_MODEL,
  DEFAULT_MAIN_MODEL,
  DEFAULT_MEMORY_DIR,
  DEFAULT_META_BASE_URL,
  DEFAULT_OVERHEAD_CAMERA,
  loadProjectEnv,
  resolveGeminiApiKey,
  resolveMetaApiKey,
} from "./env.js";
import { runLatencyOptimizedAgent } from "./loop.js";
import { MetaSam31Client } from "./sam31.js";
import { seedMemoryFromAgentRun } from "./seed.js";
import type { MemoryMode, ScenarioKind } from "./types.js";

function printHelp(): void {
  console.log(`Latency Reduction CLI — Overhead SAM 3.1 (Meta Model API) + Gemini Background Memory DB

Usage:
  pnpm exec tsx --conditions=development latency-reduction/src/cli.ts <command> [options]

Commands:
  run "<task>"         Run the Gemini agent (with Memory DB + SAM 3.1 or baseline --memory off)
  calibrate            4-point auto-calibration using gripper prompt
  calibrate-block      Zero-parallax 4-point tabletop calibration using the wooden block at Z=4mm
  sam "<prompt>"       Snap overhead camera (or --image <file>) and run Meta SAM 3.1 once
  seed                 Import an existing .agent-runs/<id> into SQLite Memory DB
  memory show          Inspect stored rig facts, calibration, playbooks, and episodes
  memory reset         Wipe all Memory DB data and saved keyframes
  memory clear-cal     Clear only overhead pixel->mm calibration points
  home                 Move arm to the canonical default start pose [200, 0, 75]mm (open=0.8)
  release              Gently drop block at current XY, open gripper, and return to default start pose
  compare              Print side-by-side latency comparison (Memory OFF vs Memory ON)

Common options:
  --server <url>           Station URL (default: HEBBIAN_STATION_URL or ${DEFAULT_STATION_URL})
  --arm <name>             Arm name (defaults to station's sole arm)
  --overhead <name>        Overhead camera name (default: "${DEFAULT_OVERHEAD_CAMERA}")
  --extra-cameras <names>  Comma-separated extra cameras for main model (e.g. "wrist")
  --memory-dir <path>      Memory DB directory (default: .agent-memory)

Run options:
  --memory <auto|off>      Enable memory router (auto) or cold baseline (off) (default: auto)
  --model <id>             Main Gemini model (default: ${DEFAULT_MAIN_MODEL})
  --bg-model <id>          Fast background Gemini model (default: ${DEFAULT_BACKGROUND_MODEL})
  --reasoning <level>      Base reasoning effort: low|medium|high|xhigh (default: high)
  --fast                   Use Gemini Priority tier (inferenceMode=fast)
  --no-adaptive            Disable scenario-based reasoning effort scaling
  --no-sam                 Skip Meta SAM 3.1 calls
  --no-per-turn            Disable live SAM 3.1 + Background Gemini updates after each arm move
  --no-learn               Do not update Memory DB after the run
  --scenario <kind>        PoC override: no_change | partial_change | major_change
  --max-turns <n>          Maximum main-model turns
  --record                 Record station MCAP during run

SAM / Seed options:
  --image <path>           Local JPEG path for 'sam' command instead of live station capture
  --prompt <phrase>        Gripper prompt for 'calibrate' (default: "robot gripper")
  --run-dir <path>         Path to .agent-runs/<id> for 'seed'

Env vars (.env):
  GEMINI_API_KEY           Required for main + background Gemini models
  MODEL_API_KEY            Required for hosted Meta Model API SAM 3.1 (https://api.meta.ai/v1)
`);
}

function splitCsv(value: string | undefined): string[] {
  if (!value) return [];
  return value
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

async function main(): Promise<number> {
  loadProjectEnv();
  const [command, ...rest] = process.argv.slice(2);
  if (!command || command === "-h" || command === "--help" || command === "help") {
    printHelp();
    return 0;
  }

  const parsed = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      help: { type: "boolean", short: "h" },
      server: { type: "string" },
      arm: { type: "string" },
      overhead: { type: "string" },
      "extra-cameras": { type: "string" },
      "optional-cameras": { type: "string" },
      "memory-dir": { type: "string" },
      memory: { type: "string" },
      model: { type: "string" },
      "bg-model": { type: "string" },
      reasoning: { type: "string" },
      fast: { type: "boolean" },
      "no-adaptive": { type: "boolean" },
      "no-sam": { type: "boolean" },
      "no-per-turn": { type: "boolean" },
      "no-learn": { type: "boolean" },
      scenario: { type: "string" },
      "max-turns": { type: "string" },
      record: { type: "boolean" },
      image: { type: "string" },
      prompt: { type: "string" },
      "run-dir": { type: "string" },
      profile: { type: "string" },
      "save-image": { type: "string" },
      debug: { type: "boolean" },
      "already-holding": { type: "boolean" },
    },
  });

  if (parsed.values.help) {
    printHelp();
    return 0;
  }

  const stationUrl =
    parsed.values.server ??
    process.env["HEBBIAN_STATION_URL"] ??
    DEFAULT_STATION_URL;
  const overheadCamera =
    parsed.values.overhead ??
    process.env["HEBBIAN_OVERHEAD_CAMERA"] ??
    DEFAULT_OVERHEAD_CAMERA;
  const memoryDir = resolve(
    parsed.values["memory-dir"] ??
      process.env["AGENT_MEMORY_DIR"] ??
      DEFAULT_MEMORY_DIR,
  );
  const metaBaseUrl =
    process.env["META_MODEL_API_BASE_URL"] ?? DEFAULT_META_BASE_URL;

  switch (command) {
    case "run": {
      const task = parsed.positionals.join(" ").trim();
      if (!task) {
        console.error('Pass a task, e.g.: run "pickup the block that you see"');
        return 1;
      }

      const memoryModeRaw = parsed.values.memory ?? "auto";
      if (memoryModeRaw !== "auto" && memoryModeRaw !== "off") {
        console.error("--memory must be 'auto' or 'off'");
        return 1;
      }
      const memoryMode: MemoryMode = memoryModeRaw;

      const reasoningRaw = parsed.values.reasoning ?? "high";
      if (
        reasoningRaw !== "low" &&
        reasoningRaw !== "medium" &&
        reasoningRaw !== "high" &&
        reasoningRaw !== "xhigh"
      ) {
        console.error("--reasoning must be low|medium|high|xhigh");
        return 1;
      }
      const reasoningEffort: ReasoningEffort = reasoningRaw;

      let scenarioOverride: Exclude<ScenarioKind, "cold"> | undefined;
      if (parsed.values.scenario !== undefined) {
        if (
          parsed.values.scenario !== "no_change" &&
          parsed.values.scenario !== "partial_change" &&
          parsed.values.scenario !== "major_change"
        ) {
          console.error(
            "--scenario must be no_change | partial_change | major_change",
          );
          return 1;
        }
        scenarioOverride = parsed.values.scenario;
      }

      const inferenceMode: InferenceMode = parsed.values.fast
        ? "fast"
        : "standard";
      const maxModelTurns = parsed.values["max-turns"]
        ? Number.parseInt(parsed.values["max-turns"], 10)
        : undefined;

      const geminiApiKey = resolveGeminiApiKey();
      const metaApiKey = resolveMetaApiKey();
      if (memoryMode === "auto" && !parsed.values["no-sam"] && !metaApiKey) {
        console.warn(
          "[warn] MODEL_API_KEY not set — continuing without SAM 3.1 (background Gemini + Memory DB still active).",
        );
      }

      const cancellation = new AbortController();
      for (const sig of ["SIGINT", "SIGTERM"] as const) {
        process.once(sig, () => {
          cancellation.abort();
          process.once(sig, () => process.exit(1));
        });
      }

      const result = await runLatencyOptimizedAgent(
        {
          stationUrl,
          ...(parsed.values.arm === undefined ? {} : { arm: parsed.values.arm }),
          task,
          overheadCamera,
          extraCameras: splitCsv(parsed.values["extra-cameras"]),
          optionalCameras: splitCsv(parsed.values["optional-cameras"]),
          mainModel: parsed.values.model ?? DEFAULT_MAIN_MODEL,
          backgroundModel:
            parsed.values["bg-model"] ?? DEFAULT_BACKGROUND_MODEL,
          reasoningEffort,
          inferenceMode,
          memoryMode,
          ...(scenarioOverride === undefined ? {} : { scenarioOverride }),
          learn: !parsed.values["no-learn"],
          useSam: !parsed.values["no-sam"],
          livePerTurnUpdates: !parsed.values["no-per-turn"],
          adaptiveReasoning: !parsed.values["no-adaptive"],
          ...(maxModelTurns === undefined ? {} : { maxModelTurns }),
          memoryDir,
          geminiApiKey,
          ...(metaApiKey === undefined ? {} : { metaApiKey }),
          metaBaseUrl,
          record: parsed.values.record ?? false,
        },
        { signal: cancellation.signal },
      );

      const m = result.metrics;
      console.log("");
      console.log("=== RUN LATENCY SUMMARY ===");
      console.log(
        `Outcome: ${m.outcome} | Mode: ${m.memoryMode} | Scenario: ${m.detectedScenario} | Reasoning: ${m.initialReasoningEffort}${m.escalated ? ` -> ${m.finalReasoningEffort} (escalated)` : ""}`,
      );
      console.log(
        `Total: ${(m.totalWallMs / 1000).toFixed(1)}s | Turns: ${m.turns} | SAM 3.1: ${m.samMs}ms | BG Gemini: ${m.backgroundModelMs}ms | Main Gemini: ${(m.mainModelMs / 1000).toFixed(1)}s | Arm Motion: ${(m.robotMotionMs / 1000).toFixed(1)}s`,
      );
      console.log(
        `Tokens: ${m.inputTokens} in (${m.cachedInputTokens} cached) / ${m.outputTokens} out (${m.reasoningTokens} reasoning)`,
      );
      console.log(`Result: ${m.result}`);

      // On a cancelled/stopped run, don't hang waiting on the background distiller
      if (m.outcome === "stopped") {
        await Promise.race([
          result.backgroundLearningDone,
          new Promise<void>((r) => setTimeout(r, 4000)),
        ]);
      } else {
        await result.backgroundLearningDone;
      }
      return m.outcome === "completed" ? 0 : 1;
    }

    case "calibrate": {
      const metaApiKey = resolveMetaApiKey();
      if (!metaApiKey) {
        console.error(
          "Missing MODEL_API_KEY in .env (required for Meta Model API SAM 3.1).",
        );
        return 1;
      }
      const db = new MemoryDb(memoryDir);
      try {
        const samClient = new MetaSam31Client({
          apiKey: metaApiKey,
          baseUrl: metaBaseUrl,
        });
        await autoCalibrateOverhead({
          stationUrl,
          ...(parsed.values.arm === undefined ? {} : { arm: parsed.values.arm }),
          overheadCamera,
          samClient,
          db,
          ...(parsed.values.prompt === undefined
            ? {}
            : { gripperPrompt: parsed.values.prompt }),
        });
      } finally {
        db.close();
      }
      return 0;
    }

    case "calibrate-block": {
      const metaApiKey = resolveMetaApiKey();
      if (!metaApiKey) {
        console.error(
          "Missing MODEL_API_KEY in .env (required for Meta Model API SAM 3.1).",
        );
        return 1;
      }
      const db = new MemoryDb(memoryDir);
      try {
        const samClient = new MetaSam31Client({
          apiKey: metaApiKey,
          baseUrl: metaBaseUrl,
        });
        await autoCalibrateWithBlock({
          stationUrl,
          ...(parsed.values.arm === undefined ? {} : { arm: parsed.values.arm }),
          overheadCamera,
          samClient,
          db,
          alreadyHolding: parsed.values["already-holding"] ?? false,
          ...(parsed.values.prompt === undefined
            ? {}
            : { blockPrompt: parsed.values.prompt }),
        });
      } finally {
        db.close();
      }
      return 0;
    }

    case "sam": {
      const prompt = parsed.positionals.join(" ").trim() || "wooden block";
      const metaApiKey = resolveMetaApiKey();
      if (!metaApiKey) {
        console.error(
          "Missing MODEL_API_KEY in .env (required for Meta Model API SAM 3.1).",
        );
        return 1;
      }
      const samClient = new MetaSam31Client({
        apiKey: metaApiKey,
        baseUrl: metaBaseUrl,
      });

      let jpeg: Uint8Array;
      let rigFingerprint: string | null = null;
      if (parsed.values.image) {
        jpeg = readFileSync(resolve(parsed.values.image));
      } else {
        const connection = createStationConnection(stationUrl, "agent");
        connection.start();
        try {
          const state = await connection.state();
          const arm = parsed.values.arm ?? state.arms[0]?.arm ?? "arm";
          const dbTmp = new MemoryDb(memoryDir);
          rigFingerprint = dbTmp.computeRigFingerprint({
            profile: state.robot ?? "so101",
            arm,
            overheadCamera,
          });
          dbTmp.close();
          const capture = await connection.captureObservation({
            arms: [],
            required_cameras: [overheadCamera],
            optional_cameras: [],
          });
          if (capture.status !== "observation_captured") {
            console.error(
              `Camera "${overheadCamera}" capture failed: ${capture.status}`,
            );
            return 1;
          }
          const frame = capture.cameras[overheadCamera];
          if (!frame) {
            console.error(`Camera "${overheadCamera}" returned no frame.`);
            return 1;
          }
          jpeg = Buffer.from(frame.jpeg_base64, "base64");
        } finally {
          connection.close();
        }
      }

      if (parsed.values["save-image"]) {
        writeFileSync(resolve(parsed.values["save-image"]), jpeg);
        console.log(`Saved frame (${jpeg.length} bytes) -> ${resolve(parsed.values["save-image"])}`);
      }

      const seg = await samClient.segment({ prompt, jpeg });
      console.log(
        `SAM 3.1 ("${prompt}"): ${seg.detections.length} detection(s) in ${seg.latencyMs}ms`,
      );
      if (parsed.values.debug) {
        console.log("Raw output_text:", JSON.stringify(seg.rawText.slice(0, 600)));
      }

      const db = new MemoryDb(memoryDir);
      const calibration = rigFingerprint
        ? db.getCalibration(rigFingerprint)
        : null;
      db.close();

      for (const det of seg.detections) {
        const worldXy = calibration
          ? pixelToWorldMm(calibration, det.centroidNorm[0], det.centroidNorm[1])
          : null;
        console.log(
          `  id=${det.objectId} conf=${det.confidence?.toFixed(3) ?? "?"} px=[${det.boxPx.x1},${det.boxPx.y1},${det.boxPx.x2},${det.boxPx.y2}] normCenter=(${det.centroidNorm[0]}, ${det.centroidNorm[1]}) area=${det.areaRatio}${
            worldXy ? ` -> calibratedWorldXY=[${worldXy[0]}, ${worldXy[1]}] mm` : ""
          }`,
        );
      }
      return 0;
    }

    case "seed": {
      const runDir = resolve(
        parsed.values["run-dir"] ??
          ".agent-runs/6632165c-2f8b-44a4-8c25-5da414354a2b",
      );
      const db = new MemoryDb(memoryDir);
      try {
        const seeded = seedMemoryFromAgentRun({
          runDir,
          db,
          overheadCamera,
          ...(parsed.values.arm === undefined ? {} : { arm: parsed.values.arm }),
          ...(parsed.values.profile === undefined
            ? {}
            : { profile: parsed.values.profile }),
        });
        console.log(
          `Seeded Memory DB at ${db.dbPath}\n  episode=${seeded.episodeId}\n  rigFingerprint=${seeded.rigFingerprint}\n  rigFacts=${seeded.factsSeeded}\n  playbookSeeded=${seeded.playbookSeeded}`,
        );
      } finally {
        db.close();
      }
      return 0;
    }

    case "memory": {
      const sub = parsed.positionals[0] ?? "show";
      const db = new MemoryDb(memoryDir);
      try {
        if (sub === "reset") {
          db.resetAll();
          console.log(`Cleared Memory DB at ${db.dbPath}`);
          return 0;
        }
        if (sub === "clear-cal") {
          db.clearCalibration();
          console.log(`Cleared overhead calibration in ${db.dbPath}`);
          return 0;
        }
        const facts = db.listAllRigFacts();
        const playbooks = db.listPlaybooks();
        const episodes = db.listEpisodes({ limit: 20 });
        console.log(`Memory DB: ${db.dbPath}`);
        console.log(`\nRig Facts (${facts.length}):`);
        for (const f of facts) {
          console.log(
            `  - [${f.category}] (${f.id}, conf=${f.confidence.toFixed(2)}, +${f.confirmCount}/-${f.contradictCount}) ${f.summary}`,
          );
        }
        console.log(`\nPlaybooks (${playbooks.length}):`);
        for (const p of playbooks) {
          console.log(
            `  - ${p.id} ("${p.taskPattern}", target="${p.targetConcept}", ${p.successCount} ok/${p.failCount} fail, safeZ=${p.safeGraspZMm}mm): ${p.summary}`,
          );
        }
        console.log(`\nRecent Episodes (${episodes.length}):`);
        for (const e of episodes) {
          console.log(
            `  - ${e.id.slice(0, 8)} [${e.memoryMode}/${e.detectedScenario}] ${e.outcome} ${e.turns} turns ${(e.totalWallMs / 1000).toFixed(1)}s — "${e.task}" (grasp=${e.graspPoseMm ? JSON.stringify(e.graspPoseMm) : "none"}, sam=${e.samDetections.length})`,
          );
        }
      } finally {
        db.close();
      }
      return 0;
    }

    case "home":
    case "release": {
      const isRelease = command === "release";
      const connection = createStationConnection(stationUrl, "agent");
      connection.start();
      try {
        const state = await connection.state();
        const arm = parsed.values.arm ?? state.arms[0]?.arm;
        if (!arm) {
          console.error("No arm reported by station");
          return 1;
        }
        const armSnap = state.arms.find((item) => item.arm === arm);
        const pos = armSnap?.tool?.position;
        const xMm = pos?.[0] !== undefined ? Math.round(pos[0] * 1000) : 200;
        const yMm = pos?.[1] !== undefined ? Math.round(pos[1] * 1000) : 0;
        const currentYawRad = armSnap?.tool?.orientation?.jaw_yaw_radians;
        const releaseYawDeg =
          currentYawRad !== undefined
            ? Math.round((currentYawRad * 180) / Math.PI)
            : 90;

        const lease = await connection.acquireLease(
          isRelease ? "release-and-home" : "move-default-start",
          {
            requiredCameras: [],
            onInterruption: "return_lease",
          },
        );
        const robot = createRobotTools({
          connection,
          lease,
          arm,
          cameras: [],
          optionalCameras: [],
        });
        try {
          const obs = await robot.observeWhenReady({ note: command });
          const defaultHomeStep = {
            goal: {
              position_mm: [200, 0, 75],
              orientation: { approach: "down", jaw_yaw_degrees: 90 },
            },
            gripper_opening: 0.8,
            max_joint_speed_degrees_per_second: 80,
          };
          const steps = isRelease
            ? [
                {
                  goal: {
                    position_mm: [xMm, yMm, 12],
                    orientation: {
                      approach: "down",
                      jaw_yaw_degrees: releaseYawDeg,
                    },
                  },
                  max_joint_speed_degrees_per_second: 60,
                },
                {
                  gripper_opening: 0.9,
                  max_joint_speed_degrees_per_second: 80,
                },
                {
                  goal: {
                    position_mm: [xMm, yMm, 75],
                    orientation: {
                      approach: "down",
                      jaw_yaw_degrees: releaseYawDeg,
                    },
                  },
                  max_joint_speed_degrees_per_second: 80,
                },
                defaultHomeStep,
              ]
            : [defaultHomeStep];

          console.log(
            isRelease
              ? `Releasing at [${xMm}, ${yMm}, 12]mm and returning to default start [200, 0, 75]mm...`
              : `Moving to default start pose [200, 0, 75]mm (jaw_yaw=90°, grip=0.8)...`,
          );
          await robot.execute(
            [
              {
                id: `${command}_seq`,
                name: "action_sequence",
                arguments: { steps },
              },
            ],
            obs.revisions,
          );
          console.log(
            isRelease
              ? "Released and returned to default start pose [200, 0, 75]mm."
              : "At default start pose [200, 0, 75]mm.",
          );
        } finally {
          robot.close();
          await lease.return();
        }
      } finally {
        connection.close();
      }
      return 0;
    }

    case "compare": {
      const db = new MemoryDb(memoryDir);
      try {
        console.log(formatLatencyComparison(db));
      } finally {
        db.close();
      }
      return 0;
    }

    default:
      console.error(`Unknown command: ${command}`);
      printHelp();
      return 1;
  }
}

main().then(
  (code) => process.exit(code),
  (error: unknown) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  },
);
