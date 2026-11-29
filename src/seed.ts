import { readFileSync } from "node:fs";
import { join } from "node:path";
import { inferTargetConceptFast } from "./background-gemini.js";
import { type MemoryDb, normalizeTaskText } from "./db.js";
import type { ActionStepSummary, EpisodeRecord } from "./types.js";

export interface SeedFromRunOptions {
  runDir: string;
  db: MemoryDb;
  profile?: string;
  arm?: string;
  overheadCamera: string;
}

export interface SeedResult {
  episodeId: string;
  rigFingerprint: string;
  factsSeeded: number;
  playbookSeeded: boolean;
}

/**
 * Seeds the SQLite Memory DB from an existing `.agent-runs/<id>` directory
 * (such as your completed 9m14s baseline run `6632165c-2f8b-44a4-8c25-5da414354a2b`).
 * Extracts durable rig facts, grasp playbook, failure lessons, and baseline timing
 * so you can immediately run warm-vs-cold latency comparisons.
 */
export function seedMemoryFromAgentRun(options: SeedFromRunOptions): SeedResult {
  const metadataPath = join(options.runDir, "metadata.json");
  const outputPath = join(options.runDir, "output.jsonl");

  const meta = JSON.parse(readFileSync(metadataPath, "utf8")) as {
    id: string;
    createdAt: number;
    request: {
      arm?: string;
      task: string;
      settings?: { reasoningEffort?: string };
    };
    phase: {
      startedAt?: number;
      endedAt?: number;
      outcome?: { kind?: string };
      response?: string;
    };
    usage?: {
      turns?: number;
      input_tokens?: number;
      cached_input_tokens?: number;
      output_tokens?: number;
      reasoning_tokens?: number;
    };
  };

  const lines = readFileSync(outputPath, "utf8")
    .split("\n")
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l) as { timestamp: number; line: string });

  const arm = options.arm ?? meta.request.arm ?? "arm";
  const profile = options.profile ?? "so101";
  const rigFingerprint = options.db.computeRigFingerprint({
    profile,
    arm,
    overheadCamera: options.overheadCamera,
  });

  // Extract latest update_notes, winning action sequences, and grasp pose from output.jsonl
  let latestNotes: string[] = [];
  const allSequences: ActionStepSummary[][] = [];
  let graspPoseMm: [number, number, number] | null = null;
  let graspYawDegrees: number | null = 90;
  let graspOpening: number | null = null;

  for (const row of lines) {
    const line = row.line;
    if (line.startsWith("update_notes ")) {
      const jsonPart = line.slice("update_notes ".length).split(" -> ")[0];
      if (jsonPart) {
        try {
          const parsed = JSON.parse(jsonPart) as { notes?: string[] };
          if (Array.isArray(parsed.notes)) latestNotes = parsed.notes;
        } catch {
          // ignore malformed line
        }
      }
    } else if (line.startsWith("action_sequence ")) {
      const [callPart, resultPart] = line
        .slice("action_sequence ".length)
        .split(" -> ");
      if (!callPart) continue;
      try {
        const parsed = JSON.parse(callPart) as {
          steps?: Array<{
            goal?: {
              position_mm?: [number, number, number];
              orientation?: { approach?: string; jaw_yaw_degrees?: number };
            };
            gripper_opening?: number;
            max_joint_speed_degrees_per_second?: number;
          }>;
        };
        if (!Array.isArray(parsed.steps)) continue;
        const seq: ActionStepSummary[] = [];
        let lastPos: [number, number, number] | null = null;
        let lastYaw: number | null = null;
        for (const s of parsed.steps) {
          const item: ActionStepSummary = {};
          if (s.goal?.position_mm) {
            item.positionMm = s.goal.position_mm;
            lastPos = s.goal.position_mm;
          }
          if (s.goal?.orientation?.approach) {
            item.approach = s.goal.orientation.approach;
          }
          if (s.goal?.orientation?.jaw_yaw_degrees !== undefined) {
            item.jawYawDegrees = s.goal.orientation.jaw_yaw_degrees;
            lastYaw = s.goal.orientation.jaw_yaw_degrees;
          }
          if (s.gripper_opening !== undefined) {
            item.gripperOpening = s.gripper_opening;
            if (s.gripper_opening <= 0.25 && lastPos) {
              graspPoseMm = lastPos;
              graspYawDegrees = lastYaw ?? 90;
              const match = /"gripper_opening"\s*:\s*([0-9.]+)/.exec(
                resultPart ?? "",
              );
              if (match?.[1]) graspOpening = Number(match[1]);
            }
          }
          if (s.max_joint_speed_degrees_per_second !== undefined) {
            item.maxJointSpeedDegreesPerSecond =
              s.max_joint_speed_degrees_per_second;
          }
          seq.push(item);
        }
        if (seq.length > 0) allSequences.push(seq);
      } catch {
        // ignore malformed line
      }
    }
  }

  // Fallback grasp opening from final response text if present
  if (graspOpening === null && meta.phase.response) {
    const match = /opening\s+([0-9.]+)/i.exec(meta.phase.response);
    if (match?.[1]) graspOpening = Number(match[1]);
  }

  const totalWallMs =
    meta.phase.endedAt && meta.phase.startedAt
      ? meta.phase.endedAt - meta.phase.startedAt
      : 0;

  // Estimate robot motion ms from action_sequence timestamps
  let robotMotionMs = 0;
  for (let i = 1; i < lines.length; i += 1) {
    const curr = lines[i];
    const prev = lines[i - 1];
    if (curr && prev && curr.line.startsWith("action_sequence ")) {
      robotMotionMs += Math.max(0, curr.timestamp - prev.timestamp);
    }
  }

  const targetConcept = inferTargetConceptFast(meta.request.task);
  const outcomeRaw = meta.phase.outcome?.kind;
  const outcome: EpisodeRecord["outcome"] =
    outcomeRaw === "completed" ||
    outcomeRaw === "stopped" ||
    outcomeRaw === "incomplete" ||
    outcomeRaw === "failed"
      ? outcomeRaw
      : "completed";

  const winningSequence = allSequences.slice(-2).flat();
  const episode: EpisodeRecord = {
    id: meta.id,
    rigFingerprint,
    task: meta.request.task,
    normalizedTask: normalizeTaskText(meta.request.task),
    targetConcept: targetConcept === "block" ? "wooden block" : targetConcept,
    outcome,
    overheadCamera: options.overheadCamera,
    keyframePath: null,
    samDetections: [],
    graspPoseMm,
    graspYawDegrees,
    graspGripperOpening: graspOpening,
    winningSequence,
    lessons: latestNotes,
    notes: latestNotes,
    turns: meta.usage?.turns ?? 0,
    totalWallMs,
    mainModelMs: Math.max(0, totalWallMs - robotMotionMs),
    robotMotionMs,
    samMs: 0,
    backgroundModelMs: 0,
    memoryMode: "off",
    detectedScenario: "cold",
    reasoningEffortUsed: meta.request.settings?.reasoningEffort ?? "high",
    escalated: false,
    inputTokens: meta.usage?.input_tokens ?? 0,
    cachedInputTokens: meta.usage?.cached_input_tokens ?? 0,
    outputTokens: meta.usage?.output_tokens ?? 0,
    reasoningTokens: meta.usage?.reasoning_tokens ?? 0,
    createdAt: meta.createdAt,
  };

  options.db.saveEpisode(episode);

  // Seed durable rig facts learned in that run
  const now = Date.now();
  let factsSeeded = 0;
  const seedFacts = [
    {
      id: "wrist_camera_axes_down_yaw90",
      category: "camera_axes" as const,
      summary:
        "At approach=down, jaw_yaw=90: UP in wrist image = +X, LEFT = +Y, RIGHT = -Y; fixed finger is LEFT, moving finger is RIGHT.",
      confidence: 0.9,
    },
    {
      id: "vantage_pose_topdown",
      category: "vantage_pose" as const,
      summary:
        "Top-down reachable vantage pose is around [180, -15, 90] mm with approach=down, jaw_yaw=90 (Z=120mm is unreachable; jaw_yaw reachable band ~4..342 deg).",
      confidence: 0.9,
    },
    {
      id: "tabletop_safe_grasp_z",
      category: "surface_z" as const,
      summary:
        "Safe tabletop grasp height for a ~30mm block is Z=2mm (within surface guard). Descending only to Z=12..16mm catches the top rim and causes the block to slip toward +Y.",
      confidence: 0.92,
    },
    ...(graspOpening !== null
      ? [
          {
            id: "block_grasp_opening_signature",
            category: "gripper" as const,
            summary: `A solid grasp on the ~30mm wooden block triggers stopped_short near gripper_opening=${graspOpening.toFixed(4)} (open to 0.8 before descending).`,
            confidence: 0.9,
          },
        ]
      : []),
  ];

  for (const fact of seedFacts) {
    options.db.upsertRigFact({
      ...fact,
      rigFingerprint,
      data: {},
      confirmCount: 1,
      contradictCount: 0,
      updatedAt: now,
    });
    factsSeeded += 1;
  }

  options.db.upsertPlaybook({
    id: "pickup_wooden_block",
    rigFingerprint,
    taskPattern: "pickup block",
    targetConcept: "wooden block",
    summary:
      "Use overhead SAM 3.1 target XY (or quick visual check at Z=45mm), open gripper to 0.8, descend cleanly to Z=2mm at approach=down jaw_yaw=90, close gripper to 0.0 (expect stopped_short ~0.16..0.22), and lift to Z=90mm.",
    steps: [
      "Hover above target XY at Z=45mm with approach=down, jaw_yaw=90, gripper_opening=0.8",
      "Verify alignment visually if shifted, then batch descend to Z=2mm -> close gripper to 0.0 -> lift to Z=90mm",
      "Confirm stopped_short opening (~0.15..0.25) and visual grasp before calling finish",
    ],
    pitfalls: [
      "Do not grasp at Z=12..16mm — fingers barely catch the top rim and push the block toward +Y",
      "Avoid wasting separate preview_pose turns on already-known reachable poses (Z=2..90mm, jaw_yaw=90)",
    ],
    expectedGraspOpeningRange:
      graspOpening !== null
        ? [
            Math.max(0.05, Math.round((graspOpening - 0.05) * 100) / 100),
            Math.min(0.45, Math.round((graspOpening + 0.06) * 100) / 100),
          ]
        : [0.14, 0.25],
    safeGraspZMm: graspPoseMm ? graspPoseMm[2] : 2,
    successCount: outcome === "completed" ? 1 : 0,
    failCount: outcome === "completed" ? 0 : 1,
    updatedAt: now,
  });

  return {
    episodeId: episode.id,
    rigFingerprint,
    factsSeeded,
    playbookSeeded: true,
  };
}
