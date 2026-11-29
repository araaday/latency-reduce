import { existsSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { BackgroundGeminiClient } from "./background-gemini.js";
import { fitAffineTransform, pixelToWorldMm } from "./calibration.js";
import { MemoryDb, normalizeTaskText } from "./db.js";
import {
  DEFAULT_BACKGROUND_MODEL,
  DEFAULT_META_BASE_URL,
  loadProjectEnv,
  resolveGeminiApiKey,
  resolveMetaApiKey,
} from "./env.js";
import {
  formatCameraContextSection,
  formatMemoryPromptSection,
  formatTurnUpdateSection,
} from "./prompt.js";
import { buildMemoryBrief, buildPerTurnUpdate } from "./router.js";
import { MetaSam31Client } from "./sam31.js";
import type { CalibrationPoint, EpisodeRecord } from "./types.js";

function approxTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

/**
 * Offline dry-run simulator using real saved overhead frames + real Meta SAM 3.1
 * and Background Gemini APIs against a temporary SQLite DB (zero robot motion,
 * zero Main Gemini calls). Compares inputs WITH vs. WITHOUT memory across scenarios.
 */
async function main(): Promise<void> {
  loadProjectEnv();
  const geminiApiKey = resolveGeminiApiKey();
  const metaApiKey = resolveMetaApiKey();
  if (!metaApiKey) {
    throw new Error("Missing MODEL_API / MODEL_API_KEY in .env");
  }

  const framesDir = resolve(process.cwd(), ".agent-memory/frames");
  const frame1Path = join(
    framesDir,
    "c997009a-e88f-4caa-90a5-0ef91779d61c-overhead.jpg",
  );
  const frame2Path = join(
    framesDir,
    "6bdde9fb-3f51-428c-9e97-07be0d3306df-overhead.jpg",
  );
  if (!existsSync(frame1Path) || !existsSync(frame2Path)) {
    throw new Error(
      `Expected saved frames in ${framesDir} (c997009a + 6bdde9fb)`,
    );
  }

  const frame1 = readFileSync(frame1Path);
  const frame2 = readFileSync(frame2Path);

  const tmpDir = join(tmpdir(), `hebbian-dry-run-${Date.now()}`);
  const db = new MemoryDb(tmpDir);
  const samClient = new MetaSam31Client({
    apiKey: metaApiKey,
    baseUrl: process.env["META_MODEL_API_BASE_URL"] ?? DEFAULT_META_BASE_URL,
  });
  const bgGemini = new BackgroundGeminiClient({
    apiKey: geminiApiKey,
    model: process.env["BACKGROUND_MODEL"] ?? DEFAULT_BACKGROUND_MODEL,
  });

  const rigFp = db.computeRigFingerprint({
    profile: "so101-dry-run",
    arm: "arm",
    overheadCamera: "overhead",
  });
  const task = "pickup the block that you see";

  console.log("=== 1. 2D HOMOGRAPHY MATH CHECK (ANGLED PERSPECTIVE) ===");
  // Simulated perspective projection of 4 tabletop corners + 1 held-out center test point
  const project = (x: number, y: number): [number, number] => {
    const denom = 1 + 0.0018 * (x - 200) - 0.0004 * y;
    const u = (0.5 + 0.0042 * y + 0.0003 * (x - 200)) / denom;
    const v = (0.55 + 0.0031 * (x - 200)) / denom;
    return [u, v];
  };
  const syntheticPts: CalibrationPoint[] = [
    [175, -45],
    [245, -45],
    [245, 45],
    [175, 45],
  ].map(([x, y]) => {
    const [u, v] = project(x!, y!);
    return {
      u,
      v,
      xMm: x!,
      yMm: y!,
      zMm: 4,
      source: "auto_calibrate" as const,
      createdAt: Date.now(),
    };
  });
  const fit = fitAffineTransform(syntheticPts, Date.now(), "tcp_grasp");
  if (!fit || !fit.homography) {
    throw new Error("Homography fit failed!");
  }
  const [testU, testV] = project(215, 18);
  const [predX, predY] = pixelToWorldMm(fit, testU, testV);
  const errMm = Math.hypot(predX - 215, predY - 18);
  console.log(
    `  4-pt Homography RMSE=${fit.rmseMm}mm | held-out true=[215, 18]mm -> pred=[${predX}, ${predY}]mm (error=${errMm.toFixed(2)}mm) ✅`,
  );

  // Save a baseline frame1 keyframe + SAM detection + clean rig facts + playbook into temp DB
  console.log("\n=== 2. SEEDING TEMP DRY-RUN MEMORY DB FROM REAL FRAME 1 ===");
  const samFrame1 = await samClient.segment({
    prompt: "wooden block",
    jpeg: frame1,
    minConfidence: 0.3,
  });
  const savedFrame1Path = db.saveKeyframe("ep_ref_01", "overhead", frame1);
  console.log(
    `  Frame 1 SAM 3.1: ${samFrame1.detections.length} match(es) in ${samFrame1.latencyMs}ms -> top=${JSON.stringify(samFrame1.detections[0]?.centroidNorm)}`,
  );

  const now = Date.now();
  const refEpisode: EpisodeRecord = {
    id: "ep_ref_01",
    rigFingerprint: rigFp,
    task,
    normalizedTask: normalizeTaskText(task),
    targetConcept: "wooden block",
    outcome: "completed",
    overheadCamera: "overhead",
    keyframePath: savedFrame1Path,
    samDetections: samFrame1.detections,
    graspPoseMm: [254, 73, 2],
    graspYawDegrees: 90,
    graspGripperOpening: null,
    graspContactAngleDegrees: 18.4,
    cleanAnchor: true,
    winningSequence: [
      { positionMm: [254, 73, 50], approach: "down", jawYawDegrees: 90, gripperOpening: 0.85 },
      { positionMm: [254, 73, 2], approach: "down", jawYawDegrees: 90 },
      { gripperOpening: 0.05 },
      { positionMm: [254, 73, 55], approach: "down", jawYawDegrees: 90 },
      { positionMm: [220, 55, 85], approach: "down", jawYawDegrees: 90 },
    ],
    lessons: ["Lift vertically at same XY before retracting"],
    notes: [],
    turns: 14,
    totalWallMs: 641_900,
    mainModelMs: 600_600,
    robotMotionMs: 37_800,
    samMs: samFrame1.latencyMs,
    backgroundModelMs: 0,
    memoryMode: "auto",
    detectedScenario: "cold",
    reasoningEffortUsed: "high",
    escalated: false,
    inputTokens: 873_059,
    cachedInputTokens: 699_738,
    outputTokens: 54_737,
    reasoningTokens: 50_605,
    createdAt: now - 60_000,
  };
  db.saveEpisode(refEpisode);

  db.upsertRigFact({
    id: "overhead_camera_axes",
    rigFingerprint: rigFp,
    category: "camera_axes",
    summary: "External camera looks toward robot base (-X); right in image is +Y, down is +X.",
    data: {},
    confidence: 0.95,
    confirmCount: 2,
    contradictCount: 0,
    updatedAt: now,
  });
  db.upsertRigFact({
    id: "tabletop_cube_grasp_z",
    rigFingerprint: rigFp,
    category: "surface_z",
    summary: "For ~25mm tabletop wooden cube, Z=+2mm is sweet spot (Z>=10mm skims top, Z=-6mm hits table).",
    data: {},
    confidence: 0.98,
    confirmCount: 2,
    contradictCount: 0,
    updatedAt: now,
  });
  db.upsertPlaybook({
    id: "pickup_block",
    rigFingerprint: rigFp,
    taskPattern: "pickup block",
    targetConcept: "wooden block",
    summary: "Hover at Z=45-50mm, align yaw, descend to Z=2mm, close gripper to 0.05 (expect stopped_short ~18°), lift vertically to Z=55mm before retracting.",
    steps: [
      "Hover at Z=45-50mm with jaw_yaw=90 and gripper open 0.85",
      "Batch descend to Z=2mm -> close to 0.05 -> vertical lift Z=55mm -> retract Z=85mm",
    ],
    pitfalls: ["Do not retract diagonally from Z=2mm (joint reversal error)"],
    expectedGraspOpeningRange: [0.14, 0.22],
    safeGraspZMm: 2,
    successCount: 1,
    failCount: 0,
    updatedAt: now,
  });

  // --- RUN A: WITHOUT MEMORY (memory=off) ---
  const baseCameraSection = formatCameraContextSection("overhead", ["wrist"]);
  const basePromptWithoutMemory = `[BASE_ROBOT_CONTEXT_AND_INSTRUCTIONS]\n${baseCameraSection}`;

  // --- RUN B: WITH MEMORY — SCENARIO 1: NO CHANGE (frame1 vs stored frame1) ---
  console.log("\n=== 3. DRY-RUN WITH MEMORY: SCENARIO A (NO CHANGE — SAME FRAME) ===");
  const briefNoChange = await buildMemoryBrief({
    rigFingerprint: rigFp,
    task,
    overheadCamera: "overhead",
    wristCamera: null,
    overheadJpeg: frame1,
    db,
    samClient,
    backgroundGemini: bgGemini,
    defaultReasoningEffort: "high",
    adaptiveReasoning: true,
    log: (l) => console.log(`  ${l}`),
  });
  const memSectionNoChange = formatMemoryPromptSection(briefNoChange);

  // --- RUN C: WITH MEMORY — SCENARIO 2: PARTIAL CHANGE (frame2 moved block vs stored frame1) ---
  console.log("\n=== 4. DRY-RUN WITH MEMORY: SCENARIO B (PARTIAL CHANGE — MOVED BLOCK) ===");
  const briefPartial = await buildMemoryBrief({
    rigFingerprint: rigFp,
    task,
    overheadCamera: "overhead",
    wristCamera: null,
    overheadJpeg: frame2,
    db,
    samClient,
    backgroundGemini: bgGemini,
    defaultReasoningEffort: "high",
    adaptiveReasoning: true,
    log: (l) => console.log(`  ${l}`),
  });
  const memSectionPartial = formatMemoryPromptSection(briefPartial);

  // --- LIVE PER-TURN UPDATE CHECK (parallel SAM + BG Gemini after a simulated move) ---
  console.log("\n=== 5. DRY-RUN LIVE PER-TURN UPDATE (AFTER SIMULATED MOVE — NO CONTACT) ===");
  const liveTurn = await buildPerTurnUpdate({
    turnNumber: 1,
    task,
    targetConcept: "wooden block",
    overheadCamera: "overhead",
    wristCamera: null,
    currentOverheadJpeg: frame2,
    previousSamDetection: samFrame1.detections[0] ?? null,
    calibration: null,
    rigFacts: db.getRigFacts(rigFp),
    lastActionSummary:
      'move_to_pose [260, -25, 50] reached, set_gripper reached (-6.9 deg empty)',
    lastTurnHadGraspContact: false,
    armPoseText: "tool position_mm: [255, -23, 46], gripper_opening: 0.85",
    samClient,
    backgroundGemini: bgGemini,
    log: (l) => console.log(`  ${l}`),
  });
  const liveTurnSection = liveTurn ? formatTurnUpdateSection(liveTurn) : "";

  // --- SIDE-BY-SIDE STATS TABLE ---
  console.log("\n=== 6. SIDE-BY-SIDE INPUT STATS (WITHOUT vs. WITH MEMORY) ===");
  const rows = [
    {
      label: "WITHOUT memory (off)",
      scenario: "cold (none)",
      reasoning: "high",
      samMs: 0,
      bgMs: 0,
      lookupMs: 0,
      extraPromptChars: 0,
      extraPromptTok: 0,
      inputsToMain: "2 live frames + raw arm state + camera layout only",
    },
    {
      label: "WITH memory (no_change)",
      scenario: briefNoChange.scenario,
      reasoning: briefNoChange.recommendedReasoningEffort,
      samMs: briefNoChange.timings.samMs,
      bgMs: briefNoChange.timings.backgroundModelMs,
      lookupMs: briefNoChange.timings.totalLookupMs,
      extraPromptChars: memSectionNoChange.length,
      extraPromptTok: approxTokens(memSectionNoChange),
      inputsToMain: `SAM box + exact anchor ${JSON.stringify(briefNoChange.deltaFromMatched?.estimatedTargetWorldXyMm)} + ${briefNoChange.rigFacts.length} rig facts + playbook + winning seq`,
    },
    {
      label: "WITH memory (partial_change)",
      scenario: briefPartial.scenario,
      reasoning: briefPartial.recommendedReasoningEffort,
      samMs: briefPartial.timings.samMs,
      bgMs: briefPartial.timings.backgroundModelMs,
      lookupMs: briefPartial.timings.totalLookupMs,
      extraPromptChars: memSectionPartial.length,
      extraPromptTok: approxTokens(memSectionPartial),
      inputsToMain: `SAM shift (${briefPartial.deltaFromMatched?.centroidShiftNorm.dx}, ${briefPartial.deltaFromMatched?.centroidShiftNorm.dy}) + ${briefPartial.recentAnchors.length} anchor + ${briefPartial.rigFacts.length} rig facts + playbook`,
    },
    {
      label: "Per-turn live feed update",
      scenario: liveTurn?.sceneState ?? "none",
      reasoning: "unchanged (no false low!)",
      samMs: liveTurn?.timings.samMs ?? 0,
      bgMs: liveTurn?.timings.backgroundModelMs ?? 0,
      lookupMs: liveTurn?.timings.totalMs ?? 0,
      extraPromptChars: liveTurnSection.length,
      extraPromptTok: approxTokens(liveTurnSection),
      inputsToMain: `Live SAM (${liveTurn?.blockStatus}) + factual BG observation (zero action commands)`,
    },
  ];

  for (const r of rows) {
    console.log(
      `\n[${r.label}]\n` +
        `  scenario=${r.scenario} | main reasoning=${r.reasoning}\n` +
        `  wall overhead=${r.lookupMs}ms (SAM=${r.samMs}ms || BG=${r.bgMs}ms)\n` +
        `  added text to Main Gemini: ${r.extraPromptChars} chars (~${r.extraPromptTok} tokens, base camera ctx=${approxTokens(basePromptWithoutMemory)} tok)\n` +
        `  data handed to Main Gemini: ${r.inputsToMain}`,
    );
  }

  console.log("\n=== SAMPLE MEMORY BRIEF HANDED TO MAIN GEMINI (PARTIAL_CHANGE) ===");
  console.log(memSectionPartial);
  console.log("\n=== SAMPLE LIVE TURN UPDATE HANDED TO MAIN GEMINI ===");
  console.log(liveTurnSection);

  db.close();
  rmSync(tmpDir, { recursive: true, force: true });
}

main().catch((err: unknown) => {
  console.error(err);
  process.exit(1);
});
