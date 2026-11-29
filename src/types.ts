import { z } from "zod";
import type {
  InferenceMode,
  ReasoningEffort,
} from "../../examples/typescript/agent/src/providers/types.js";

export const scenarioKindSchema = z.enum([
  "cold",
  "no_change",
  "partial_change",
  "major_change",
]);
export type ScenarioKind = z.infer<typeof scenarioKindSchema>;

export const memoryModeSchema = z.enum(["off", "auto"]);
export type MemoryMode = z.infer<typeof memoryModeSchema>;

export const samBoxSchema = z.object({
  objectId: z.number().int(),
  x1: z.number(),
  y1: z.number(),
  x2: z.number(),
  y2: z.number(),
  frameWidth: z.number().positive(),
  frameHeight: z.number().positive(),
  confidence: z.number().min(0).max(1).nullable(),
});
export type SamBox = z.infer<typeof samBoxSchema>;

export const samMaskMetaSchema = z.object({
  objectId: z.number().int(),
  height: z.number().int().positive(),
  width: z.number().int().positive(),
  encoding: z.enum(["lossless", "one_bit"]),
  confidence: z.number().min(0).max(1).nullable(),
  payloadBytes: z.number().int().nonnegative(),
});
export type SamMaskMeta = z.infer<typeof samMaskMetaSchema>;

export const samDetectionSchema = z.object({
  label: z.string(),
  objectId: z.number().int(),
  confidence: z.number().min(0).max(1).nullable(),
  boxPx: z.object({
    x1: z.number(),
    y1: z.number(),
    x2: z.number(),
    y2: z.number(),
  }),
  frameSize: z.object({
    width: z.number().positive(),
    height: z.number().positive(),
  }),
  /** Normalized [0..1] center of the detection box in the overhead frame. */
  centroidNorm: z.tuple([z.number(), z.number()]),
  /** Normalized [0..1] [cx, cy, w, h]. */
  bboxNorm: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  /** Fraction of image area covered by the bounding box. */
  areaRatio: z.number().nonnegative(),
  maskMeta: samMaskMetaSchema.nullable(),
});
export type SamDetection = z.infer<typeof samDetectionSchema>;

export interface SamSegmentResult {
  prompt: string;
  detections: SamDetection[];
  latencyMs: number;
  rawText: string;
}

/**
 * 2D projective/affine transform mapping normalized overhead image coordinates (u, v) in [0..1]
 * to station world coordinates (xMm, yMm) in millimeters.
 * - With 3 points: affine (`homography` is null):
 *     xMm = a00 * u + a01 * v + tx
 *     yMm = a10 * u + a11 * v + ty
 * - With 4+ points: exact 2D homography (`homography` = [h0..h7], h8 = 1) for angled cameras:
 *     w = h6 * u + h7 * v + 1
 *     xMm = (h0 * u + h1 * v + h2) / w
 *     yMm = (h3 * u + h4 * v + h5) / w
 */
export const affineTransformSchema = z.object({
  a00: z.number(),
  a01: z.number(),
  tx: z.number(),
  a10: z.number(),
  a11: z.number(),
  ty: z.number(),
  homography: z
    .tuple([
      z.number(),
      z.number(),
      z.number(),
      z.number(),
      z.number(),
      z.number(),
      z.number(),
      z.number(),
    ])
    .nullable()
    .optional(),
  sampleCount: z.number().int().nonnegative(),
  rmseMm: z.number().nonnegative().nullable(),
  /** Whether calibration points map object pixels directly to grasp TCP XY at jaw_yaw=90°. */
  calibrationMode: z.enum(["tcp_grasp", "gripper_pcb"]).optional(),
  updatedAt: z.number().int(),
});
export type AffineTransform = z.infer<typeof affineTransformSchema>;

export const calibrationPointSchema = z.object({
  u: z.number().min(0).max(1),
  v: z.number().min(0).max(1),
  xMm: z.number(),
  yMm: z.number(),
  zMm: z.number(),
  source: z.enum(["auto_calibrate", "grasp_episode", "manual"]),
  createdAt: z.number().int(),
});
export type CalibrationPoint = z.infer<typeof calibrationPointSchema>;

export const rigFactSchema = z.object({
  id: z.string(),
  rigFingerprint: z.string(),
  category: z.enum([
    "camera_axes",
    "vantage_pose",
    "surface_z",
    "gripper",
    "workspace_limits",
    "general",
  ]),
  summary: z.string(),
  data: z.record(z.string(), z.unknown()).default({}),
  confidence: z.number().min(0).max(1),
  confirmCount: z.number().int().nonnegative(),
  contradictCount: z.number().int().nonnegative(),
  updatedAt: z.number().int(),
});
export type RigFact = z.infer<typeof rigFactSchema>;

export const actionStepSummarySchema = z.object({
  positionMm: z.tuple([z.number(), z.number(), z.number()]).optional(),
  approach: z.string().optional(),
  jawYawDegrees: z.number().optional(),
  gripperOpening: z.number().optional(),
  maxJointSpeedDegreesPerSecond: z.number().optional(),
});
export type ActionStepSummary = z.infer<typeof actionStepSummarySchema>;

export const episodeRecordSchema = z.object({
  id: z.string(),
  rigFingerprint: z.string(),
  task: z.string(),
  normalizedTask: z.string(),
  targetConcept: z.string(),
  outcome: z.enum(["completed", "stopped", "incomplete", "failed"]),
  overheadCamera: z.string(),
  keyframePath: z.string().nullable(),
  samDetections: z.array(samDetectionSchema),
  graspPoseMm: z.tuple([z.number(), z.number(), z.number()]).nullable(),
  graspYawDegrees: z.number().nullable(),
  graspGripperOpening: z.number().nullable(),
  /** Measured gripper contact angle in degrees from `set_gripper` (e.g. 16..28° on block, -6.9° empty). */
  graspContactAngleDegrees: z.number().nullable().optional(),
  /** True only when the block was grasped on the first attempt without being nudged first. */
  cleanAnchor: z.boolean().optional(),
  winningSequence: z.array(actionStepSummarySchema),
  lessons: z.array(z.string()),
  notes: z.array(z.string()),
  turns: z.number().int().nonnegative(),
  totalWallMs: z.number().nonnegative(),
  mainModelMs: z.number().nonnegative(),
  robotMotionMs: z.number().nonnegative(),
  samMs: z.number().nonnegative(),
  backgroundModelMs: z.number().nonnegative(),
  memoryMode: memoryModeSchema,
  detectedScenario: scenarioKindSchema,
  reasoningEffortUsed: z.string(),
  escalated: z.boolean(),
  inputTokens: z.number().int().nonnegative(),
  cachedInputTokens: z.number().int().nonnegative(),
  outputTokens: z.number().int().nonnegative(),
  reasoningTokens: z.number().int().nonnegative(),
  createdAt: z.number().int(),
});
export type EpisodeRecord = z.infer<typeof episodeRecordSchema>;

export const playbookSchema = z.object({
  id: z.string(),
  rigFingerprint: z.string(),
  taskPattern: z.string(),
  targetConcept: z.string(),
  summary: z.string(),
  steps: z.array(z.string()),
  pitfalls: z.array(z.string()),
  expectedGraspOpeningRange: z.tuple([z.number(), z.number()]).nullable(),
  safeGraspZMm: z.number().nullable(),
  successCount: z.number().int().nonnegative(),
  failCount: z.number().int().nonnegative(),
  updatedAt: z.number().int(),
});
export type Playbook = z.infer<typeof playbookSchema>;

export interface MemoryBrief {
  scenario: ScenarioKind;
  confidence: number;
  targetConcept: string;
  matchedEpisode: EpisodeRecord | null;
  matchedPlaybook: Playbook | null;
  rigFacts: RigFact[];
  calibration: AffineTransform | null;
  /** Prior tabletop (overhead SAM pixel -> achieved grasp XY mm) anchor points from past runs. */
  recentAnchors: Array<{
    episodeId: string;
    pixelNorm: [number, number];
    graspPoseMm: [number, number, number];
    jawYawDegrees: number | null;
  }>;
  currentDetections: SamDetection[];
  deltaFromMatched: {
    centroidShiftNorm: { dx: number; dy: number; dist: number };
    areaRatioChange: number;
    estimatedWorldShiftMm: { dxMm: number; dyMm: number } | null;
    estimatedTargetWorldXyMm: [number, number] | null;
  } | null;
  semanticSummary: string;
  recommendedReasoningEffort: ReasoningEffort;
  timings: {
    samMs: number;
    backgroundModelMs: number;
    totalLookupMs: number;
  };
}

export interface LatencyRunMetrics {
  runId: string;
  task: string;
  memoryMode: MemoryMode;
  detectedScenario: ScenarioKind;
  matchedEpisodeId: string | null;
  initialReasoningEffort: ReasoningEffort;
  finalReasoningEffort: ReasoningEffort;
  escalated: boolean;
  outcome: "completed" | "stopped" | "incomplete" | "failed";
  turns: number;
  samMs: number;
  backgroundModelMs: number;
  memoryLookupMs: number;
  mainModelMs: number;
  robotMotionMs: number;
  totalWallMs: number;
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  result: string;
}

export interface TurnPerceptionUpdate {
  turnNumber: number;
  samDetections: SamDetection[];
  pixelDeltaFromPrevTurn: { dx: number; dy: number; dist: number } | null;
  estimatedWorldShiftMm: { dxMm: number; dyMm: number } | null;
  estimatedTargetWorldXyMm: [number, number] | null;
  blockStatus: "stationary" | "nudged_or_moved" | "lifted_or_displaced" | "not_detected";
  sceneState:
    | "unchanged"
    | "object_shifted"
    | "object_lifted"
    | "scene_changed"
    | "anomaly";
  factualSummary: string;
  relevantMemoryNote: string | null;
  memoryContradiction: string | null;
  timings: {
    samMs: number;
    backgroundModelMs: number;
    totalMs: number;
  };
}

export interface LatencyRunConfig {
  stationUrl: string;
  arm?: string;
  task: string;
  /** Overhead camera name (e.g. "overhead"). Used for SAM 3.1 + memory matching. */
  overheadCamera: string;
  /** Additional cameras to show the main model (e.g. ["wrist"]). */
  extraCameras: string[];
  optionalCameras: string[];
  mainModel: string;
  backgroundModel: string;
  reasoningEffort: ReasoningEffort;
  inferenceMode: InferenceMode;
  memoryMode: MemoryMode;
  /** Optional PoC demo override to force a scenario label when benchmarking. */
  scenarioOverride?: Exclude<ScenarioKind, "cold">;
  /** Whether the async background writer updates the Memory DB after the run. */
  learn: boolean;
  /** Whether to run SAM 3.1 on Meta Model API during pre-run and per-turn updates. */
  useSam: boolean;
  /** Whether to run live SAM 3.1 + Background Gemini updates after every arm motion turn. */
  livePerTurnUpdates: boolean;
  /** Whether to adapt reasoning effort based on scenario (low/medium/high + auto-escalation). */
  adaptiveReasoning: boolean;
  maxModelTurns?: number;
  memoryDir: string;
  geminiApiKey: string;
  metaApiKey?: string;
  metaBaseUrl: string;
  record: boolean;
}
