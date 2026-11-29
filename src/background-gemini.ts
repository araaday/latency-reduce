import { readFileSync } from "node:fs";
import { z } from "zod";
import type { MemoryDb } from "./db.js";
import type {
  EpisodeRecord,
  Playbook,
  RigFact,
  SamDetection,
  ScenarioKind,
} from "./types.js";

const GEMINI_INTERACTIONS_URL =
  "https://generativelanguage.googleapis.com/v1beta/interactions";

export interface BackgroundGeminiOptions {
  apiKey: string;
  model: string;
  fast?: boolean;
  timeoutMs?: number;
}

const semanticCheckOutputSchema = z.object({
  scenario: z.enum(["no_change", "partial_change", "major_change"]),
  confidence: z.number().min(0).max(1),
  semanticSummary: z.string(),
  obstaclesOrAnomaly: z.string().nullable().default(null),
});
export type SemanticCheckOutput = z.infer<typeof semanticCheckOutputSchema>;

const turnUpdateOutputSchema = z.object({
  sceneState: z.enum([
    "unchanged",
    "object_shifted",
    "object_lifted",
    "scene_changed",
    "anomaly",
  ]),
  factualSummary: z.string(),
  relevantMemoryNote: z.string().nullable().default(null),
  memoryContradiction: z.string().nullable().default(null),
});
export type TurnUpdateOutput = z.infer<typeof turnUpdateOutputSchema>;

const distillOutputSchema = z.object({
  targetConcept: z.string().min(1),
  rigFacts: z
    .array(
      z.object({
        id: z.string().min(1),
        category: z.enum([
          "camera_axes",
          "vantage_pose",
          "surface_z",
          "gripper",
          "workspace_limits",
          "general",
        ]),
        summary: z.string().min(1),
        confidence: z.number().min(0).max(1).default(0.8),
      }),
    )
    .default([]),
  contradictedFactIds: z.array(z.string()).default([]),
  playbook: z
    .object({
      id: z.string().min(1),
      taskPattern: z.string().min(1),
      summary: z.string().min(1),
      steps: z.array(z.string()).default([]),
      pitfalls: z.array(z.string()).default([]),
      expectedGraspOpeningRange: z
        .tuple([z.number(), z.number()])
        .nullable()
        .default(null),
      safeGraspZMm: z.number().nullable().default(null),
    })
    .nullable()
    .default(null),
  lessons: z.array(z.string()).default([]),
});
export type DistillOutput = z.infer<typeof distillOutputSchema>;

/**
 * Fast, zero-RTT local extractor for short SAM 3.1 noun phrases from common robot tasks,
 * avoiding an extra LLM call before SAM 3.1 whenever possible.
 */
export function inferTargetConceptFast(
  task: string,
  fallbackFromEpisode?: string,
): string {
  const lower = task.toLowerCase();
  const explicitPatterns: Array<[RegExp, string]> = [
    [/wooden\s+block/, "wooden block"],
    [/red\s+block/, "red block"],
    [/blue\s+block/, "blue block"],
    [/green\s+block/, "green block"],
    [/yellow\s+block/, "yellow block"],
    [/\b(cube|block)\b/, "block"],
    [/\b(cup|mug)\b/, "cup"],
    [/\b(bottle)\b/, "bottle"],
    [/\b(pen|marker)\b/, "pen"],
    [/\b(ball)\b/, "ball"],
    [/\b(box)\b/, "box"],
    [/\b(tape)\b/, "tape"],
    [/\b(tool|screwdriver)\b/, "tool"],
  ];

  for (const [pattern, concept] of explicitPatterns) {
    if (pattern.test(lower)) {
      // If a matching episode already proved a more specific phrase (e.g. "wooden block" for "block"), reuse it
      if (
        fallbackFromEpisode &&
        fallbackFromEpisode.toLowerCase().includes(concept)
      ) {
        return fallbackFromEpisode;
      }
      return concept;
    }
  }

  if (fallbackFromEpisode) return fallbackFromEpisode;

  // Generic fallback: strip leading verbs/fillers
  const stripped = lower
    .replace(
      /\b(pick\s*up|pickup|grab|grasp|lift|move|place|put|touch|push|find|the|a|an|that|you|see|please|robot|arm)\b/g,
      " ",
    )
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return stripped.split(" ").slice(0, 3).join(" ") || "object";
}

type InteractionContentPart =
  | { type: "text"; text: string }
  | { type: "image"; mime_type: "image/jpeg"; data: string };

/**
 * Fast background Gemini model using the Interactions API with `thinking_level: "low"`.
 * Handles:
 *  1. Pre-run visual scene verification (comparing live overhead photo vs reference + SAM 3.1).
 *  2. Post-run async memory distillation (updating rig facts, playbooks, and lessons in SQLite).
 */
export class BackgroundGeminiClient {
  private readonly apiKey: string;
  private readonly model: string;
  private readonly fast: boolean;
  private readonly timeoutMs: number;

  constructor(options: BackgroundGeminiOptions) {
    this.apiKey = options.apiKey;
    this.model = options.model;
    this.fast = options.fast ?? false;
    this.timeoutMs = options.timeoutMs ?? 45_000;
  }

  async verifySceneSemantics(params: {
    task: string;
    targetConcept: string;
    overheadCamera: string;
    wristCamera: string | null;
    currentOverheadJpeg: Uint8Array;
    currentWristJpeg?: Uint8Array;
    referenceKeyframePath: string | null;
    matchedEpisode: EpisodeRecord | null;
    currentDetections?: SamDetection[];
    geometricScenarioGuess?: Exclude<ScenarioKind, "cold">;
    estimatedTargetWorldXyMm?: [number, number] | null;
    deltaSummary?: string;
    signal?: AbortSignal;
  }): Promise<{ output: SemanticCheckOutput; latencyMs: number }> {
    const startedAt = performance.now();
    const parts: InteractionContentPart[] = [];

    if (params.referenceKeyframePath) {
      try {
        const refBytes = readFileSync(params.referenceKeyframePath);
        parts.push({
          type: "text",
          text: `REFERENCE "${params.overheadCamera}" (fixed external tabletop camera) from the previous successful run:`,
        });
        parts.push({
          type: "image",
          mime_type: "image/jpeg",
          data: refBytes.toString("base64"),
        });
      } catch {
        // Reference frame missing on disk; continue with current images only
      }
    }

    parts.push({
      type: "text",
      text: `CURRENT "${params.overheadCamera}" (fixed external tabletop camera — does not move with the arm):`,
    });
    parts.push({
      type: "image",
      mime_type: "image/jpeg",
      data: Buffer.from(params.currentOverheadJpeg).toString("base64"),
    });

    if (params.currentWristJpeg && params.wristCamera) {
      parts.push({
        type: "text",
        text: `CURRENT "${params.wristCamera}" (moving camera mounted directly on the robot gripper looking down near the jaws):`,
      });
      parts.push({
        type: "image",
        mime_type: "image/jpeg",
        data: Buffer.from(params.currentWristJpeg).toString("base64"),
      });
    }

    const prevContact =
      params.matchedEpisode?.graspContactAngleDegrees != null
        ? `contact angle ${params.matchedEpisode.graspContactAngleDegrees.toFixed(1)}°`
        : params.matchedEpisode?.graspGripperOpening != null
          ? `opening ${params.matchedEpisode.graspGripperOpening}`
          : "unknown";

    const prompt = [
      "You are a fast perception & memory observer for a robot arm with two cameras: a fixed external camera over the table and a moving wrist camera on the gripper.",
      `Task: ${params.task}`,
      `Target concept: "${params.targetConcept}"`,
      params.currentDetections
        ? `SAM 3.1 detections on CURRENT image: ${JSON.stringify(
            params.currentDetections.slice(0, 5).map((d) => ({
              label: d.label,
              confidence: d.confidence,
              centroidNorm: d.centroidNorm,
              bboxNorm: d.bboxNorm,
              areaRatio: d.areaRatio,
            })),
          )}`
        : "SAM 3.1 is running in parallel on the current frame.",
      params.deltaSummary ? `Geometric comparison: ${params.deltaSummary}` : "",
      params.estimatedTargetWorldXyMm
        ? `Calibrated grasp TCP XY (mm): [${params.estimatedTargetWorldXyMm[0]}, ${params.estimatedTargetWorldXyMm[1]}]`
        : "",
      params.matchedEpisode?.graspPoseMm
        ? `Previous winning grasp pose (mm): [${params.matchedEpisode.graspPoseMm.join(", ")}], gripper ${prevContact}`
        : "No previous grasp pose recorded.",
      "",
      "Compare CURRENT vs REFERENCE (if shown). Report ONLY factual scene changes (do NOT instruct the robot how to move). Classify into one of:",
      '- "no_change": same object in essentially the same spot/orientation, clear workspace.',
      '- "partial_change": same task/object type, shifted/rotated or minor scene difference.',
      '- "major_change": target missing, replaced by a different object, obstacle appeared, or scene heavily altered.',
      "",
      "Return ONLY valid JSON matching this exact schema (no markdown fences):",
      '{"scenario":"no_change|partial_change|major_change","confidence":0.0,"semanticSummary":"1 concise factual sentence describing what changed or stayed the same","obstaclesOrAnomaly":null}',
    ]
      .filter((l) => l.length > 0)
      .join("\n");

    parts.push({ type: "text", text: prompt });

    const text = await this.callInteractions(
      "You are a factual scene & memory observer. Report only objective changes and facts; never command actions. Return strict JSON only.",
      parts,
      params.signal,
    );

    const parsed = parseStrictJson(text, semanticCheckOutputSchema);
    return {
      output: parsed,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  }

  /**
   * Fast per-turn memory & feed observer running after each arm motion turn.
   * Observes BOTH live overhead + wrist frames and reports ONLY factual scene state,
   * relevant stored memory facts, and any contradiction — never directs or plans moves
   * (planning/control belongs strictly to the main Gemini agent).
   */
  async analyzeTurnUpdate(params: {
    task: string;
    targetConcept: string;
    turnNumber: number;
    overheadCamera: string;
    wristCamera: string | null;
    currentOverheadJpeg: Uint8Array;
    currentWristJpeg?: Uint8Array;
    lastActionSummary: string;
    armPoseText: string;
    rigFactsSummary: string;
    signal?: AbortSignal;
  }): Promise<{ output: TurnUpdateOutput; latencyMs: number }> {
    const startedAt = performance.now();
    const parts: InteractionContentPart[] = [
      {
        type: "text",
        text: `LIVE "${params.overheadCamera}" (fixed external tabletop camera — does not move with the arm):`,
      },
      {
        type: "image",
        mime_type: "image/jpeg",
        data: Buffer.from(params.currentOverheadJpeg).toString("base64"),
      },
    ];

    if (params.currentWristJpeg && params.wristCamera) {
      parts.push({
        type: "text",
        text: `LIVE "${params.wristCamera}" (moving camera mounted directly on the gripper looking down past the jaws):`,
      });
      parts.push({
        type: "image",
        mime_type: "image/jpeg",
        data: Buffer.from(params.currentWristJpeg).toString("base64"),
      });
    }

    const prompt = [
      `You are the background memory & perception observer tracking the incoming camera feeds after Turn ${params.turnNumber}.`,
      "Your ONLY job is to summarize factual scene state changes and surface relevant facts/contradictions from memory. Do NOT tell the main agent what move or action to execute.",
      `Task: ${params.task} (target: "${params.targetConcept}")`,
      `Last motion result: ${params.lastActionSummary}`,
      `Current arm pose: ${params.armPoseText}`,
      params.rigFactsSummary ? `Stored memory facts: ${params.rigFactsSummary}` : "",
      "",
      "Classify the current factual scene state:",
      '- "unchanged": target is still in the same spot on the table as before.',
      '- "object_shifted": target moved/rotated on the table (e.g. nudged).',
      '- "object_lifted": target is visibly held between the jaws and clear of the table.',
      '- "scene_changed": new object, obstacle, or major visual difference appeared.',
      '- "anomaly": unexpected hardware/contact/occlusion state.',
      "",
      "Return ONLY valid JSON (no markdown fences):",
      '{"sceneState":"unchanged|object_shifted|object_lifted|scene_changed|anomaly","factualSummary":"1 concise factual sentence describing current object state and any change in the feed","relevantMemoryNote":null,"memoryContradiction":null}',
    ]
      .filter((line) => line.length > 0)
      .join("\n");

    parts.push({ type: "text", text: prompt });

    const text = await this.callInteractions(
      "You are a factual scene & memory observer. Never suggest or direct robot actions. Return strict JSON only.",
      parts,
      params.signal,
    );

    const parsed = parseStrictJson(text, turnUpdateOutputSchema);
    return {
      output: parsed,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  }

  async distillRunToMemory(params: {
    rigFingerprint: string;
    episode: EpisodeRecord;
    cleanTurnSummaries: string[];
    existingFacts: RigFact[];
    existingPlaybook: Playbook | null;
    db: MemoryDb;
    signal?: AbortSignal;
  }): Promise<DistillOutput | null> {
    const contactStr =
      params.episode.graspContactAngleDegrees != null
        ? `${params.episode.graspContactAngleDegrees.toFixed(1)} deg (stopped_short)`
        : params.episode.graspGripperOpening != null
          ? `opening ${params.episode.graspGripperOpening}`
          : "none";

    const prompt = [
      "You are the background memory writer for a robot arm agent. Distill this completed/ended run into durable, compact memory updates for SQLite.",
      "Keep ONLY high-signal reusable facts (rig geometry, safe grasp Z, gripper contact angle/opening confirmations, vertical lift rule, failure lessons). Never store transient noise.",
      "",
      `Task: ${params.episode.task}`,
      `Outcome: ${params.episode.outcome} (${params.episode.turns} turns, ${Math.round(params.episode.totalWallMs / 1000)}s)`,
      `Grasp pose mm: ${JSON.stringify(params.episode.graspPoseMm)}`,
      `Grasp gripper contact: ${contactStr}`,
      `Run notes: ${JSON.stringify(params.episode.notes)}`,
      `Existing rig facts: ${JSON.stringify(params.existingFacts.map((f) => ({ id: f.id, category: f.category, summary: f.summary, confidence: f.confidence })))}`,
      `Existing playbook: ${JSON.stringify(params.existingPlaybook ? { id: params.existingPlaybook.id, taskPattern: params.existingPlaybook.taskPattern, summary: params.existingPlaybook.summary, steps: params.existingPlaybook.steps, pitfalls: params.existingPlaybook.pitfalls, safeGraspZMm: params.existingPlaybook.safeGraspZMm } : null)}`,
      "",
      "Clean turn-by-turn execution trace from this run:",
      ...params.cleanTurnSummaries.slice(-45).map((line) => line.slice(0, 260)),
      "",
      "Return ONLY valid JSON matching this schema (no markdown fences):",
      '{"targetConcept":"short noun phrase for SAM 3.1 e.g. wooden block","rigFacts":[{"id":"stable_snake_id","category":"camera_axes|vantage_pose|surface_z|gripper|workspace_limits|general","summary":"concise durable fact","confidence":0.85}],"contradictedFactIds":[],"playbook":{"id":"pickup_block","taskPattern":"pickup block","summary":"short strategy","steps":["step 1","step 2"],"pitfalls":["pitfall learned"],"expectedGraspOpeningRange":[0.15,0.25],"safeGraspZMm":2},"lessons":["short lesson"]}',
    ].join("\n");

    const text = await this.callInteractions(
      "You distill robot runs into compact structured JSON memory updates. Return strict JSON only.",
      [{ type: "text", text: prompt }],
      params.signal,
    );

    const parsed = parseStrictJson(text, distillOutputSchema);
    const now = Date.now();

    for (const factId of parsed.contradictedFactIds) {
      params.db.contradictRigFact(factId);
    }

    const existingById = new Map(params.existingFacts.map((f) => [f.id, f]));
    for (const fact of parsed.rigFacts) {
      const prev = existingById.get(fact.id);
      params.db.upsertRigFact({
        id: fact.id,
        rigFingerprint: params.rigFingerprint,
        category: fact.category,
        summary: fact.summary,
        data: prev?.data ?? {},
        confidence: prev
          ? Math.min(0.99, Math.max(prev.confidence, fact.confidence) + 0.03)
          : fact.confidence,
        confirmCount: (prev?.confirmCount ?? 0) + 1,
        contradictCount: prev?.contradictCount ?? 0,
        updatedAt: now,
      });
    }

    if (parsed.playbook) {
      const prev = params.existingPlaybook;
      const succeeded = params.episode.outcome === "completed";
      params.db.upsertPlaybook({
        id: parsed.playbook.id,
        rigFingerprint: params.rigFingerprint,
        taskPattern: parsed.playbook.taskPattern,
        targetConcept: parsed.targetConcept,
        summary: parsed.playbook.summary,
        steps: parsed.playbook.steps,
        pitfalls: dedupeStrings([
          ...(prev?.pitfalls ?? []),
          ...parsed.playbook.pitfalls,
        ]).slice(0, 8),
        expectedGraspOpeningRange:
          parsed.playbook.expectedGraspOpeningRange ??
          prev?.expectedGraspOpeningRange ??
          null,
        safeGraspZMm:
          parsed.playbook.safeGraspZMm ?? prev?.safeGraspZMm ?? null,
        successCount: (prev?.successCount ?? 0) + (succeeded ? 1 : 0),
        failCount: (prev?.failCount ?? 0) + (succeeded ? 0 : 1),
        updatedAt: now,
      });
    }

    return parsed;
  }

  private async callInteractions(
    systemInstruction: string,
    content: InteractionContentPart[],
    signal?: AbortSignal,
  ): Promise<string> {
    const timeoutSignal = AbortSignal.timeout(this.timeoutMs);
    const combinedSignal = signal
      ? AbortSignal.any([signal, timeoutSignal])
      : timeoutSignal;

    const response = await fetch(GEMINI_INTERACTIONS_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": this.apiKey,
      },
      body: JSON.stringify({
        model: this.model,
        store: false,
        system_instruction: systemInstruction,
        input: [
          {
            type: "user_input",
            content,
          },
        ],
        generation_config: {
          thinking_level: "low",
        },
        ...(this.fast ? { service_tier: "priority" } : {}),
      }),
      signal: combinedSignal,
    });

    if (!response.ok) {
      const errBody = await response.text().catch(() => "");
      throw new Error(
        `Background Gemini (${this.model}) error ${response.status}: ${errBody.slice(0, 400)}`,
      );
    }

    const payload = (await response.json()) as Record<string, unknown>;
    return extractInteractionText(payload);
  }
}

function extractInteractionText(payload: Record<string, unknown>): string {
  const steps = payload["steps"];
  if (!Array.isArray(steps)) return "";
  const chunks: string[] = [];
  for (const step of steps) {
    if (typeof step !== "object" || step === null) continue;
    const record = step as Record<string, unknown>;
    if (record["type"] === "model_output" && Array.isArray(record["content"])) {
      for (const part of record["content"]) {
        if (typeof part !== "object" || part === null) continue;
        const p = part as Record<string, unknown>;
        if (p["type"] === "text" && typeof p["text"] === "string") {
          chunks.push(p["text"]);
        }
      }
    } else if (record["type"] === "text" && typeof record["text"] === "string") {
      chunks.push(record["text"]);
    }
  }
  return chunks.join("\n").trim();
}

function parseStrictJson<T>(raw: string, schema: z.ZodType<T>): T {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
  const firstBrace = cleaned.indexOf("{");
  const lastBrace = cleaned.lastIndexOf("}");
  const slice =
    firstBrace >= 0 && lastBrace > firstBrace
      ? cleaned.slice(firstBrace, lastBrace + 1)
      : cleaned;
  return schema.parse(JSON.parse(slice));
}

function dedupeStrings(items: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    const trimmed = item.trim();
    if (!trimmed || seen.has(trimmed.toLowerCase())) continue;
    seen.add(trimmed.toLowerCase());
    out.push(trimmed);
  }
  return out;
}
