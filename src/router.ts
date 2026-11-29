import type { ReasoningEffort } from "../../examples/typescript/agent/src/providers/types.js";
import {
  type BackgroundGeminiClient,
  inferTargetConceptFast,
} from "./background-gemini.js";
import { pixelDeltaToWorldMm, pixelToWorldMm } from "./calibration.js";
import type { MemoryDb } from "./db.js";
import type { MetaSam31Client } from "./sam31.js";
import type {
  AffineTransform,
  MemoryBrief,
  RigFact,
  SamDetection,
  ScenarioKind,
  TurnPerceptionUpdate,
} from "./types.js";

/** Thresholds in normalized overhead frame coordinates [0..1]. */
const NO_CHANGE_MAX_CENTROID_DIST = 0.018;
const NO_CHANGE_MAX_AREA_REL_DIFF = 0.25;
const PARTIAL_CHANGE_MAX_AREA_REL_DIFF = 0.65;

export interface RouteMemoryOptions {
  rigFingerprint: string;
  task: string;
  overheadCamera: string;
  wristCamera: string | null;
  overheadJpeg: Uint8Array | undefined;
  wristJpeg?: Uint8Array;
  db: MemoryDb;
  samClient: MetaSam31Client | null;
  backgroundGemini: BackgroundGeminiClient | null;
  defaultReasoningEffort: ReasoningEffort;
  adaptiveReasoning: boolean;
  scenarioOverride?: Exclude<ScenarioKind, "cold">;
  signal?: AbortSignal;
  log?: (line: string) => void;
}

/**
 * Pre-run Memory Router:
 *  1. Looks up matching episode, playbook, rig facts, and overhead calibration from SQLite.
 *  2. Calls Hosted SAM 3.1 (Meta Model API) on the current overhead frame to localize the target.
 *  3. Computes pixel shift & calibrated robot world (X, Y) mm estimate.
 *  4. Confirms scene semantics with the fast background Gemini model (low thinking).
 *  5. Classifies into `cold | no_change | partial_change | major_change` and builds a concise MemoryBrief.
 */
export async function buildMemoryBrief(
  options: RouteMemoryOptions,
): Promise<MemoryBrief> {
  const startedAt = performance.now();
  const log = options.log ?? (() => {});

  const rigFacts = options.db.getRigFacts(options.rigFingerprint);
  const rawCalibration = options.db.getCalibration(options.rigFingerprint);
  // Only trust a fitted transform if its RMSE is reasonable (< 18mm)
  const calibration =
    rawCalibration &&
    (rawCalibration.rmseMm === null || rawCalibration.rmseMm <= 18)
      ? rawCalibration
      : null;

  const completedEpisodes = options.db.listEpisodes({
    rigFingerprint: options.rigFingerprint,
    outcome: "completed",
    limit: 10,
  });
  const recentAnchors = completedEpisodes
    .filter((ep) => ep.cleanAnchor === true && ep.samDetections[0] && ep.graspPoseMm)
    .slice(0, 5)
    .map((ep) => ({
      episodeId: ep.id,
      pixelNorm: ep.samDetections[0]!.centroidNorm,
      graspPoseMm: ep.graspPoseMm!,
      jawYawDegrees: ep.graspYawDegrees,
    }));

  const initialConcept = inferTargetConceptFast(options.task);
  const matchedEpisode = options.db.findBestMatchingEpisode(
    options.rigFingerprint,
    options.task,
    initialConcept,
  );
  const targetConcept = inferTargetConceptFast(
    options.task,
    matchedEpisode?.targetConcept,
  );
  const matchedPlaybook = options.db.findBestPlaybook(
    options.rigFingerprint,
    options.task,
    targetConcept,
  );

  const isColdStart =
    !matchedEpisode &&
    !matchedPlaybook &&
    rigFacts.length === 0 &&
    !calibration &&
    !options.scenarioOverride;

  // 1. Run Hosted SAM 3.1 (overhead) and Background Gemini (overhead + wrist) IN PARALLEL!
  // On a true cold start (empty DB), skip Background Gemini scene diff and only run SAM 3.1.
  const samPromise =
    options.samClient && options.overheadJpeg
      ? options.samClient
          .segment({
            prompt: targetConcept,
            jpeg: options.overheadJpeg,
            minConfidence: 0.3,
            ...(options.signal === undefined ? {} : { signal: options.signal }),
          })
          .catch((error: unknown) => {
            log(
              `[memory:sam3.1] warning: ${error instanceof Error ? error.message : String(error)}`,
            );
            return null;
          })
      : Promise.resolve(null);

  const bgPromise =
    !isColdStart && options.backgroundGemini && options.overheadJpeg
      ? options.backgroundGemini
          .verifySceneSemantics({
            task: options.task,
            targetConcept,
            overheadCamera: options.overheadCamera,
            wristCamera: options.wristCamera,
            currentOverheadJpeg: options.overheadJpeg,
            ...(options.wristJpeg === undefined
              ? {}
              : { currentWristJpeg: options.wristJpeg }),
            referenceKeyframePath: matchedEpisode?.keyframePath ?? null,
            matchedEpisode,
            ...(options.signal === undefined ? {} : { signal: options.signal }),
          })
          .catch((error: unknown) => {
            log(
              `[memory:bg-gemini] fallback to geometric classification (${error instanceof Error ? error.message : String(error)})`,
            );
            return null;
          })
      : Promise.resolve(null);

  const [samResult, bgResult] = await Promise.all([samPromise, bgPromise]);

  const samMs = samResult?.latencyMs ?? 0;
  const currentDetections = samResult?.detections ?? [];
  if (samResult) {
    log(
      `[memory:sam3.1] prompt="${targetConcept}" -> ${currentDetections.length} match(es) in ${samMs}ms${
        currentDetections[0]
          ? ` top=(${currentDetections[0].centroidNorm[0].toFixed(3)}, ${currentDetections[0].centroidNorm[1].toFixed(3)}, conf=${currentDetections[0].confidence?.toFixed(2) ?? "?"})`
          : ""
      }`,
    );
  }

  // Cold start: nothing in DB yet for this rig
  if (isColdStart) {
    const top = currentDetections[0];
    return {
      scenario: "cold",
      confidence: 0,
      targetConcept,
      matchedEpisode: null,
      matchedPlaybook: null,
      rigFacts: [],
      calibration: null,
      recentAnchors: [],
      currentDetections,
      deltaFromMatched: null,
      semanticSummary: top
        ? `No prior memory for this rig yet. SAM 3.1 located "${targetConcept}" in overhead image at normalized (${top.centroidNorm[0]}, ${top.centroidNorm[1]}).`
        : "No prior memory for this rig yet; proceeding from scratch.",
      recommendedReasoningEffort: options.defaultReasoningEffort,
      timings: {
        samMs,
        backgroundModelMs: 0,
        totalLookupMs: Math.round(performance.now() - startedAt),
      },
    };
  }

  // 2. Geometric comparison against the matched episode + overhead calibration
  const currentTop = currentDetections[0] ?? null;
  const referenceTop = matchedEpisode?.samDetections[0] ?? null;

  let deltaFromMatched: MemoryBrief["deltaFromMatched"] = null;
  let geometricGuess: Exclude<ScenarioKind, "cold"> = "partial_change";
  let deltaSummary = "No prior SAM 3.1 detection stored on matched episode.";

  if (currentTop) {
    const directCalibratedXy = calibration
      ? pixelToWorldMm(
          calibration,
          currentTop.centroidNorm[0],
          currentTop.centroidNorm[1],
        )
      : null;

    if (referenceTop) {
      const dx = round4(currentTop.centroidNorm[0] - referenceTop.centroidNorm[0]);
      const dy = round4(currentTop.centroidNorm[1] - referenceTop.centroidNorm[1]);
      const dist = round4(Math.hypot(dx, dy));
      const areaRatioChange =
        referenceTop.areaRatio > 0
          ? round4(
              Math.abs(currentTop.areaRatio - referenceTop.areaRatio) /
                referenceTop.areaRatio,
            )
          : 0;

      const worldShift = calibration
        ? pixelDeltaToWorldMm(calibration, dx, dy, referenceTop.centroidNorm)
        : null;

      let estimatedTargetXy: [number, number] | null = directCalibratedXy;
      if (
        !estimatedTargetXy &&
        dist <= NO_CHANGE_MAX_CENTROID_DIST &&
        matchedEpisode?.cleanAnchor &&
        matchedEpisode?.graspPoseMm
      ) {
        // Exact same pixel spot on fixed overhead camera -> same robot XY even before calibration!
        estimatedTargetXy = [
          matchedEpisode.graspPoseMm[0],
          matchedEpisode.graspPoseMm[1],
        ];
      } else if (
        worldShift &&
        matchedEpisode?.cleanAnchor &&
        matchedEpisode?.graspPoseMm &&
        !directCalibratedXy
      ) {
        estimatedTargetXy = [
          round1(matchedEpisode.graspPoseMm[0] + worldShift.dxMm),
          round1(matchedEpisode.graspPoseMm[1] + worldShift.dyMm),
        ];
      }

      deltaFromMatched = {
        centroidShiftNorm: { dx, dy, dist },
        areaRatioChange,
        estimatedWorldShiftMm: worldShift,
        estimatedTargetWorldXyMm: estimatedTargetXy,
      };

      if (
        dist <= NO_CHANGE_MAX_CENTROID_DIST &&
        areaRatioChange <= NO_CHANGE_MAX_AREA_REL_DIFF
      ) {
        geometricGuess = "no_change";
        deltaSummary = `Target "${targetConcept}" matches reference pixel spot (shift=${dist}, areaDiff=${(areaRatioChange * 100).toFixed(0)}%).`;
      } else if (areaRatioChange <= PARTIAL_CHANGE_MAX_AREA_REL_DIFF) {
        geometricGuess = "partial_change";
        deltaSummary = `Target "${targetConcept}" shifted by norm (${dx}, ${dy})${
          worldShift
            ? ` (~${worldShift.dxMm}mm X, ${worldShift.dyMm}mm Y)`
            : ""
        }.`;
      } else {
        geometricGuess = "major_change";
        deltaSummary = `Target "${targetConcept}" size/shape changed heavily (areaDiff=${(areaRatioChange * 100).toFixed(0)}%).`;
      }
    } else if (directCalibratedXy) {
      deltaFromMatched = {
        centroidShiftNorm: { dx: 0, dy: 0, dist: 0 },
        areaRatioChange: 0,
        estimatedWorldShiftMm: null,
        estimatedTargetWorldXyMm: directCalibratedXy,
      };
      geometricGuess = "partial_change";
      deltaSummary = `SAM 3.1 localized "${targetConcept}" at calibrated robot XY [${directCalibratedXy[0]}, ${directCalibratedXy[1]}] mm (no prior SAM baseline on episode).`;
    }
  } else if (options.samClient && options.overheadJpeg) {
    geometricGuess = "major_change";
    deltaSummary = `SAM 3.1 found 0 matches for "${targetConcept}" in current overhead frame.`;
  }

  // 3. Reconcile parallel Background Gemini + SAM 3.1 geometry safely
  const backgroundModelMs = bgResult?.latencyMs ?? 0;
  let finalScenario: Exclude<ScenarioKind, "cold"> =
    bgResult?.output.scenario ?? geometricGuess;
  const confidence = bgResult?.output.confidence ?? currentTop?.confidence ?? 0.65;
  const semanticSummary = bgResult?.output.semanticSummary ?? deltaSummary;

  // Safety guard: never allow `no_change` if SAM 3.1 saw 0 matches or a clear spatial shift!
  if (geometricGuess === "major_change") {
    finalScenario = "major_change";
  } else if (
    finalScenario === "no_change" &&
    geometricGuess === "partial_change"
  ) {
    finalScenario = "partial_change";
  }

  if (bgResult) {
    log(
      `[memory:bg-gemini] scenario=${finalScenario} conf=${confidence.toFixed(2)} (${backgroundModelMs}ms) — ${semanticSummary}`,
    );
  }

  if (options.scenarioOverride) {
    finalScenario = options.scenarioOverride;
    log(`[memory:router] scenarioOverride active -> ${finalScenario}`);
  }

  const recommendedReasoningEffort = chooseReasoningEffort(
    finalScenario,
    options.defaultReasoningEffort,
    options.adaptiveReasoning,
  );

  return {
    scenario: finalScenario,
    confidence,
    targetConcept,
    matchedEpisode,
    matchedPlaybook,
    rigFacts,
    calibration,
    recentAnchors,
    currentDetections,
    deltaFromMatched,
    semanticSummary,
    recommendedReasoningEffort,
    timings: {
      samMs,
      backgroundModelMs,
      totalLookupMs: Math.round(performance.now() - startedAt),
    },
  };
}

function chooseReasoningEffort(
  scenario: Exclude<ScenarioKind, "cold">,
  requestedDefault: ReasoningEffort,
  adaptive: boolean,
): ReasoningEffort {
  if (!adaptive) return requestedDefault;
  switch (scenario) {
    case "no_change":
      return "low";
    case "partial_change":
      return "medium";
    case "major_change":
      return "high";
  }
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

export interface PerTurnUpdateOptions {
  turnNumber: number;
  task: string;
  targetConcept: string;
  overheadCamera: string;
  wristCamera: string | null;
  currentOverheadJpeg: Uint8Array | undefined;
  currentWristJpeg?: Uint8Array;
  previousSamDetection: SamDetection | null;
  calibration: AffineTransform | null;
  rigFacts: readonly RigFact[];
  lastActionSummary: string;
  lastTurnHadGraspContact: boolean;
  armPoseText: string;
  samClient: MetaSam31Client | null;
  backgroundGemini: BackgroundGeminiClient | null;
  signal?: AbortSignal;
  log?: (line: string) => void;
}

/**
 * Runs SAM 3.1 (on the fixed overhead frame) and fast Background Gemini
 * (on BOTH overhead + wrist frames) IN PARALLEL right after each robot move,
 * producing a live structured perception update for the main Gemini model.
 */
export async function buildPerTurnUpdate(
  options: PerTurnUpdateOptions,
): Promise<TurnPerceptionUpdate | null> {
  if (!options.currentOverheadJpeg) return null;
  if (!options.samClient && !options.backgroundGemini) return null;

  const startedAt = performance.now();
  const log = options.log ?? (() => {});
  const overheadJpeg = options.currentOverheadJpeg;

  const rigFactsSummary = options.rigFacts
    .slice(0, 5)
    .map((f) => `[${f.category}] ${f.summary}`)
    .join(" | ");

  // Run SAM 3.1 and Background Gemini CONCURRENTLY to minimize turn overhead (~3-4s wall time)
  const samPromise = options.samClient
    ? options.samClient
        .segment({
          prompt: options.targetConcept,
          jpeg: overheadJpeg,
          minConfidence: 0.3,
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        })
        .catch((error: unknown) => {
          log(
            `[live:sam3.1] warning: ${error instanceof Error ? error.message : String(error)}`,
          );
          return null;
        })
    : Promise.resolve(null);

  const bgPromise = options.backgroundGemini
    ? options.backgroundGemini
        .analyzeTurnUpdate({
          task: options.task,
          targetConcept: options.targetConcept,
          turnNumber: options.turnNumber,
          overheadCamera: options.overheadCamera,
          wristCamera: options.wristCamera,
          currentOverheadJpeg: overheadJpeg,
          ...(options.currentWristJpeg === undefined
            ? {}
            : { currentWristJpeg: options.currentWristJpeg }),
          lastActionSummary: options.lastActionSummary,
          armPoseText: options.armPoseText,
          rigFactsSummary,
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        })
        .catch((error: unknown) => {
          log(
            `[live:bg-gemini] warning: ${error instanceof Error ? error.message : String(error)}`,
          );
          return null;
        })
    : Promise.resolve(null);

  const [samResult, bgResult] = await Promise.all([samPromise, bgPromise]);

  const samMs = samResult?.latencyMs ?? 0;
  const backgroundModelMs = bgResult?.latencyMs ?? 0;
  const samDetections = samResult?.detections ?? [];
  const top = samDetections[0] ?? null;

  let pixelDeltaFromPrevTurn: TurnPerceptionUpdate["pixelDeltaFromPrevTurn"] =
    null;
  let estimatedWorldShiftMm: TurnPerceptionUpdate["estimatedWorldShiftMm"] =
    null;
  let estimatedTargetWorldXyMm: [number, number] | null = null;
  let blockStatus: TurnPerceptionUpdate["blockStatus"] = "not_detected";

  if (top) {
    if (options.calibration) {
      estimatedTargetWorldXyMm = pixelToWorldMm(
        options.calibration,
        top.centroidNorm[0],
        top.centroidNorm[1],
      );
    }

    if (options.previousSamDetection) {
      const prev = options.previousSamDetection;
      const dx = round4(top.centroidNorm[0] - prev.centroidNorm[0]);
      const dy = round4(top.centroidNorm[1] - prev.centroidNorm[1]);
      const dist = round4(Math.hypot(dx, dy));
      pixelDeltaFromPrevTurn = { dx, dy, dist };
      if (options.calibration) {
        estimatedWorldShiftMm = pixelDeltaToWorldMm(
          options.calibration,
          dx,
          dy,
          prev.centroidNorm,
        );
      }

      if (dist <= 0.015) {
        blockStatus = "stationary";
      } else if (options.lastTurnHadGraspContact && dy < -0.05) {
        // Only classify as lifted when the gripper ALSO reported contact (never on a backward push!)
        blockStatus = "lifted_or_displaced";
      } else {
        blockStatus = "nudged_or_moved";
      }
    } else {
      blockStatus = "stationary";
    }
  }

  const sceneState =
    bgResult?.output.sceneState ??
    (blockStatus === "lifted_or_displaced"
      ? "object_lifted"
      : blockStatus === "nudged_or_moved"
        ? "object_shifted"
        : "unchanged");

  const factualSummary =
    bgResult?.output.factualSummary ??
    (top
      ? `SAM 3.1 sees "${options.targetConcept}" at norm (${top.centroidNorm[0]}, ${top.centroidNorm[1]}) [${blockStatus}].`
      : `SAM 3.1 did not detect "${options.targetConcept}" in overhead frame.`);

  const relevantMemoryNote = bgResult?.output.relevantMemoryNote ?? null;
  const memoryContradiction = bgResult?.output.memoryContradiction ?? null;

  const totalMs = Math.round(performance.now() - startedAt);
  log(
    `[live-memory | ${totalMs}ms (sam=${samMs}ms || bg=${backgroundModelMs}ms)] state=${sceneState} | block=${blockStatus}${
      top
        ? ` @ (${top.centroidNorm[0].toFixed(3)}, ${top.centroidNorm[1].toFixed(3)})`
        : ""
    }${
      estimatedTargetWorldXyMm
        ? ` -> [${estimatedTargetWorldXyMm[0]}, ${estimatedTargetWorldXyMm[1]}]mm`
        : ""
    }`,
  );
  log(
    `  feed: ${factualSummary}${relevantMemoryNote ? ` | mem: ${relevantMemoryNote}` : ""}${memoryContradiction ? ` | CONTRADICTION: ${memoryContradiction}` : ""}`,
  );

  return {
    turnNumber: options.turnNumber,
    samDetections,
    pixelDeltaFromPrevTurn,
    estimatedWorldShiftMm,
    estimatedTargetWorldXyMm,
    blockStatus,
    sceneState,
    factualSummary,
    relevantMemoryNote,
    memoryContradiction,
    timings: { samMs, backgroundModelMs, totalMs },
  };
}
