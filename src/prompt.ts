import type { MemoryBrief, TurnPerceptionUpdate } from "./types.js";

/**
 * Explains clearly to the main Gemini model what each camera feed represents
 * so it never wastes Turn 1 figuring out which view is fixed vs. gripper-mounted.
 */
export function formatCameraContextSection(
  overheadCamera: string,
  extraCameras: readonly string[],
): string {
  const lines: string[] = [
    "",
    "=== CAMERA LAYOUT CONTEXT ===",
    `- "${overheadCamera}" (FIXED external camera): mounted at an elevated fixed angle viewing the tabletop workspace and arm. Does NOT move with the arm. Use it for global object location, tabletop obstacles, and verifying grasp height (Z) / fingertip clearance.`,
  ];
  for (const cam of extraCameras) {
    if (cam === overheadCamera) continue;
    if (cam.toLowerCase().includes("wrist")) {
      lines.push(
        `- "${cam}" (MOVING gripper-mounted camera): mounted directly on the arm's wrist/gripper looking down past the jaws. Moves with the arm. Use it for fine XY centering over the object and flat-on-flat jaw yaw alignment before descending.`,
      );
    } else {
      lines.push(
        `- "${cam}" (additional workspace camera): secondary view of the arm and workspace.`,
      );
    }
  }
  lines.push(
    "Use BOTH views together: global position & Z clearance from the fixed camera, fine XY & jaw alignment from the wrist camera.",
    "=== END CAMERA LAYOUT ===",
  );
  return lines.join("\n");
}

/**
 * Builds a concise, cache-friendly Memory Brief appended to the main Gemini model's
 * system prompt. Treated strictly as advisory priors: the main model may adopt,
 * adapt, or ignore any part if the live camera contradicts it.
 */
export function formatMemoryPromptSection(brief: MemoryBrief): string {
  const lines: string[] = [
    "",
    "=== MEMORY DB & OVERHEAD SAM 3.1 CONTEXT (FACTUAL PRIORS) ===",
    `Scenario classification: ${brief.scenario.toUpperCase()} (confidence: ${brief.confidence.toFixed(2)})`,
    `Scene diff summary: ${brief.semanticSummary}`,
    "",
    "Notes on using this memory context:",
    "- You own all planning and control decisions; use, adapt, or ignore these stored facts based on the live camera images.",
    "- When stored rig facts and calibrated coordinates match what you see, skip redundant calibration/preview turns and batch safe moves.",
    "- Always lift vertically at the same XY (e.g. [X, Y, 55]) as its own step BEFORE retracting closer to the base so joint direction never reverses mid-step.",
    "- If any stored memory fact contradicts what you observe, record the correction in update_notes so the Memory DB updates.",
  ];

  if (brief.currentDetections.length > 0) {
    lines.push("", "Live SAM 3.1 overhead detections:");
    for (const det of brief.currentDetections.slice(0, 4)) {
      lines.push(
        `- "${det.label}" conf=${det.confidence?.toFixed(2) ?? "?"} normCenter=(${det.centroidNorm[0]}, ${det.centroidNorm[1]}) bboxNorm=[${det.bboxNorm.join(", ")}] area=${det.areaRatio}`,
      );
    }
  }

  if (brief.deltaFromMatched) {
    const d = brief.deltaFromMatched;
    lines.push("", "Overhead geometric comparison vs. matched prior run:");
    lines.push(
      `- Normalized centroid shift: dx=${d.centroidShiftNorm.dx}, dy=${d.centroidShiftNorm.dy} (dist=${d.centroidShiftNorm.dist}), areaDiff=${(d.areaRatioChange * 100).toFixed(0)}%`,
    );
    if (d.estimatedWorldShiftMm) {
      lines.push(
        `- Calibrated world shift: dX=${d.estimatedWorldShiftMm.dxMm}mm, dY=${d.estimatedWorldShiftMm.dyMm}mm`,
      );
    }
    if (d.estimatedTargetWorldXyMm) {
      const tcpNote =
        brief.calibration?.calibrationMode === "tcp_grasp"
          ? " [calibrated directly to grasp TCP at jaw_yaw=90° — fixed-finger Y offset ALREADY included; do NOT add another +20mm Y offset]"
          : "";
      lines.push(
        `- Estimated target robot world XY: [${d.estimatedTargetWorldXyMm[0]}, ${d.estimatedTargetWorldXyMm[1]}] mm${
          brief.calibration?.rmseMm !== null &&
          brief.calibration?.rmseMm !== undefined
            ? ` (calibration RMSE ~${brief.calibration.rmseMm}mm)`
            : ""
        }${tcpNote}`,
      );
    }
  }

  if (brief.recentAnchors.length > 0) {
    lines.push(
      "",
      "Proven overhead pixel -> robot grasp anchors (same fixed camera):",
    );
    for (const a of brief.recentAnchors) {
      lines.push(
        `- run ${a.episodeId.slice(0, 8)}: overhead norm=(${a.pixelNorm[0]}, ${a.pixelNorm[1]}) -> grasped at [${a.graspPoseMm.join(", ")}] mm${a.jawYawDegrees !== null ? ` (yaw=${a.jawYawDegrees}°)` : ""}`,
      );
    }
  }

  if (brief.rigFacts.length > 0) {
    lines.push("", "Verified rig & camera facts:");
    for (const fact of brief.rigFacts.slice(0, 8)) {
      lines.push(
        `- [${fact.category}, conf=${fact.confidence.toFixed(2)}] ${fact.summary}`,
      );
    }
  }

  if (brief.matchedPlaybook) {
    const pb = brief.matchedPlaybook;
    lines.push(
      "",
      `Matched playbook ("${pb.taskPattern}", ${pb.successCount} ok / ${pb.failCount} fail):`,
      `- Summary: ${pb.summary}`,
    );
    if (pb.safeGraspZMm !== null) {
      lines.push(`- Safe grasp Z: ${pb.safeGraspZMm} mm`);
    }
    if (
      pb.expectedGraspOpeningRange &&
      pb.expectedGraspOpeningRange[1] <= 1.0
    ) {
      lines.push(
        `- Expected grasp gripper opening (stopped_short): ${pb.expectedGraspOpeningRange[0]}..${pb.expectedGraspOpeningRange[1]}`,
      );
    }
    if (pb.steps.length > 0) {
      lines.push(`- Proven steps: ${pb.steps.join(" -> ")}`);
    }
    if (pb.pitfalls.length > 0) {
      lines.push(`- Pitfalls to avoid: ${pb.pitfalls.join(" | ")}`);
    }
  }

  if (
    brief.scenario === "no_change" &&
    brief.matchedEpisode &&
    brief.matchedEpisode.winningSequence.length > 0
  ) {
    lines.push(
      "",
      `Previous winning sequence (${brief.matchedEpisode.id.slice(0, 8)}):`,
      JSON.stringify(brief.matchedEpisode.winningSequence),
    );
  }

  lines.push("=== END MEMORY BRIEF ===");
  return lines.join("\n");
}

/**
 * Formats the live per-turn SAM 3.1 + Background Gemini factual feed & memory update
 * appended to each post-motion observation (pure facts + memory, never action commands).
 */
export function formatTurnUpdateSection(update: TurnPerceptionUpdate): string {
  const lines: string[] = [
    "",
    `=== LIVE TURN ${update.turnNumber} SAM 3.1 + MEMORY FEED UPDATE ===`,
    `Scene state: ${update.sceneState} | SAM tracker: ${update.blockStatus}`,
    `Feed observation: ${update.factualSummary}`,
  ];
  if (update.relevantMemoryNote) {
    lines.push(`Relevant stored memory: ${update.relevantMemoryNote}`);
  }
  if (update.memoryContradiction) {
    lines.push(`Memory contradiction flagged: ${update.memoryContradiction}`);
  }

  const top = update.samDetections[0];
  if (top) {
    lines.push(
      `Live SAM 3.1 overhead detection: "${top.label}" conf=${top.confidence?.toFixed(2) ?? "?"} norm=(${top.centroidNorm[0]}, ${top.centroidNorm[1]}) area=${top.areaRatio}`,
    );
  }
  if (update.pixelDeltaFromPrevTurn) {
    const d = update.pixelDeltaFromPrevTurn;
    lines.push(
      `Shift since previous turn: norm (dx=${d.dx}, dy=${d.dy}, dist=${d.dist})${
        update.estimatedWorldShiftMm
          ? ` ≈ (${update.estimatedWorldShiftMm.dxMm}mm X, ${update.estimatedWorldShiftMm.dyMm}mm Y)`
          : ""
      }`,
    );
  }
  if (update.estimatedTargetWorldXyMm) {
    lines.push(
      `Updated calibrated grasp TCP XY (jaw_yaw=90°, finger offset included if block-calibrated): [${update.estimatedTargetWorldXyMm[0]}, ${update.estimatedTargetWorldXyMm[1]}] mm`,
    );
  }

  lines.push("=== END LIVE FEED UPDATE ===");
  return lines.join("\n");
}
