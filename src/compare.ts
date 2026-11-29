import type { MemoryDb } from "./db.js";
import type { EpisodeRecord } from "./types.js";

/**
 * Formats a clean side-by-side latency comparison table across baseline (memory OFF)
 * and memory-enabled runs grouped by detected scenario (`no_change`, `partial_change`, `major_change`).
 */
export function formatLatencyComparison(db: MemoryDb): string {
  const episodes = db.listEpisodes({ limit: 100 });
  if (episodes.length === 0) {
    return "No runs recorded in Memory DB yet. Run `seed` or `run` first.";
  }

  const lines: string[] = [];
  lines.push("=== LATENCY REDUCTION BENCHMARK REPORT ===");
  lines.push("");

  // Per-run table
  const header = [
    pad("Run ID", 10),
    pad("Mode", 6),
    pad("Scenario", 14),
    pad("Effort", 11),
    pad("Outcome", 9),
    pad("Turns", 5),
    pad("SAM+BG", 8),
    pad("Model", 8),
    pad("Motion", 7),
    pad("Total", 8),
    pad("OutTok", 7),
  ].join(" | ");
  lines.push(header);
  lines.push("-".repeat(header.length));

  for (const ep of episodes) {
    const lookupMs = ep.samMs + ep.backgroundModelMs;
    lines.push(
      [
        pad(ep.id.slice(0, 8), 10),
        pad(ep.memoryMode, 6),
        pad(ep.detectedScenario, 14),
        pad(ep.reasoningEffortUsed, 11),
        pad(ep.outcome, 9),
        pad(String(ep.turns), 5),
        pad(fmtSec(lookupMs), 8),
        pad(fmtSec(ep.mainModelMs), 8),
        pad(fmtSec(ep.robotMotionMs), 7),
        pad(fmtSec(ep.totalWallMs), 8),
        pad(String(ep.outputTokens), 7),
      ].join(" | "),
    );
  }

  // Aggregate comparison: Baseline (memoryMode=off, or cold fresh-memory run) vs Warm Memory runs
  const explicitBaseline = episodes.filter(
    (e) => e.memoryMode === "off" && e.outcome === "completed",
  );
  const coldBaseline = episodes.filter(
    (e) =>
      e.memoryMode === "auto" &&
      e.detectedScenario === "cold" &&
      e.outcome === "completed",
  );
  const baseline =
    explicitBaseline.length > 0 ? explicitBaseline : coldBaseline;
  const baselineLabel =
    explicitBaseline.length > 0 ? "memory=off" : "fresh-memory/cold";

  const warmRuns = episodes.filter(
    (e) =>
      e.memoryMode === "auto" &&
      e.detectedScenario !== "cold" &&
      e.outcome === "completed",
  );

  lines.push("");
  lines.push("=== SUMMARY (COMPLETED RUNS) ===");

  if (baseline.length > 0) {
    const avgBaseMs = avg(baseline.map((e) => e.totalWallMs));
    const avgBaseTurns = avg(baseline.map((e) => e.turns));
    lines.push(
      `Baseline (${baselineLabel}, n=${baseline.length}): avg ${fmtSec(avgBaseMs)} | avg ${avgBaseTurns.toFixed(1)} turns`,
    );

    const scenarios: Array<EpisodeRecord["detectedScenario"]> = [
      "no_change",
      "partial_change",
      "major_change",
    ];
    for (const scenario of scenarios) {
      const group = warmRuns.filter((e) => e.detectedScenario === scenario);
      if (group.length === 0) continue;
      const avgMs = avg(group.map((e) => e.totalWallMs));
      const avgTurns = avg(group.map((e) => e.turns));
      const avgLookup = avg(group.map((e) => e.samMs + e.backgroundModelMs));
      const speedup = avgBaseMs > 0 && avgMs > 0 ? avgBaseMs / avgMs : 0;
      const pctSaved =
        avgBaseMs > 0 ? ((avgBaseMs - avgMs) / avgBaseMs) * 100 : 0;
      lines.push(
        `Memory ON [${scenario}] (n=${group.length}): avg ${fmtSec(avgMs)} (lookup ${fmtSec(avgLookup)}, ${avgTurns.toFixed(1)} turns) -> ${speedup.toFixed(2)}x faster (${pctSaved >= 0 ? "-" : "+"}${Math.abs(pctSaved).toFixed(0)}%)`,
      );
    }
  } else {
    lines.push(
      "No completed baseline (memory=off or cold) runs yet.",
    );
  }

  return lines.join("\n");
}

function avg(nums: readonly number[]): number {
  if (nums.length === 0) return 0;
  return nums.reduce((acc, n) => acc + n, 0) / nums.length;
}

function fmtSec(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function pad(text: string, width: number): string {
  return text.length >= width
    ? text.slice(0, width)
    : text + " ".repeat(width - text.length);
}
