import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import type { RobotToolCall, RobotToolResult } from "hebbian-rua";

export interface RunLogger {
  readonly rawLogPath: string;
  info(message: string): void;
  rawOnly(line: string): void;
  getSummaries(): string[];
  turnStart(turn: number, effort: string, elapsedTotalMs: number): void;
  turnResponse(
    turn: number,
    turnLatencyMs: number,
    effort: string,
    reasoningSummaries: readonly string[],
    toolCalls: readonly RobotToolCall[],
  ): void;
  toolBatchSummary(
    results: readonly RobotToolResult[],
    batchElapsedMs: number,
  ): void;
}

export function createRunLogger(
  memoryDir: string,
  runId: string,
  sink: (line: string) => void = (line) => console.log(line),
): RunLogger {
  const logsDir = join(memoryDir, "logs");
  mkdirSync(logsDir, { recursive: true });
  const rawLogPath = join(logsDir, `${runId}.log`);
  const summaries: string[] = [];

  const writeRaw = (line: string): void => {
    const stamp = new Date().toISOString();
    appendFileSync(rawLogPath, `${stamp} ${line}\n`);
  };

  const recordSummary = (line: string): void => {
    summaries.push(line);
  };

  return {
    rawLogPath,
    info(message: string): void {
      writeRaw(message);
      recordSummary(message);
      sink(message);
    },
    rawOnly(line: string): void {
      writeRaw(line);
    },
    getSummaries(): string[] {
      return [...summaries];
    },
    turnStart(turn: number, effort: string, elapsedTotalMs: number): void {
      const msg = `\n[Turn ${turn} | +${(elapsedTotalMs / 1000).toFixed(1)}s | reasoning=${effort}] thinking...`;
      writeRaw(msg);
      sink(msg);
    },
    turnResponse(
      turn: number,
      turnLatencyMs: number,
      effort: string,
      reasoningSummaries: readonly string[],
      toolCalls: readonly RobotToolCall[],
    ): void {
      const header = `[Turn ${turn} | ${(turnLatencyMs / 1000).toFixed(1)}s | ${effort}]`;
      writeRaw(header);
      recordSummary(header);
      sink(header);

      const thought = summarizeReasoning(reasoningSummaries);
      if (thought) {
        const thoughtLine = `  thought: ${thought}`;
        writeRaw(thoughtLine);
        sink(thoughtLine);
      }

      if (toolCalls.length === 0) {
        sink("  (no tool calls)");
        return;
      }
      for (const call of toolCalls) {
        const line = `  -> ${formatToolCall(call)}`;
        writeRaw(line);
        recordSummary(line);
        sink(line);
      }
    },
    toolBatchSummary(
      results: readonly RobotToolResult[],
      batchElapsedMs: number,
    ): void {
      for (const result of results) {
        const summary = `  <- ${result.call.name}: ${formatToolResult(result)} (${(batchElapsedMs / 1000).toFixed(1)}s)`;
        writeRaw(summary);
        recordSummary(summary);
        sink(summary);
      }
    },
  };
}

function summarizeReasoning(summaries: readonly string[]): string {
  const combined = summaries
    .map((s) => s.replace(/\s+/g, " ").trim())
    .filter((s) => s.length > 0)
    .join(" ");
  if (!combined) return "";
  return combined.length > 260 ? `${combined.slice(0, 257)}...` : combined;
}

function formatToolCall(call: RobotToolCall): string {
  const args =
    typeof call.arguments === "object" && call.arguments !== null
      ? (call.arguments as Record<string, unknown>)
      : {};

  switch (call.name) {
    case "action_sequence": {
      const steps = Array.isArray(args["steps"]) ? args["steps"] : [];
      const formatted = steps.map((raw) => {
        if (typeof raw !== "object" || raw === null) return "?";
        const s = raw as Record<string, unknown>;
        const parts: string[] = [];
        const goal = s["goal"] as Record<string, unknown> | undefined;
        if (Array.isArray(goal?.["position_mm"])) {
          const p = goal["position_mm"] as number[];
          parts.push(`[${p.map((n) => Math.round(n)).join(", ")}]mm`);
        }
        const orient = goal?.["orientation"] as
          | Record<string, unknown>
          | undefined;
        if (typeof orient?.["jaw_yaw_degrees"] === "number") {
          parts.push(`yaw=${Math.round(orient["jaw_yaw_degrees"])}°`);
        }
        if (typeof s["gripper_opening"] === "number") {
          parts.push(`grip=${s["gripper_opening"]}`);
        }
        if (typeof s["max_joint_speed_degrees_per_second"] === "number") {
          parts.push(`spd=${s["max_joint_speed_degrees_per_second"]}`);
        }
        return parts.join(" ") || "step";
      });
      return `action_sequence (${steps.length} step${steps.length === 1 ? "" : "s"}): ${formatted.join(" -> ")}`;
    }

    case "preview_pose": {
      const poses = Array.isArray(args["poses"]) ? args["poses"] : [];
      const coords = poses.slice(0, 4).map((raw) => {
        const pose = (raw as Record<string, unknown> | undefined)?.["pose"] as
          | Record<string, unknown>
          | undefined;
        const pos = pose?.["position_mm"];
        return Array.isArray(pos) ? `[${pos.join(",")}]` : "?";
      });
      return `preview_pose (${poses.length}): ${coords.join(", ")}${poses.length > 4 ? ", ..." : ""}`;
    }

    case "update_plan": {
      const steps = Array.isArray(args["steps"]) ? args["steps"] : [];
      const active = steps.find(
        (s) =>
          typeof s === "object" &&
          s !== null &&
          (s as Record<string, unknown>)["status"] === "active",
      ) as Record<string, unknown> | undefined;
      const doneCount = steps.filter(
        (s) =>
          typeof s === "object" &&
          s !== null &&
          (s as Record<string, unknown>)["status"] === "done",
      ).length;
      const activeText =
        typeof active?.["text"] === "string"
          ? active["text"].slice(0, 120)
          : "no active step";
      return `update_plan (${doneCount}/${steps.length} done): ${activeText}`;
    }

    case "update_notes": {
      const notes = Array.isArray(args["notes"]) ? args["notes"] : [];
      const last = notes[notes.length - 1];
      const preview =
        typeof last === "string" ? ` — "${last.slice(0, 100)}"` : "";
      return `update_notes (${notes.length} note${notes.length === 1 ? "" : "s"})${preview}`;
    }

    case "observe": {
      const src =
        typeof args["source"] === "string" ? args["source"] : "live";
      return `observe (${src})`;
    }

    case "finish": {
      const reason =
        typeof args["reason"] === "string" ? args["reason"] : "";
      return `finish: ${reason.slice(0, 160)}`;
    }

    default:
      return `${call.name} ${JSON.stringify(args).slice(0, 120)}`;
  }
}

function formatToolResult(result: RobotToolResult): string {
  if (result.halt) return `HALT: ${result.text.slice(0, 140)}`;
  if (result.interrupted) return `INTERRUPTED: ${result.text.slice(0, 140)}`;
  if (result.isError) return `ERROR: ${result.text.slice(0, 160)}`;
  if (result.text === "ok") return "ok";

  const text = result.text;
  if (result.call.name === "preview_pose") {
    const exact = (text.match(/"kind"\s*:\s*"exact"/g) ?? []).length;
    const projected = (text.match(/"kind"\s*:\s*"projected"/g) ?? []).length;
    const unreachable = (text.match(/"kind"\s*:\s*"unreachable"/g) ?? [])
      .length;
    const parts: string[] = [];
    if (exact > 0) parts.push(`${exact} exact`);
    if (projected > 0) parts.push(`${projected} projected`);
    if (unreachable > 0) parts.push(`${unreachable} unreachable`);
    return parts.length > 0 ? parts.join(", ") : "ok";
  }

  if (result.call.name === "action_sequence") {
    const bits: string[] = [];
    try {
      const parsed = JSON.parse(text) as {
        phase?: { state?: string; failure?: { reason?: string } };
        steps?: Array<
          Array<{
            record?: {
              label?: string;
              completion?: {
                gripper?: { kind?: string; measured_angle_degrees?: number };
              };
              achieved?: { position_mm?: number[] };
            };
          }>
        >;
      };
      if (parsed.phase?.failure?.reason) {
        bits.push(`FAIL(${parsed.phase.failure.reason})`);
      } else if (parsed.phase?.state) {
        bits.push(parsed.phase.state);
      }
      let lastPos: number[] | undefined;
      let lastGrip: { kind?: string; measured_angle_degrees?: number } | undefined;
      for (const grp of parsed.steps ?? []) {
        for (const item of grp) {
          const rec = item.record;
          if (rec?.achieved?.position_mm) lastPos = rec.achieved.position_mm;
          if (rec?.label === "set_gripper" && rec.completion?.gripper) {
            lastGrip = rec.completion.gripper;
          }
        }
      }
      if (lastPos && lastPos.length >= 3) {
        bits.push(
          `at=[${Math.round(lastPos[0]!)}, ${Math.round(lastPos[1]!)}, ${Math.round(lastPos[2]!)}]mm`,
        );
      }
      if (lastGrip) {
        const deg =
          lastGrip.measured_angle_degrees !== undefined
            ? `${lastGrip.measured_angle_degrees.toFixed(1)}°`
            : "?";
        if (lastGrip.kind === "stopped_short") {
          bits.push(`grip=GRASPED(${deg})`);
        } else if (
          lastGrip.measured_angle_degrees !== undefined &&
          lastGrip.measured_angle_degrees < 5
        ) {
          bits.push(`grip=EMPTY(${deg})`);
        } else {
          bits.push(`grip=${lastGrip.kind ?? "ok"}(${deg})`);
        }
      }
    } catch {
      bits.push("ok");
    }
    return bits.length > 0 ? bits.join(" · ") : "ok";
  }

  return text.length > 140 ? `${text.slice(0, 137)}...` : text;
}
