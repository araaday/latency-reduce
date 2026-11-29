import { randomUUID } from "node:crypto";
import { appendFileSync } from "node:fs";
import { join } from "node:path";
import {
  ArmRecoveryEndedError,
  createRecordingClient,
  createRobotTools,
  createStationConnection,
  filterSequenceActions,
  LeaseLostError,
  type RobotToolCall,
  type RobotToolResult,
  StationConnectionError,
  StationHttpError,
  StationTimeoutError,
} from "hebbian-rua";
import {
  type RunEnvironment,
  reportEvent,
} from "../../examples/typescript/agent/src/environment.js";
import {
  createAgentToolResult,
  runToolBatch,
} from "../../examples/typescript/agent/src/execution.js";
import {
  observe,
  type RevisedObservation,
  reuseBatchObservation,
} from "../../examples/typescript/agent/src/observation.js";
import { isProviderError } from "../../examples/typescript/agent/src/providers/errors.js";
import { GeminiConversation } from "../../examples/typescript/agent/src/providers/gemini.js";
import type {
  ConversationSettings,
  ModelRefusal,
  ModelTurn,
  ReasoningEffort,
} from "../../examples/typescript/agent/src/providers/types.js";
import {
  AGENT_TOOLS,
  systemPrompt,
  TaskMemory,
} from "../../examples/typescript/agent/src/tools.js";
import {
  KIND_ATTRIBUTE,
  withStationTrace,
} from "../../examples/typescript/agent/src/tracing.js";
import { RunUsage } from "../../examples/typescript/agent/src/usage.js";
import {
  BackgroundGeminiClient,
  inferTargetConceptFast,
} from "./background-gemini.js";
import { fitAffineTransform } from "./calibration.js";
import { MemoryDb, normalizeTaskText } from "./db.js";
import { createRunLogger } from "./logger.js";
import {
  formatCameraContextSection,
  formatMemoryPromptSection,
  formatTurnUpdateSection,
} from "./prompt.js";
import { buildMemoryBrief, buildPerTurnUpdate } from "./router.js";
import { MetaSam31Client } from "./sam31.js";
import type {
  ActionStepSummary,
  EpisodeRecord,
  LatencyRunConfig,
  LatencyRunMetrics,
  MemoryBrief,
  SamDetection,
  ScenarioKind,
} from "./types.js";

const MAX_LEASE_LABEL_CHARS = 200;

export interface LatencyRunResult {
  metrics: LatencyRunMetrics;
  brief: MemoryBrief | null;
  episode: EpisodeRecord;
  /** Resolves once the async post-run background Gemini memory writer finishes. */
  backgroundLearningDone: Promise<void>;
}

export interface RunLatencyAgentOptions {
  signal?: AbortSignal;
  print?: (line: string) => void;
  db?: MemoryDb;
}

/**
 * Runs a Gemini-driven robot episode with optional SAM 3.1 + SQLite Memory DB
 * pre-run routing, adaptive reasoning effort (with mid-run escalation on failures),
 * fine-grained latency telemetry, and async background memory distillation.
 */
export async function runLatencyOptimizedAgent(
  config: LatencyRunConfig,
  options: RunLatencyAgentOptions = {},
): Promise<LatencyRunResult> {
  const runStartedAt = performance.now();
  const runId = randomUUID();
  const print = options.print ?? ((line: string) => console.log(line));
  const ownsDb = options.db === undefined;
  const db = options.db ?? new MemoryDb(config.memoryDir);
  const logger = createRunLogger(db.directory, runId, print);

  const cameras = uniqueCameraList([
    config.overheadCamera,
    ...config.extraCameras,
  ]);
  const connection = createStationConnection(config.stationUrl, "agent");
  connection.start();

  const samClient =
    config.memoryMode === "auto" && config.useSam && config.metaApiKey
      ? new MetaSam31Client({
          apiKey: config.metaApiKey,
          baseUrl: config.metaBaseUrl,
        })
      : null;

  const backgroundGemini = new BackgroundGeminiClient({
    apiKey: config.geminiApiKey,
    model: config.backgroundModel,
    fast: config.inferenceMode === "fast",
  });

  // Keep full raw tool lines in `.agent-memory/logs/<runId>.log`
  // without dumping giant raw JSON blobs to stdout.
  const captureRawToolLine = (line: string): void => {
    logger.rawOnly(line);
  };

  let leaseLost = false;
  const stopLeaseListener = connection.onLeaseLost(() => {
    leaseLost = true;
  });

  const state = await connection.state();
  const arm = config.arm ?? resolveSoleArm(state.arms);
  const rigFingerprint = db.computeRigFingerprint({
    profile: state.robot ?? "so101",
    arm,
    overheadCamera: config.overheadCamera,
  });

  const lease = await connection.acquireLease(
    config.task.slice(0, MAX_LEASE_LABEL_CHARS),
    {
      requiredCameras: cameras,
      onInterruption: "wait_for_approval",
    },
  );

  const robot = createRobotTools({
    connection,
    lease,
    arm,
    cameras,
    optionalCameras: config.optionalCameras,
    ...(options.signal === undefined ? {} : { signal: options.signal }),
  }).mapTools(filterSequenceActions((action) => action !== "joints"));

  let cancellationStop: Promise<void> | undefined;
  const stopOnAbort = (): void => {
    cancellationStop = lease
      .stopArm(arm)
      .catch(() => undefined)
      .finally(() => lease.return());
  };
  options.signal?.addEventListener("abort", stopOnAbort, { once: true });
  if (options.signal?.aborted) stopOnAbort();

  const usage = new RunUsage(runId);
  const tracker: {
    brief: MemoryBrief | null;
    overheadKeyframePath: string | null;
    mainModelMs: number;
    robotMotionMs: number;
    initialReasoningEffort: ReasoningEffort;
    currentReasoningEffort: ReasoningEffort;
    escalated: boolean;
    outcomeKind: LatencyRunMetrics["outcome"];
    resultText: string;
    finalMemoryNotes: string[];
    executedSequences: ActionStepSummary[][];
    lastGraspPoseMm: [number, number, number] | null;
    lastGraspYawDegrees: number | null;
    lastGraspContactAngleDegrees: number | null;
    graspAttemptCount: number;
    lastKnownToolPoseMm: [number, number, number] | null;
    lastTurnHadGraspContact: boolean;
    lastSamDetection: SamDetection | null;
    extraSamMs: number;
    extraBgMs: number;
  } = {
    brief: null,
    overheadKeyframePath: null,
    mainModelMs: 0,
    robotMotionMs: 0,
    initialReasoningEffort: config.reasoningEffort,
    currentReasoningEffort: config.reasoningEffort,
    escalated: false,
    outcomeKind: "incomplete",
    resultText: "",
    finalMemoryNotes: [],
    executedSequences: [],
    lastGraspPoseMm: null,
    lastGraspYawDegrees: null,
    lastGraspContactAngleDegrees: null,
    graspAttemptCount: 0,
    lastKnownToolPoseMm: null,
    lastTurnHadGraspContact: false,
    lastSamDetection: null,
    extraSamMs: 0,
    extraBgMs: 0,
  };

  try {
    if (config.record) {
      const recording = createRecordingClient(config.stationUrl);
      await recording.ensure();
    }

    await withStationTrace(
      connection,
      "invoke_agent latency_reduction",
      {
        [KIND_ATTRIBUTE]: "run",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.provider.name": "gemini",
        "gen_ai.request.model": config.mainModel,
        "hebbian.arm": arm,
        "hebbian.task": config.task,
        "hebbian.memory_mode": config.memoryMode,
      },
      async (runSpan, withSpan, tracerProvider) => {
        const taskMemory = new TaskMemory(config.task);
        const environment: RunEnvironment = {
          connection,
          robot,
          lease,
          withSpan,
          tracerProvider,
          memory: taskMemory,
          arm,
          cameras,
          leaseLost: () => leaseLost,
          print: captureRawToolLine,
        };

        logger.info(
          `=== RUN ${runId.slice(0, 8)} | task="${config.task}" | arm=${arm} | cameras=[${cameras.join(", ")}] | main=${config.mainModel} | bg=${config.backgroundModel} | memory=${config.memoryMode} ===`,
        );
        logger.info(`[log] raw trace -> ${logger.rawLogPath}`);

        reportEvent(connection, {
          type: "run_started",
          task: config.task,
          arm,
          provider: "gemini",
          model: config.mainModel,
          cameras: cameras.join(","),
          optional_cameras:
            config.optionalCameras.length > 0
              ? config.optionalCameras.join(",")
              : null,
          speed_limit: null,
        });

        // 1. Capture initial observation (overhead + any extra cameras)
        logger.info("[observe] capturing initial camera frame(s)...");
        const first = await observe(
          environment,
          `Task: ${config.task}\nThe station's robot profile supplies the default and maximum joint speeds.`,
        );
        const overheadJpeg = first.observation.cameras[config.overheadCamera];
        const wristCameraName =
          config.extraCameras.find((c) => c !== config.overheadCamera) ?? null;
        const wristJpeg = wristCameraName
          ? first.observation.cameras[wristCameraName]
          : undefined;
        if (overheadJpeg) {
          tracker.overheadKeyframePath = db.saveKeyframe(
            runId,
            "overhead",
            overheadJpeg,
          );
        }

        // 2. Pre-run Memory Router (SAM 3.1 on overhead + SQLite + fast background Gemini on BOTH cameras)
        if (config.memoryMode === "auto") {
          const routed = await buildMemoryBrief({
            rigFingerprint,
            task: config.task,
            overheadCamera: config.overheadCamera,
            wristCamera: wristCameraName,
            overheadJpeg,
            ...(wristJpeg === undefined ? {} : { wristJpeg }),
            db,
            samClient,
            backgroundGemini,
            defaultReasoningEffort: config.reasoningEffort,
            adaptiveReasoning: config.adaptiveReasoning,
            ...(config.scenarioOverride === undefined
              ? {}
              : { scenarioOverride: config.scenarioOverride }),
            ...(options.signal === undefined ? {} : { signal: options.signal }),
            log: (line) => logger.info(line),
          });
          tracker.brief = routed;
          tracker.lastSamDetection = routed.currentDetections[0] ?? null;
          tracker.initialReasoningEffort = routed.recommendedReasoningEffort;
          tracker.currentReasoningEffort = routed.recommendedReasoningEffort;
          logger.info(
            `[memory] scenario=${routed.scenario} | reasoning=${tracker.currentReasoningEffort} | lookup=${routed.timings.totalLookupMs}ms (sam=${routed.timings.samMs}ms, bg=${routed.timings.backgroundModelMs}ms)`,
          );
          if (routed.deltaFromMatched?.estimatedTargetWorldXyMm) {
            const [ex, ey] = routed.deltaFromMatched.estimatedTargetWorldXyMm;
            logger.info(
              `[memory] estimated target XY -> [${ex}, ${ey}] mm`,
            );
          }
        } else {
          logger.info(
            `[memory] mode=off (baseline cold run, reasoning=${tracker.currentReasoningEffort})`,
          );
        }

        // 3. Build static system prompt (explicit camera layout + Memory Brief; cache-stable across turns)
        const basePrompt = systemPrompt(JSON.stringify(await robot.context()));
        const cameraContext = formatCameraContextSection(
          config.overheadCamera,
          config.extraCameras,
        );
        const fullSystemPrompt = tracker.brief
          ? `${basePrompt}\n${cameraContext}\n${formatMemoryPromptSection(tracker.brief)}`
          : `${basePrompt}\n${cameraContext}`;

        const settings: ConversationSettings = {
          tracerProvider,
          model: config.mainModel,
          systemPrompt: fullSystemPrompt,
          tools: [
            ...robot.tools.map((tool) => ({
              name: tool.name,
              description: tool.description,
              parametersSchema: tool.parameters as Record<string, unknown>,
            })),
            ...AGENT_TOOLS,
          ],
          firstObservation: first.observation,
          reasoningEffort: tracker.currentReasoningEffort,
          inferenceMode: config.inferenceMode,
          apiKey: config.geminiApiKey,
        };

        const conversation = new GeminiConversation(settings);

        // 4. Main Gemini turn loop with latency tracking + automatic escalation on failure
        let lastObservation: RevisedObservation = first;
        let modelTurns = 0;

        try {
          while (
            config.maxModelTurns === undefined ||
            modelTurns < config.maxModelTurns
          ) {
            if (options.signal?.aborted) {
              tracker.outcomeKind = "stopped";
              tracker.resultText = "Run cancelled; the arm was stopped";
              break;
            }
            if (leaseLost) {
              tracker.outcomeKind = "incomplete";
              tracker.resultText = "The lease was lost";
              break;
            }

            const stateBeforeTurn = await connection.state();
            const faultedArms = stateBeforeTurn.arms.filter(
              (snapshot) => snapshot.mode === "faulted",
            );
            if (faultedArms.length > 0) {
              tracker.outcomeKind = "incomplete";
              tracker.resultText = `Arm fault; loop stopped: ${faultedArms.map((s) => `${s.arm}: ${s.fault}`).join("; ")}`;
              break;
            }

            modelTurns += 1;
            // Ensure GeminiConversation picks up escalated reasoning effort if triggered
            settings.reasoningEffort = tracker.currentReasoningEffort;
            logger.turnStart(
              modelTurns,
              tracker.currentReasoningEffort,
              performance.now() - runStartedAt,
            );

            const turnStart = performance.now();
            const turn = await awaitModelTurn(conversation, options.signal);
            const turnElapsed = performance.now() - turnStart;
            tracker.mainModelMs += turnElapsed;

            if (turn.usage) {
              usage.turns.push(turn.usage);
            }

            if (turn.kind === "refusal") {
              logger.info(
                `[Turn ${modelTurns} | ${(turnElapsed / 1000).toFixed(1)}s] model declined the task`,
              );
              tracker.outcomeKind = "incomplete";
              tracker.resultText = "The Gemini model declined the task";
              break;
            }

            logger.turnResponse(
              modelTurns,
              turnElapsed,
              tracker.currentReasoningEffort,
              turn.reasoningSummaries,
              turn.toolCalls,
            );

            if (turn.toolCalls.length === 0) {
              lastObservation = await observe(
                environment,
                "Call a tool: action_sequence, preview_pose, update_plan, observe, stop or finish.",
              );
              conversation.addObservation(lastObservation.observation);
              continue;
            }

            const stateAfterTurn = await connection.state();
            const armState = stateAfterTurn.arms.find(
              (snapshot) => snapshot.arm === arm,
            );
            if (
              armState?.mode === "disconnected" ||
              armState?.mode === "reconnected" ||
              (armState !== undefined &&
                armState.revision !== lastObservation.revisions[arm])
            ) {
              const staleResults = turn.toolCalls.map((call) =>
                createAgentToolResult(
                  call,
                  "The arm was interrupted before this command ran. Re-evaluate from the fresh observation.",
                  "error",
                ),
              );
              lastObservation = await observe(
                environment,
                "Observation after an interruption.",
              );
              conversation.addToolResults(
                staleResults,
                lastObservation.observation,
              );
              continue;
            }

            const toolStart = performance.now();
            let batchOutcome: Awaited<ReturnType<typeof runToolBatch>>;
            try {
              batchOutcome = await runToolBatch(
                environment,
                turn.toolCalls,
                lastObservation.revisions,
              );
            } catch (error) {
              if (
                !(
                  error instanceof StationConnectionError ||
                  error instanceof StationHttpError ||
                  error instanceof StationTimeoutError
                )
              ) {
                throw error;
              }
              for (const snap of (await connection.state()).arms) {
                await lease.stopArm(snap.arm);
              }
              tracker.outcomeKind = "incomplete";
              tracker.resultText = `Station communication error: ${error.message}`;
              break;
            }
            const toolElapsed = performance.now() - toolStart;
            logger.toolBatchSummary(batchOutcome.results, toolElapsed);

            if (
              turn.toolCalls.some(
                (call) =>
                  call.name === "action_sequence" || call.name === "stop",
              )
            ) {
              tracker.robotMotionMs += toolElapsed;
            }

            // Capture executed sequences + grasp signature for Memory DB (including standalone close turns)
            tracker.lastTurnHadGraspContact = false;
            recordExecutedMotionMetadata(
              turn.toolCalls,
              batchOutcome.results,
              tracker.executedSequences,
              tracker.lastKnownToolPoseMm,
              (pose) => {
                tracker.lastKnownToolPoseMm = pose;
              },
              (grasp) => {
                tracker.graspAttemptCount += 1;
                if (grasp.contactDetected) {
                  tracker.lastTurnHadGraspContact = true;
                  tracker.lastGraspPoseMm = grasp.poseMm;
                  tracker.lastGraspYawDegrees = grasp.yawDegrees;
                  tracker.lastGraspContactAngleDegrees =
                    grasp.measuredAngleDegrees;
                }
              },
            );

            // Auto-escalate reasoning effort to HIGH if a memory-guided step hits an anomaly
            // or a grasp close command closed on empty air (opening < 0.09).
            if (
              config.adaptiveReasoning &&
              tracker.currentReasoningEffort !== "high" &&
              shouldEscalateReasoning(turn.toolCalls, batchOutcome.results)
            ) {
              tracker.currentReasoningEffort = "high";
              tracker.escalated = true;
              logger.info(
                `[memory] anomaly/missed-grasp detected on turn ${modelTurns} -> escalating reasoning effort to HIGH`,
              );
            }

            const halted = batchOutcome.results.find((r) => r.halt);
            if (halted) {
              tracker.outcomeKind = "incomplete";
              tracker.resultText = `Arm fault; loop stopped: ${halted.text}`;
              break;
            }

            if (batchOutcome.kind === "finished") {
              tracker.outcomeKind = "completed";
              tracker.resultText = batchOutcome.reason;
              break;
            }

            const interrupted = batchOutcome.results.some((r) => r.interrupted);
            if (batchOutcome.kind === "observe" || interrupted) {
              const { captured, results } = interrupted
                ? { captured: undefined, results: batchOutcome.results }
                : reuseBatchObservation(batchOutcome.results);
              // Give USB / RealSense camera pipeline ~450ms to flush after arm motion
              // so Main Gemini never receives a stale mid-motion frame and wastes a turn calling observe().
              const movedArm = turn.toolCalls.some(
                (call) => call.name === "action_sequence",
              );
              if (movedArm && !captured && !options.signal?.aborted) {
                await new Promise((r) => setTimeout(r, 450));
              }
              lastObservation = await observe(
                environment,
                "Observation after the tools ran.",
                captured,
              );

              // Live per-turn SAM 3.1 + Background Gemini update after every arm motion turn
              // (skipped during a cold fresh-memory run so Test 1 stays a true cold baseline).
              const isColdRun = tracker.brief?.scenario === "cold";
              if (
                config.memoryMode === "auto" &&
                config.livePerTurnUpdates &&
                !isColdRun &&
                movedArm
              ) {
                const freshOverhead =
                  lastObservation.observation.cameras[config.overheadCamera];
                const freshWrist = wristCameraName
                  ? lastObservation.observation.cameras[wristCameraName]
                  : undefined;
                const lastActionResult = results
                  .filter((r) => r.call.name === "action_sequence")
                  .map((r) => r.text.slice(0, 600))
                  .join(" | ");
                const armPoseLine =
                  lastObservation.observation.text
                    .split("\n")
                    .find(
                      (line) =>
                        line.includes("position") || line.includes("tool"),
                    ) ?? lastObservation.observation.text.slice(0, 300);

                const liveUpdate = await buildPerTurnUpdate({
                  turnNumber: modelTurns,
                  task: config.task,
                  targetConcept:
                    tracker.brief?.targetConcept ??
                    inferTargetConceptFast(config.task),
                  overheadCamera: config.overheadCamera,
                  wristCamera: wristCameraName,
                  currentOverheadJpeg: freshOverhead,
                  ...(freshWrist === undefined
                    ? {}
                    : { currentWristJpeg: freshWrist }),
                  previousSamDetection: tracker.lastSamDetection,
                  calibration: tracker.brief?.calibration ?? null,
                  rigFacts: tracker.brief?.rigFacts ?? [],
                  lastActionSummary: lastActionResult,
                  lastTurnHadGraspContact: tracker.lastTurnHadGraspContact,
                  armPoseText: armPoseLine,
                  samClient,
                  backgroundGemini,
                  ...(options.signal === undefined
                    ? {}
                    : { signal: options.signal }),
                  log: (line) => logger.info(line),
                });

                if (liveUpdate) {
                  tracker.extraSamMs += liveUpdate.timings.samMs;
                  tracker.extraBgMs += liveUpdate.timings.backgroundModelMs;
                  if (liveUpdate.samDetections[0]) {
                    tracker.lastSamDetection = liveUpdate.samDetections[0];
                  }
                  lastObservation = {
                    ...lastObservation,
                    observation: {
                      ...lastObservation.observation,
                      text: `${lastObservation.observation.text}\n${formatTurnUpdateSection(liveUpdate)}`,
                    },
                  };
                  if (config.adaptiveReasoning) {
                    if (
                      liveUpdate.sceneState === "object_lifted" &&
                      tracker.lastTurnHadGraspContact
                    ) {
                      tracker.currentReasoningEffort = "low";
                    } else if (
                      (liveUpdate.sceneState === "anomaly" ||
                        liveUpdate.sceneState === "scene_changed" ||
                        liveUpdate.memoryContradiction !== null) &&
                      tracker.currentReasoningEffort !== "high"
                    ) {
                      tracker.currentReasoningEffort = "high";
                      tracker.escalated = true;
                      logger.info(
                        `[memory] scene change/contradiction flagged on turn ${modelTurns} -> reasoning=HIGH`,
                      );
                    }
                  }
                }
              }

              conversation.addToolResults(results, lastObservation.observation);
            } else {
              conversation.addToolResults(batchOutcome.results);
            }
          }

          if (
            tracker.outcomeKind === "incomplete" &&
            !tracker.resultText &&
            config.maxModelTurns !== undefined
          ) {
            tracker.resultText = `No task outcome after ${modelTurns} model turns`;
          }
        } catch (error) {
          if (options.signal?.aborted) {
            tracker.outcomeKind = "stopped";
            tracker.resultText = "Run cancelled; the arm was stopped";
          } else if (error instanceof ArmRecoveryEndedError) {
            tracker.outcomeKind = "incomplete";
            tracker.resultText = error.message;
          } else if (error instanceof LeaseLostError) {
            tracker.outcomeKind = "incomplete";
            tracker.resultText = "The lease was lost";
          } else if (isProviderError(error)) {
            await lease.stopArm(arm).catch(() => undefined);
            tracker.outcomeKind = "incomplete";
            tracker.resultText = `Gemini provider error: ${error instanceof Error ? error.message : String(error)}`;
          } else {
            throw error;
          }
        }

        tracker.finalMemoryNotes = [...taskMemory.notes];
        runSpan.setAttribute("hebbian.result", tracker.resultText);

        const summary = usage.snapshot();
        reportEvent(connection, {
          type: "run_finished",
          result: tracker.resultText,
          usage: summary,
        });
      },
    );

    if (
      tracker.outcomeKind === "completed" ||
      tracker.outcomeKind === "incomplete"
    ) {
      await lease.stopRecording().catch(() => undefined);
    }
  } finally {
    options.signal?.removeEventListener("abort", stopOnAbort);
    await cancellationStop;
    robot.close();
    stopLeaseListener();
    await lease.return().catch(() => undefined);
    connection.close();
  }

  const totalWallMs = Math.round(performance.now() - runStartedAt);
  const usageSnap = usage.snapshot();
  const brief = tracker.brief;
  const detectedScenario: ScenarioKind = brief ? brief.scenario : "cold";
  const samMs = (brief?.timings.samMs ?? 0) + tracker.extraSamMs;
  const backgroundModelMs =
    (brief?.timings.backgroundModelMs ?? 0) + tracker.extraBgMs;
  const memoryLookupMs = brief?.timings.totalLookupMs ?? 0;

  const cleanAnchor =
    tracker.outcomeKind === "completed" &&
    tracker.graspAttemptCount === 1 &&
    tracker.lastGraspPoseMm !== null;

  const winningSequence = tracker.executedSequences.flat().slice(-8);
  const episode: EpisodeRecord = {
    id: runId,
    rigFingerprint,
    task: config.task,
    normalizedTask: normalizeTaskText(config.task),
    targetConcept:
      brief?.targetConcept ?? inferTargetConceptFast(config.task),
    outcome: tracker.outcomeKind,
    overheadCamera: config.overheadCamera,
    keyframePath: tracker.overheadKeyframePath,
    samDetections: brief?.currentDetections ?? [],
    graspPoseMm: tracker.lastGraspPoseMm,
    graspYawDegrees: tracker.lastGraspYawDegrees,
    graspGripperOpening: null,
    graspContactAngleDegrees: tracker.lastGraspContactAngleDegrees,
    cleanAnchor,
    winningSequence,
    lessons: [],
    notes: tracker.finalMemoryNotes,
    turns: usageSnap.turns,
    totalWallMs,
    mainModelMs: Math.round(tracker.mainModelMs),
    robotMotionMs: Math.round(tracker.robotMotionMs),
    samMs,
    backgroundModelMs,
    memoryMode: config.memoryMode,
    detectedScenario,
    reasoningEffortUsed: tracker.escalated
      ? `${tracker.initialReasoningEffort}->${tracker.currentReasoningEffort}`
      : tracker.currentReasoningEffort,
    escalated: tracker.escalated,
    inputTokens: usageSnap.input_tokens,
    cachedInputTokens: usageSnap.cached_input_tokens,
    outputTokens: usageSnap.output_tokens,
    reasoningTokens: usageSnap.reasoning_tokens,
    createdAt: Date.now(),
  };

  // Persist episode + benchmark line immediately (fast synchronous SQLite write)
  db.saveEpisode(episode);

  // Opportunistic self-calibration: ONLY add a calibration point if grasped on the 1st attempt
  // (never pair a Turn-0 overhead SAM pixel with a post-nudge grasp coordinate!).
  if (cleanAnchor && tracker.lastGraspPoseMm !== null && episode.samDetections[0]) {
    const det = episode.samDetections[0];
    db.addCalibrationPoint(rigFingerprint, {
      u: det.centroidNorm[0],
      v: det.centroidNorm[1],
      xMm: tracker.lastGraspPoseMm[0],
      yMm: tracker.lastGraspPoseMm[1],
      zMm: tracker.lastGraspPoseMm[2],
      source: "grasp_episode",
      createdAt: Date.now(),
    });
    const refit = fitAffineTransform(
      db.getCalibrationPoints(rigFingerprint),
      Date.now(),
      "tcp_grasp",
    );
    if (refit) {
      db.saveCalibration(rigFingerprint, refit);
      logger.info(
        `[memory:calibration] auto-updated overhead transform (${refit.sampleCount} pts, RMSE=${refit.rmseMm} mm)`,
      );
    }
  }

  const metrics: LatencyRunMetrics = {
    runId,
    task: config.task,
    memoryMode: config.memoryMode,
    detectedScenario,
    matchedEpisodeId: brief?.matchedEpisode?.id ?? null,
    initialReasoningEffort: tracker.initialReasoningEffort,
    finalReasoningEffort: tracker.currentReasoningEffort,
    escalated: tracker.escalated,
    outcome: tracker.outcomeKind,
    turns: usageSnap.turns,
    samMs,
    backgroundModelMs,
    memoryLookupMs,
    mainModelMs: Math.round(tracker.mainModelMs),
    robotMotionMs: Math.round(tracker.robotMotionMs),
    totalWallMs,
    inputTokens: usageSnap.input_tokens,
    cachedInputTokens: usageSnap.cached_input_tokens,
    outputTokens: usageSnap.output_tokens,
    reasoningTokens: usageSnap.reasoning_tokens,
    result: tracker.resultText,
  };

  appendFileSync(
    join(db.directory, "benchmarks.jsonl"),
    `${JSON.stringify({ timestamp: Date.now(), ...metrics })}\n`,
  );

  // 5. Async Background Memory Writer (runs off the critical path — 0ms added to totalWallMs!)
  // Skip distillation if the run was stopped before doing real work (< 2 turns).
  const shouldDistill =
    config.learn &&
    !(tracker.outcomeKind === "stopped" && usageSnap.turns < 2);
  const distillTimeoutMs = tracker.outcomeKind === "stopped" ? 12_000 : 35_000;

  const backgroundLearningDone = shouldDistill
    ? backgroundGemini
        .distillRunToMemory({
          rigFingerprint,
          episode,
          cleanTurnSummaries: logger.getSummaries(),
          existingFacts: db.getRigFacts(rigFingerprint, 0),
          existingPlaybook: db.findBestPlaybook(
            rigFingerprint,
            config.task,
            episode.targetConcept,
          ),
          db,
          signal: AbortSignal.timeout(distillTimeoutMs),
        })
        .then((distilled) => {
          if (distilled) {
            episode.lessons = distilled.lessons;
            episode.targetConcept = distilled.targetConcept;
            db.saveEpisode(episode);
            logger.info(
              `[memory:bg-writer] distilled ${distilled.rigFacts.length} rig fact(s), ${distilled.lessons.length} lesson(s)${distilled.playbook ? `, playbook="${distilled.playbook.id}"` : ""}`,
            );
          }
        })
        .catch((error: unknown) => {
          logger.info(
            `[memory:bg-writer] skipped (${error instanceof Error ? error.message : String(error)})`,
          );
        })
        .finally(() => {
          if (ownsDb) db.close();
        })
    : Promise.resolve().finally(() => {
        if (ownsDb) db.close();
      });

  return { metrics, brief, episode, backgroundLearningDone };
}

async function awaitModelTurn(
  conversation: GeminiConversation,
  signal: AbortSignal | undefined,
): Promise<ModelTurn | ModelRefusal> {
  if (!signal) return conversation.nextTurn();
  if (signal.aborted) throw new Error("The run was cancelled");
  return conversation.nextTurn(signal);
}

function resolveSoleArm(arms: readonly { arm: string }[]): string {
  const [sole, ...rest] = arms;
  if (!sole) throw new Error("The station reports no arms");
  if (rest.length > 0) {
    throw new Error(
      `Multiple arms reported (${arms.map((a) => a.arm).join(", ")}); specify --arm`,
    );
  }
  return sole.arm;
}

function uniqueCameraList(names: readonly string[]): string[] {
  const out: string[] = [];
  for (const name of names) {
    const trimmed = name.trim();
    if (trimmed && !out.includes(trimmed)) out.push(trimmed);
  }
  return out;
}

interface ParsedGripperOutcome {
  kind: string | null;
  measuredAngleDegrees: number | null;
}

function parseSetGripperOutcomes(resultText: string): ParsedGripperOutcome[] {
  const outcomes: ParsedGripperOutcome[] = [];
  try {
    const parsed = JSON.parse(resultText) as {
      steps?: Array<
        Array<{
          record?: {
            label?: string;
            completion?: {
              gripper?: { kind?: string; measured_angle_degrees?: number };
            };
          };
        }>
      >;
    };
    for (const grp of parsed.steps ?? []) {
      for (const item of grp) {
        const rec = item.record;
        if (rec?.label === "set_gripper") {
          const g = rec.completion?.gripper;
          outcomes.push({
            kind: typeof g?.kind === "string" ? g.kind : null,
            measuredAngleDegrees:
              typeof g?.measured_angle_degrees === "number"
                ? g.measured_angle_degrees
                : null,
          });
        }
      }
    }
  } catch {
    // non-JSON result
  }
  return outcomes;
}

function shouldEscalateReasoning(
  calls: readonly RobotToolCall[],
  results: readonly RobotToolResult[],
): boolean {
  const resultsById = new Map(results.map((r) => [r.call.id, r]));

  for (const r of results) {
    if (r.isError || r.interrupted || r.halt) return true;
    const text = r.text;
    if (
      text.includes('"pose_limited"') ||
      text.includes('"rejected"') ||
      text.includes('"unreachable"') ||
      text.includes('"invalid_target"')
    ) {
      return true;
    }
  }

  // Detect missed grasp from real station `set_gripper` completion record:
  // when a close step (gripper_opening <= 0.15) finishes with kind="reached" and
  // measured_angle_degrees < 5° (e.g. -6.9°), the jaws closed on empty air.
  for (const call of calls) {
    if (call.name !== "action_sequence") continue;
    const args = call.arguments as Record<string, unknown> | null;
    const rawSteps = args?.["steps"];
    if (!Array.isArray(rawSteps)) continue;
    const commandedGraspClose = rawSteps.some(
      (s) =>
        typeof s === "object" &&
        s !== null &&
        typeof (s as Record<string, unknown>)["gripper_opening"] === "number" &&
        ((s as Record<string, unknown>)["gripper_opening"] as number) <= 0.15,
    );
    if (!commandedGraspClose) continue;
    const resultText = resultsById.get(call.id)?.text ?? "";
    const gripperOutcomes = parseSetGripperOutcomes(resultText);
    for (const g of gripperOutcomes) {
      if (
        g.kind === "reached" &&
        g.measuredAngleDegrees !== null &&
        g.measuredAngleDegrees < 5
      ) {
        return true;
      }
    }
  }

  return false;
}

function recordExecutedMotionMetadata(
  calls: readonly RobotToolCall[],
  results: readonly RobotToolResult[],
  executedSequences: ActionStepSummary[][],
  fallbackToolPoseMm: [number, number, number] | null,
  onPoseUpdated: (poseMm: [number, number, number]) => void,
  onGraspAttempt: (grasp: {
    poseMm: [number, number, number];
    yawDegrees: number | null;
    contactDetected: boolean;
    measuredAngleDegrees: number | null;
  }) => void,
): void {
  const resultsById = new Map(results.map((r) => [r.call.id, r]));

  for (const call of calls) {
    if (call.name !== "action_sequence") continue;
    const args = call.arguments as Record<string, unknown> | null;
    const rawSteps = args?.["steps"];
    if (!Array.isArray(rawSteps)) continue;

    const resultText = resultsById.get(call.id)?.text ?? "";
    const gripperOutcomes = parseSetGripperOutcomes(resultText);
    let gripperStepIndex = 0;

    const summarized: ActionStepSummary[] = [];
    let lastPoseInSeq: [number, number, number] | null = fallbackToolPoseMm;
    let lastYawInSeq: number | null = null;

    for (const rawStep of rawSteps) {
      if (typeof rawStep !== "object" || rawStep === null) continue;
      const step = rawStep as Record<string, unknown>;
      const goal = step["goal"] as Record<string, unknown> | undefined;
      const pos = goal?.["position_mm"];
      const orient = goal?.["orientation"] as Record<string, unknown> | undefined;

      const summary: ActionStepSummary = {};
      if (Array.isArray(pos) && pos.length === 3) {
        const [px, py, pz] = pos;
        if (
          typeof px === "number" &&
          typeof py === "number" &&
          typeof pz === "number"
        ) {
          const tuple: [number, number, number] = [px, py, pz];
          summary.positionMm = tuple;
          lastPoseInSeq = tuple;
          onPoseUpdated(tuple);
        }
      }
      if (typeof orient?.["approach"] === "string") {
        summary.approach = orient["approach"];
      }
      if (typeof orient?.["jaw_yaw_degrees"] === "number") {
        summary.jawYawDegrees = orient["jaw_yaw_degrees"];
        lastYawInSeq = orient["jaw_yaw_degrees"];
      }
      if (typeof step["gripper_opening"] === "number") {
        summary.gripperOpening = step["gripper_opening"];
        const gripOutcome = gripperOutcomes[gripperStepIndex];
        gripperStepIndex += 1;

        // Detect a grasp close step (gripper_opening <= 0.25)
        if (step["gripper_opening"] <= 0.25 && lastPoseInSeq) {
          const contactDetected =
            gripOutcome?.kind === "stopped_short" ||
            (gripOutcome?.measuredAngleDegrees !== null &&
              gripOutcome?.measuredAngleDegrees !== undefined &&
              gripOutcome.measuredAngleDegrees >= 5);
          onGraspAttempt({
            poseMm: lastPoseInSeq,
            yawDegrees: lastYawInSeq,
            contactDetected,
            measuredAngleDegrees: gripOutcome?.measuredAngleDegrees ?? null,
          });
        }
      }
      if (typeof step["max_joint_speed_degrees_per_second"] === "number") {
        summary.maxJointSpeedDegreesPerSecond =
          step["max_joint_speed_degrees_per_second"];
      }
      summarized.push(summary);
    }

    if (summarized.length > 0) {
      executedSequences.push(summarized);
    }
  }
}
