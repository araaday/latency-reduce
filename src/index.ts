export {
  BackgroundGeminiClient,
  inferTargetConceptFast,
} from "./background-gemini.js";
export {
  autoCalibrateOverhead,
  autoCalibrateWithBlock,
  fitAffineTransform,
  pixelDeltaToWorldMm,
  pixelToWorldMm,
} from "./calibration.js";
export { formatLatencyComparison } from "./compare.js";
export { MemoryDb, normalizeTaskText } from "./db.js";
export {
  DEFAULT_BACKGROUND_MODEL,
  DEFAULT_MAIN_MODEL,
  DEFAULT_MEMORY_DIR,
  DEFAULT_META_BASE_URL,
  DEFAULT_OVERHEAD_CAMERA,
  loadProjectEnv,
  resolveGeminiApiKey,
  resolveMetaApiKey,
} from "./env.js";
export { createRunLogger, type RunLogger } from "./logger.js";
export {
  type LatencyRunResult,
  type RunLatencyAgentOptions,
  runLatencyOptimizedAgent,
} from "./loop.js";
export {
  formatCameraContextSection,
  formatMemoryPromptSection,
  formatTurnUpdateSection,
} from "./prompt.js";
export {
  buildMemoryBrief,
  buildPerTurnUpdate,
  type PerTurnUpdateOptions,
  type RouteMemoryOptions,
} from "./router.js";
export { MetaSam31Client, parseSam31OutputText } from "./sam31.js";
export { seedMemoryFromAgentRun } from "./seed.js";
export * from "./types.js";
