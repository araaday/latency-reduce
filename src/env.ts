import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

export const DEFAULT_MAIN_MODEL = "gemini-4-neon";
export const DEFAULT_BACKGROUND_MODEL = "gemini-4-argon";
export const DEFAULT_META_BASE_URL = "https://api.meta.ai/v1";
export const DEFAULT_MEMORY_DIR = resolve(process.cwd(), ".agent-memory");
export const DEFAULT_OVERHEAD_CAMERA = "overhead";

/**
 * Loads `.env` from the current directory or repository root without overwriting
 * already-exported shell variables.
 */
export function loadProjectEnv(): void {
  const candidates = [
    join(process.env["INIT_CWD"] ?? process.cwd(), ".env"),
    join(process.cwd(), ".env"),
    resolve(process.cwd(), "..", ".env"),
  ];
  const seen = new Set<string>();
  for (const path of candidates) {
    if (seen.has(path) || !existsSync(path)) continue;
    seen.add(path);
    try {
      process.loadEnvFile(path);
    } catch {
      // Optional .env file
    }
  }
}

export function resolveGeminiApiKey(
  env: NodeJS.ProcessEnv = process.env,
): string {
  const key = env["GEMINI_API_KEY"]?.trim() || env["GOOGLE_API_KEY"]?.trim();
  if (!key) {
    throw new Error(
      "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment or .env",
    );
  }
  return key;
}

export function resolveMetaApiKey(
  env: NodeJS.ProcessEnv = process.env,
): string | undefined {
  const key =
    env["MODEL_API_KEY"]?.trim() ||
    env["MODEL_API"]?.trim() ||
    env["META_MODEL_API_KEY"]?.trim() ||
    env["META_API_KEY"]?.trim();
  return key || undefined;
}
