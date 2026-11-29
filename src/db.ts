import { createHash } from "node:crypto";
import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  type AffineTransform,
  affineTransformSchema,
  type CalibrationPoint,
  calibrationPointSchema,
  type EpisodeRecord,
  episodeRecordSchema,
  type Playbook,
  playbookSchema,
  type RigFact,
  rigFactSchema,
} from "./types.js";

export interface RigFingerprintInput {
  profile: string;
  arm: string;
  overheadCamera: string;
}

export function normalizeTaskText(task: string): string {
  return task
    .toLowerCase()
    .replace(/[^a-z0-9\s]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * SQLite Memory DB powered by Node's built-in `node:sqlite`.
 * Persists rig facts, overhead pixel->robot calibration, episodes + keyframes, and playbooks.
 */
export class MemoryDb {
  readonly directory: string;
  readonly dbPath: string;
  readonly framesDir: string;
  private readonly sql: DatabaseSync;

  constructor(directory: string) {
    this.directory = directory;
    this.dbPath = join(directory, "memory.db");
    this.framesDir = join(directory, "frames");
    mkdirSync(this.framesDir, { recursive: true });

    this.sql = new DatabaseSync(this.dbPath);
    this.sql.exec("PRAGMA journal_mode = WAL;");
    this.sql.exec("PRAGMA synchronous = NORMAL;");
    this.migrate();
  }

  close(): void {
    this.sql.close();
  }

  computeRigFingerprint(input: RigFingerprintInput): string {
    const raw = `${input.profile}|${input.arm}|${input.overheadCamera}`;
    return createHash("sha256").update(raw).digest("hex").slice(0, 16);
  }

  private migrate(): void {
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS rig_facts (
        id TEXT PRIMARY KEY,
        rig_fingerprint TEXT NOT NULL,
        category TEXT NOT NULL,
        summary TEXT NOT NULL,
        data_json TEXT NOT NULL,
        confidence REAL NOT NULL,
        confirm_count INTEGER NOT NULL DEFAULT 1,
        contradict_count INTEGER NOT NULL DEFAULT 0,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_rig_facts_fp ON rig_facts(rig_fingerprint);

      CREATE TABLE IF NOT EXISTS calibrations (
        rig_fingerprint TEXT PRIMARY KEY,
        transform_json TEXT NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS calibration_points (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rig_fingerprint TEXT NOT NULL,
        u REAL NOT NULL,
        v REAL NOT NULL,
        x_mm REAL NOT NULL,
        y_mm REAL NOT NULL,
        z_mm REAL NOT NULL,
        source TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_cal_points_fp ON calibration_points(rig_fingerprint);

      CREATE TABLE IF NOT EXISTS episodes (
        id TEXT PRIMARY KEY,
        rig_fingerprint TEXT NOT NULL,
        task TEXT NOT NULL,
        normalized_task TEXT NOT NULL,
        target_concept TEXT NOT NULL,
        outcome TEXT NOT NULL,
        overhead_camera TEXT NOT NULL,
        keyframe_path TEXT,
        payload_json TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_episodes_fp_created ON episodes(rig_fingerprint, created_at DESC);

      CREATE TABLE IF NOT EXISTS playbooks (
        id TEXT PRIMARY KEY,
        rig_fingerprint TEXT NOT NULL,
        task_pattern TEXT NOT NULL,
        target_concept TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_playbooks_fp ON playbooks(rig_fingerprint);
    `);
  }

  saveKeyframe(episodeId: string, label: string, jpeg: Uint8Array): string {
    const safeLabel = label.replace(/[^a-zA-Z0-9_-]+/g, "_");
    const filePath = join(this.framesDir, `${episodeId}-${safeLabel}.jpg`);
    writeFileSync(filePath, jpeg);
    return filePath;
  }

  // --- Rig Facts ---

  upsertRigFact(fact: RigFact): void {
    const validated = rigFactSchema.parse(fact);
    this.sql
      .prepare(
        `INSERT INTO rig_facts
          (id, rig_fingerprint, category, summary, data_json, confidence, confirm_count, contradict_count, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           category = excluded.category,
           summary = excluded.summary,
           data_json = excluded.data_json,
           confidence = excluded.confidence,
           confirm_count = excluded.confirm_count,
           contradict_count = excluded.contradict_count,
           updated_at = excluded.updated_at`,
      )
      .run(
        validated.id,
        validated.rigFingerprint,
        validated.category,
        validated.summary,
        JSON.stringify(validated.data),
        validated.confidence,
        validated.confirmCount,
        validated.contradictCount,
        validated.updatedAt,
      );
  }

  getRigFacts(rigFingerprint: string, minConfidence = 0.25): RigFact[] {
    const rows = this.sql
      .prepare(
        `SELECT id, rig_fingerprint, category, summary, data_json, confidence, confirm_count, contradict_count, updated_at
         FROM rig_facts
         WHERE rig_fingerprint = ? AND confidence >= ?
         ORDER BY confidence DESC, updated_at DESC`,
      )
      .all(rigFingerprint, minConfidence) as Array<Record<string, unknown>>;

    return rows.map((row) =>
      rigFactSchema.parse({
        id: row["id"],
        rigFingerprint: row["rig_fingerprint"],
        category: row["category"],
        summary: row["summary"],
        data: JSON.parse(String(row["data_json"])),
        confidence: row["confidence"],
        confirmCount: row["confirm_count"],
        contradictCount: row["contradict_count"],
        updatedAt: row["updated_at"],
      }),
    );
  }

  listAllRigFacts(): RigFact[] {
    const rows = this.sql
      .prepare(
        `SELECT id, rig_fingerprint, category, summary, data_json, confidence, confirm_count, contradict_count, updated_at
         FROM rig_facts
         ORDER BY updated_at DESC`,
      )
      .all() as Array<Record<string, unknown>>;

    return rows.map((row) =>
      rigFactSchema.parse({
        id: row["id"],
        rigFingerprint: row["rig_fingerprint"],
        category: row["category"],
        summary: row["summary"],
        data: JSON.parse(String(row["data_json"])),
        confidence: row["confidence"],
        confirmCount: row["confirm_count"],
        contradictCount: row["contradict_count"],
        updatedAt: row["updated_at"],
      }),
    );
  }

  contradictRigFact(id: string): void {
    this.sql
      .prepare(
        `UPDATE rig_facts
         SET contradict_count = contradict_count + 1,
             confidence = MAX(0.05, confidence * 0.6),
             updated_at = ?
         WHERE id = ?`,
      )
      .run(Date.now(), id);
  }

  // --- Overhead Pixel <-> World Calibration ---

  addCalibrationPoint(rigFingerprint: string, point: CalibrationPoint): void {
    const validated = calibrationPointSchema.parse(point);
    this.sql
      .prepare(
        `INSERT INTO calibration_points (rig_fingerprint, u, v, x_mm, y_mm, z_mm, source, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        rigFingerprint,
        validated.u,
        validated.v,
        validated.xMm,
        validated.yMm,
        validated.zMm,
        validated.source,
        validated.createdAt,
      );
  }

  getCalibrationPoints(rigFingerprint: string): CalibrationPoint[] {
    const rows = this.sql
      .prepare(
        `SELECT u, v, x_mm, y_mm, z_mm, source, created_at
         FROM calibration_points
         WHERE rig_fingerprint = ?
         ORDER BY created_at DESC
         LIMIT 50`,
      )
      .all(rigFingerprint) as Array<Record<string, unknown>>;

    return rows.map((row) =>
      calibrationPointSchema.parse({
        u: row["u"],
        v: row["v"],
        xMm: row["x_mm"],
        yMm: row["y_mm"],
        zMm: row["z_mm"],
        source: row["source"],
        createdAt: row["created_at"],
      }),
    );
  }

  saveCalibration(rigFingerprint: string, transform: AffineTransform): void {
    const validated = affineTransformSchema.parse(transform);
    this.sql
      .prepare(
        `INSERT INTO calibrations (rig_fingerprint, transform_json, updated_at)
         VALUES (?, ?, ?)
         ON CONFLICT(rig_fingerprint) DO UPDATE SET
           transform_json = excluded.transform_json,
           updated_at = excluded.updated_at`,
      )
      .run(rigFingerprint, JSON.stringify(validated), validated.updatedAt);
  }

  getCalibration(rigFingerprint: string): AffineTransform | null {
    const row = this.sql
      .prepare(
        `SELECT transform_json FROM calibrations WHERE rig_fingerprint = ?`,
      )
      .get(rigFingerprint) as Record<string, unknown> | undefined;
    if (!row) return null;
    return affineTransformSchema.parse(JSON.parse(String(row["transform_json"])));
  }

  clearCalibration(rigFingerprint?: string): void {
    if (rigFingerprint) {
      this.sql
        .prepare("DELETE FROM calibrations WHERE rig_fingerprint = ?")
        .run(rigFingerprint);
      this.sql
        .prepare("DELETE FROM calibration_points WHERE rig_fingerprint = ?")
        .run(rigFingerprint);
    } else {
      this.sql.exec("DELETE FROM calibrations; DELETE FROM calibration_points;");
    }
  }

  // --- Episodes ---

  saveEpisode(episode: EpisodeRecord): void {
    const validated = episodeRecordSchema.parse(episode);
    this.sql
      .prepare(
        `INSERT INTO episodes
          (id, rig_fingerprint, task, normalized_task, target_concept, outcome, overhead_camera, keyframe_path, payload_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           outcome = excluded.outcome,
           keyframe_path = excluded.keyframe_path,
           payload_json = excluded.payload_json`,
      )
      .run(
        validated.id,
        validated.rigFingerprint,
        validated.task,
        validated.normalizedTask,
        validated.targetConcept,
        validated.outcome,
        validated.overheadCamera,
        validated.keyframePath,
        JSON.stringify(validated),
        validated.createdAt,
      );
  }

  listEpisodes(options: {
    rigFingerprint?: string;
    outcome?: EpisodeRecord["outcome"];
    limit?: number;
  } = {}): EpisodeRecord[] {
    const clauses: string[] = [];
    const params: Array<string | number> = [];
    if (options.rigFingerprint) {
      clauses.push("rig_fingerprint = ?");
      params.push(options.rigFingerprint);
    }
    if (options.outcome) {
      clauses.push("outcome = ?");
      params.push(options.outcome);
    }
    const where = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
    const limit = options.limit ?? 50;
    params.push(limit);

    const rows = this.sql
      .prepare(
        `SELECT payload_json FROM episodes ${where} ORDER BY created_at DESC LIMIT ?`,
      )
      .all(...params) as Array<Record<string, unknown>>;

    return rows.map((row) =>
      episodeRecordSchema.parse(JSON.parse(String(row["payload_json"]))),
    );
  }

  /**
   * Finds the best prior completed episode for a task + rig using token overlap + recency.
   * Prefers episodes that have stored SAM 3.1 overhead detections and a winning sequence.
   */
  findBestMatchingEpisode(
    rigFingerprint: string,
    task: string,
    targetConcept?: string,
  ): EpisodeRecord | null {
    const candidates = this.listEpisodes({
      rigFingerprint,
      outcome: "completed",
      limit: 30,
    });
    if (candidates.length === 0) return null;

    const queryTokens = tokenize(
      `${task} ${targetConcept ?? ""}`.trim(),
    );
    let best: EpisodeRecord | null = null;
    let bestScore = -1;

    for (const ep of candidates) {
      const epTokens = tokenize(`${ep.task} ${ep.targetConcept}`);
      const overlap = tokenJaccard(queryTokens, epTokens);
      const hasSam = ep.samDetections.length > 0 ? 0.25 : 0;
      const hasGrasp = ep.graspPoseMm !== null ? 0.2 : 0;
      const hasSequence = ep.winningSequence.length > 0 ? 0.15 : 0;
      const score = overlap + hasSam + hasGrasp + hasSequence;
      if (score > bestScore) {
        bestScore = score;
        best = ep;
      }
    }

    return bestScore >= 0.25 ? best : null;
  }

  // --- Playbooks ---

  upsertPlaybook(playbook: Playbook): void {
    const validated = playbookSchema.parse(playbook);
    this.sql
      .prepare(
        `INSERT INTO playbooks
          (id, rig_fingerprint, task_pattern, target_concept, payload_json, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           task_pattern = excluded.task_pattern,
           target_concept = excluded.target_concept,
           payload_json = excluded.payload_json,
           updated_at = excluded.updated_at`,
      )
      .run(
        validated.id,
        validated.rigFingerprint,
        validated.taskPattern,
        validated.targetConcept,
        JSON.stringify(validated),
        validated.updatedAt,
      );
  }

  listPlaybooks(rigFingerprint?: string): Playbook[] {
    const rows = rigFingerprint
      ? (this.sql
          .prepare(
            `SELECT payload_json FROM playbooks WHERE rig_fingerprint = ? ORDER BY updated_at DESC`,
          )
          .all(rigFingerprint) as Array<Record<string, unknown>>)
      : (this.sql
          .prepare(`SELECT payload_json FROM playbooks ORDER BY updated_at DESC`)
          .all() as Array<Record<string, unknown>>);

    return rows.map((row) =>
      playbookSchema.parse(JSON.parse(String(row["payload_json"]))),
    );
  }

  findBestPlaybook(
    rigFingerprint: string,
    task: string,
    targetConcept?: string,
  ): Playbook | null {
    const playbooks = this.listPlaybooks(rigFingerprint);
    if (playbooks.length === 0) return null;

    const queryTokens = tokenize(`${task} ${targetConcept ?? ""}`);
    let best: Playbook | null = null;
    let bestScore = -1;

    for (const pb of playbooks) {
      const pbTokens = tokenize(`${pb.taskPattern} ${pb.targetConcept} ${pb.summary}`);
      const score = tokenJaccard(queryTokens, pbTokens);
      if (score > bestScore) {
        bestScore = score;
        best = pb;
      }
    }
    return bestScore >= 0.15 ? best : (playbooks[0] ?? null);
  }

  resetAll(): void {
    this.sql.exec(`
      DELETE FROM rig_facts;
      DELETE FROM calibrations;
      DELETE FROM calibration_points;
      DELETE FROM episodes;
      DELETE FROM playbooks;
    `);
    if (existsSync(this.framesDir)) {
      rmSync(this.framesDir, { recursive: true, force: true });
      mkdirSync(this.framesDir, { recursive: true });
    }
  }
}

function tokenize(text: string): Set<string> {
  const stopWords = new Set([
    "the",
    "a",
    "an",
    "that",
    "you",
    "see",
    "it",
    "to",
    "on",
    "in",
    "of",
    "and",
    "is",
    "for",
    "from",
    "with",
  ]);
  const tokens = normalizeTaskText(text)
    .split(" ")
    .filter((word) => word.length > 1 && !stopWords.has(word));
  return new Set(tokens);
}

function tokenJaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  for (const item of a) {
    if (b.has(item)) intersection += 1;
  }
  const union = a.size + b.size - intersection;
  return union === 0 ? 0 : intersection / union;
}
