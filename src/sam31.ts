import { DEFAULT_META_BASE_URL } from "./env.js";
import type {
  SamBox,
  SamDetection,
  SamMaskMeta,
  SamSegmentResult,
} from "./types.js";

export interface Sam31ClientOptions {
  apiKey: string;
  baseUrl?: string;
  model?: string;
  timeoutMs?: number;
}

export interface Sam31RequestOptions {
  prompt: string;
  jpeg: Uint8Array;
  minConfidence?: number;
  signal?: AbortSignal;
}

const BOX_TOKEN_REGEX = /<\|box;([^|]+)\|>/g;
const MASK_TOKEN_REGEX = /<\|mask;([^|]+)\|>/g;

/**
 * Parses the Meta Model API SAM 3.1 output_text token grammar for a single image:
 *   `<0f>0<|box;x1=..;y1=..;x2=..;y2=..;w=..;h=..;c=..|><|mask;x=0;y=0;c=..;data=H,W,!payload|>,1...`
 * Zero matches yields an empty string and returns an empty list.
 */
export function parseSam31OutputText(
  rawText: string,
  label: string,
  minConfidence = 0,
): SamDetection[] {
  const trimmed = rawText.trim();
  if (!trimmed) return [];

  const detections: SamDetection[] = [];
  for (const rawLine of trimmed.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;

    // Strip leading frame marker `<0f>` if present.
    const body = line.replace(/^<\d+f>/, "");
    if (!body) continue;

    // Each record is: `OBJECT_ID<|box;...|><|mask;...|>` separated by commas outside tokens.
    // Because mask base85 payloads may contain commas, match records sequentially by tokens.
    const boxes: Array<{ objectId: number; box: SamBox; endIndex: number }> =
      [];
    BOX_TOKEN_REGEX.lastIndex = 0;
    let boxMatch = BOX_TOKEN_REGEX.exec(body);
    while (boxMatch !== null) {
      const attrsRaw = boxMatch[1] ?? "";
      const prefix = body.slice(0, boxMatch.index);
      const idMatch = /(?:^|,)\s*(\d+)\s*$/.exec(prefix);
      const objectId = idMatch?.[1] ? Number.parseInt(idMatch[1], 10) : boxes.length;
      const box = parseBoxAttributes(objectId, attrsRaw);
      if (box) {
        boxes.push({
          objectId,
          box,
          endIndex: boxMatch.index + boxMatch[0].length,
        });
      }
      boxMatch = BOX_TOKEN_REGEX.exec(body);
    }

    const masks: Array<{ mask: SamMaskMeta; startIndex: number }> = [];
    MASK_TOKEN_REGEX.lastIndex = 0;
    let maskMatch = MASK_TOKEN_REGEX.exec(body);
    while (maskMatch !== null) {
      const attrsRaw = maskMatch[1] ?? "";
      const mask = parseMaskAttributes(masks.length, attrsRaw);
      if (mask) {
        masks.push({ mask, startIndex: maskMatch.index });
      }
      maskMatch = MASK_TOKEN_REGEX.exec(body);
    }

    for (let index = 0; index < boxes.length; index += 1) {
      const entry = boxes[index];
      if (!entry) continue;
      const { box, objectId } = entry;
      const maskEntry = masks[index];
      const confidence = box.confidence ?? maskEntry?.mask.confidence ?? null;
      if (confidence !== null && confidence < minConfidence) continue;

      const widthPx = Math.max(0, box.x2 - box.x1);
      const heightPx = Math.max(0, box.y2 - box.y1);
      const cxNorm = clamp01((box.x1 + box.x2) / 2 / box.frameWidth);
      const cyNorm = clamp01((box.y1 + box.y2) / 2 / box.frameHeight);
      const wNorm = clamp01(widthPx / box.frameWidth);
      const hNorm = clamp01(heightPx / box.frameHeight);

      detections.push({
        label,
        objectId,
        confidence,
        boxPx: { x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2 },
        frameSize: { width: box.frameWidth, height: box.frameHeight },
        centroidNorm: [round4(cxNorm), round4(cyNorm)],
        bboxNorm: [round4(cxNorm), round4(cyNorm), round4(wNorm), round4(hNorm)],
        areaRatio: round5(wNorm * hNorm),
        maskMeta: maskEntry ? { ...maskEntry.mask, objectId } : null,
      });
    }
  }

  detections.sort((a, b) => (b.confidence ?? 0.5) - (a.confidence ?? 0.5));
  return detections;
}

function parseBoxAttributes(objectId: number, raw: string): SamBox | null {
  const fields = new Map<string, string>();
  for (const part of raw.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    fields.set(part.slice(0, eq).trim(), part.slice(eq + 1).trim());
  }
  const x1 = Number(fields.get("x1"));
  const y1 = Number(fields.get("y1"));
  const x2 = Number(fields.get("x2"));
  const y2 = Number(fields.get("y2"));
  const frameWidth = Number(fields.get("w"));
  const frameHeight = Number(fields.get("h"));
  if (
    !Number.isFinite(x1) ||
    !Number.isFinite(y1) ||
    !Number.isFinite(x2) ||
    !Number.isFinite(y2) ||
    !Number.isFinite(frameWidth) ||
    !Number.isFinite(frameHeight) ||
    frameWidth <= 0 ||
    frameHeight <= 0
  ) {
    return null;
  }
  const confStr = fields.get("c");
  const conf = confStr !== undefined ? Number(confStr) : Number.NaN;
  return {
    objectId,
    x1,
    y1,
    x2,
    y2,
    frameWidth,
    frameHeight,
    confidence: Number.isFinite(conf) ? clamp01(conf) : null,
  };
}

function parseMaskAttributes(
  objectId: number,
  raw: string,
): SamMaskMeta | null {
  const dataMarker = ";data=";
  const dataIndex = raw.indexOf(dataMarker);
  if (dataIndex < 0) return null;

  const headerPart = raw.slice(0, dataIndex);
  const dataPart = raw.slice(dataIndex + dataMarker.length);

  let confidence: number | null = null;
  for (const part of headerPart.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    if (part.slice(0, eq).trim() === "c") {
      const value = Number(part.slice(eq + 1).trim());
      if (Number.isFinite(value)) confidence = clamp01(value);
    }
  }

  // data=<H>,<W>,<enc><payload>
  const firstComma = dataPart.indexOf(",");
  if (firstComma < 0) return null;
  const secondComma = dataPart.indexOf(",", firstComma + 1);
  if (secondComma < 0) return null;

  const height = Number.parseInt(dataPart.slice(0, firstComma), 10);
  const width = Number.parseInt(
    dataPart.slice(firstComma + 1, secondComma),
    10,
  );
  if (!Number.isFinite(height) || !Number.isFinite(width) || height <= 0 || width <= 0) {
    return null;
  }
  const marker = dataPart.charAt(secondComma + 1);
  const encoding = marker === "!" ? "one_bit" : "lossless";
  const payloadBytes = Math.max(0, dataPart.length - (secondComma + 2));

  return {
    objectId,
    height,
    width,
    encoding,
    confidence,
    payloadBytes,
  };
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

function round5(value: number): number {
  return Math.round(value * 100_000) / 100_000;
}

/**
 * Lightweight client for Meta Model API `sam-3.1` over `POST /v1/responses`.
 * Uses native `fetch` (no extra SDK packages required) and handles SSE streams cleanly.
 */
export class MetaSam31Client {
  private readonly apiKey: string;
  private readonly baseUrl: string;
  private readonly model: string;
  private readonly timeoutMs: number;

  constructor(options: Sam31ClientOptions) {
    this.apiKey = options.apiKey;
    this.baseUrl = (options.baseUrl ?? DEFAULT_META_BASE_URL).replace(
      /\/+$/,
      "",
    );
    this.model = options.model ?? "sam-3.1";
    this.timeoutMs = options.timeoutMs ?? 25_000;
  }

  async segment(options: Sam31RequestOptions): Promise<SamSegmentResult> {
    const startedAt = performance.now();
    const dataUrl = `data:image/jpeg;base64,${Buffer.from(options.jpeg).toString("base64")}`;

    const timeoutSignal = AbortSignal.timeout(this.timeoutMs);
    const signal = options.signal
      ? AbortSignal.any([options.signal, timeoutSignal])
      : timeoutSignal;

    const response = await fetch(`${this.baseUrl}/responses`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({
        model: this.model,
        stream: true,
        metadata: {
          include_confidence: "true",
          mask_encoding: "one_bit",
        },
        input: [
          {
            type: "message",
            role: "user",
            content: [
              { type: "input_text", text: options.prompt },
              { type: "input_image", image_url: dataUrl },
            ],
          },
        ],
      }),
      signal,
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => "");
      throw new Error(
        `Meta SAM 3.1 API error ${response.status}: ${errorText.slice(0, 400)}`,
      );
    }

    const contentType = response.headers.get("content-type") ?? "";
    const rawText = contentType.includes("text/event-stream")
      ? await collectSseOutputText(response)
      : await extractJsonOutputText(response);

    const latencyMs = Math.round(performance.now() - startedAt);
    const detections = parseSam31OutputText(
      rawText,
      options.prompt,
      options.minConfidence ?? 0.35,
    );

    return {
      prompt: options.prompt,
      detections,
      latencyMs,
      rawText,
    };
  }

  /**
   * Meta SAM 3.1 takes one concept phrase per request; this runs multiple concepts
   * concurrently (e.g. target object + "robot gripper") to keep wall latency minimal.
   */
  async segmentMany(
    prompts: readonly string[],
    jpeg: Uint8Array,
    options: { minConfidence?: number; signal?: AbortSignal } = {},
  ): Promise<{ detections: SamDetection[]; latencyMs: number }> {
    const unique = [
      ...new Set(prompts.map((p) => p.trim()).filter((p) => p.length > 0)),
    ];
    if (unique.length === 0) return { detections: [], latencyMs: 0 };

    const startedAt = performance.now();
    const settled = await Promise.allSettled(
      unique.map((prompt) =>
        this.segment({
          prompt,
          jpeg,
          ...(options.minConfidence === undefined
            ? {}
            : { minConfidence: options.minConfidence }),
          ...(options.signal === undefined ? {} : { signal: options.signal }),
        }),
      ),
    );

    const detections: SamDetection[] = [];
    for (const outcome of settled) {
      if (outcome.status === "fulfilled") {
        detections.push(...outcome.value.detections);
      }
    }
    return {
      detections,
      latencyMs: Math.round(performance.now() - startedAt),
    };
  }
}

async function collectSseOutputText(response: Response): Promise<string> {
  if (!response.body) return "";
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const deltas: string[] = [];
  let completedText: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let splitIndex = buffer.indexOf("\n\n");
    while (splitIndex >= 0) {
      const eventBlock = buffer.slice(0, splitIndex);
      buffer = buffer.slice(splitIndex + 2);
      processSseBlock(eventBlock, deltas, (text) => {
        completedText = text;
      });
      splitIndex = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    processSseBlock(buffer, deltas, (text) => {
      completedText = text;
    });
  }

  return deltas.length > 0 ? deltas.join("") : (completedText ?? "");
}

function processSseBlock(
  block: string,
  deltas: string[],
  onCompletedText: (text: string) => void,
): void {
  const dataLines: string[] = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (dataLines.length === 0) return;
  const payload = dataLines.join("\n").trim();
  if (!payload || payload === "[DONE]") return;

  try {
    const parsed = JSON.parse(payload) as Record<string, unknown>;
    const type = parsed["type"];
    if (
      type === "response.output_text.delta" &&
      typeof parsed["delta"] === "string"
    ) {
      deltas.push(parsed["delta"]);
    } else if (
      type === "response.output_text.done" &&
      typeof parsed["text"] === "string"
    ) {
      onCompletedText(parsed["text"]);
    } else if (
      type === "response.completed" &&
      typeof parsed["response"] === "object" &&
      parsed["response"] !== null
    ) {
      const text = pullTextFromResponseObject(
        parsed["response"] as Record<string, unknown>,
      );
      if (text) onCompletedText(text);
    }
  } catch {
    // Ignore non-JSON SSE heartbeat/comment payloads
  }
}

async function extractJsonOutputText(response: Response): Promise<string> {
  const json = (await response.json()) as Record<string, unknown>;
  return pullTextFromResponseObject(json);
}

function pullTextFromResponseObject(obj: Record<string, unknown>): string {
  if (typeof obj["output_text"] === "string") return obj["output_text"];
  const output = obj["output"];
  if (!Array.isArray(output)) return "";
  const chunks: string[] = [];
  for (const item of output) {
    if (typeof item !== "object" || item === null) continue;
    const content = (item as Record<string, unknown>)["content"];
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (typeof part !== "object" || part === null) continue;
      const text = (part as Record<string, unknown>)["text"];
      if (typeof text === "string") chunks.push(text);
    }
  }
  return chunks.join("\n");
}
