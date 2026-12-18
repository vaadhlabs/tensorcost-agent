/**
 * Hashes of a prompt's opening, so TensorCost can estimate what prompt
 * caching would save.
 *
 * Providers cache a request from its first byte up to a point, in the order
 * tools, system, messages. Two calls that share a long fixed opening and end
 * differently would hit the same cache entry. So each call gets up to three
 * hashes: of the first 4 KB, 16 KB and 64 KB of a canonical stream laid out
 * in that order. Only the hashes leave the process, never prompt text.
 *
 * The rules are TensorCost's server-side ones, copied exactly: the vector
 * file in __tests__/fixtures is shared byte for byte with the Python SDK and
 * the server, and all three must produce the same hashes for it.
 *
 * Two SDK-only additions that change nothing the vectors pin:
 * - The stream is written only as far as the largest rung, and a long
 *   string only as far as it needs, so the cost of hashing a call stays
 *   small however large its prompt.
 * - Binary values (an image's bytes in a Bedrock Converse block) are written
 *   as the base64 string the provider receives on the wire.
 */
import { createHash } from "node:crypto";

/** Rung lengths in UTF-8 bytes of the canonical stream. */
export const PREFIX_RUNG_BYTES = [4096, 16384, 65536] as const;

/** The largest rung: the stream is never written past it. */
const LARGEST_RUNG = 65536;

/** An InvokeModel body above this is not parsed for hashing. */
export const MAX_PARSED_BODY_BYTES = 1024 * 1024;

/** Keys that mark a cache point. Dropped so turning caching on keeps the hashes. */
const CACHE_MARKERS = new Set(["cache_control", "cachePoint"]);

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const isBinary = (v: unknown): v is ArrayBuffer | ArrayBufferView =>
  v instanceof ArrayBuffer || ArrayBuffer.isView(v);

/** Code point order, which is also UTF-8 byte order and what Python's sorted() gives. */
function byCodePoint(a: string, b: string): number {
  return Buffer.compare(Buffer.from(a, "utf8"), Buffer.from(b, "utf8"));
}

/** An object with keys, every one of them a cache marker: dropped from its array. */
const onlyMarkers = (v: unknown): boolean => {
  if (!isRecord(v) || isBinary(v)) return false;
  const keys = Object.keys(v);
  return keys.length > 0 && keys.every((k) => CACHE_MARKERS.has(k));
};

/** Thrown by the writer once it holds enough of the stream. */
const ENOUGH = Object.freeze({ enough: true });

/**
 * Collects the stream. `limit` counts UTF-16 code units, and every code unit
 * is at least one UTF-8 byte, so once the writer holds `limit` units it holds
 * at least `limit` bytes.
 */
class Writer {
  readonly parts: string[] = [];
  private units = 0;
  constructor(private readonly limit: number) {}
  push(s: string): void {
    this.parts.push(s);
    this.units += s.length;
    if (this.units >= this.limit) throw ENOUGH;
  }
  room(): number {
    return this.limit - this.units;
  }
}

/**
 * A string cut a little past the room left, so a long one costs no more than
 * the writer keeps. Escaping only lengthens it, so the cut copy still fills
 * the room, and its JSON matches the whole string's up to the cut. A
 * surrogate pair is never split.
 */
function clip(s: string, room: number): string {
  if (!Number.isFinite(room) || s.length <= room + 1) return s;
  let n = room + 1;
  const last = s.charCodeAt(n - 1);
  if (last >= 0xd800 && last <= 0xdbff) n += 1;
  return s.slice(0, n);
}

function base64Of(v: ArrayBuffer | ArrayBufferView, room: number): string {
  const all =
    v instanceof ArrayBuffer ? Buffer.from(v) : Buffer.from(v.buffer, v.byteOffset, v.byteLength);
  // 3 bytes become 4 characters, so this many bytes fill the room left.
  const need = Number.isFinite(room) ? 3 * Math.ceil(Math.max(room, 0) / 4) : all.length;
  return all.subarray(0, Math.min(all.length, need)).toString("base64");
}

/**
 * Compact JSON written by hand, so nothing depends on how a JS object orders
 * its keys (integer-like keys such as "10" would come first) or on
 * `__proto__` being special:
 *
 * - object keys sorted by UTF-8 bytes, cache markers left out, `__proto__`
 *   an ordinary key;
 * - an array element that is an object of cache markers only is left out;
 * - a string or a key is written as JSON.stringify writes that string;
 * - a number as JSON.stringify writes that number: 1.0 is 1, -0 is 0, 1e-7
 *   stays 1e-7, 1e21 is 1e+21;
 * - true, false and null as themselves.
 */
function write(v: unknown, w: Writer): void {
  if (v === null || v === undefined) return w.push("null");
  if (typeof v === "string") return w.push(JSON.stringify(clip(v, w.room())));
  if (typeof v === "number" || typeof v === "boolean") return w.push(JSON.stringify(v) ?? "null");
  if (isBinary(v)) {
    w.push('"');
    w.push(base64Of(v, w.room()));
    return w.push('"');
  }
  if (Array.isArray(v)) {
    w.push("[");
    // filter() also skips the holes of a sparse array, as the server's rule does.
    v.filter((e) => !onlyMarkers(e)).forEach((e, i) => {
      if (i > 0) w.push(",");
      write(e, w);
    });
    return w.push("]");
  }
  if (isRecord(v)) {
    const keys = Object.keys(v)
      .filter((k) => !CACHE_MARKERS.has(k) && v[k] !== undefined)
      .sort(byCodePoint);
    w.push("{");
    keys.forEach((k, i) => {
      w.push(`${i > 0 ? "," : ""}${JSON.stringify(k)}:`);
      write(v[k], w);
    });
    return w.push("}");
  }
  return w.push("null");
}

const present = (v: unknown): boolean => v !== undefined && v !== null;

/** The pieces in the order providers cache them; null when the body has none. */
function promptPieces(body: unknown): unknown[] | null {
  if (!isRecord(body)) return null;
  const pieces: unknown[] = [];
  const toolConfig = isRecord(body.toolConfig) ? body.toolConfig : null;
  const tools = present(body.tools) ? body.tools : toolConfig?.tools;
  if (present(tools)) pieces.push(tools);
  const system = present(body.system) ? body.system : body.instructions;
  if (present(system)) pieces.push(system);
  const messages = present(body.messages) ? body.messages : body.input;
  if (present(messages)) pieces.push(messages);
  if (typeof body.prompt === "string") pieces.push(body.prompt);
  if (typeof body.inputText === "string") pieces.push(body.inputText);
  return pieces.length > 0 ? pieces : null;
}

function streamOf(body: unknown, limit: number): string | null {
  const pieces = promptPieces(body);
  if (pieces === null) return null;
  const w = new Writer(limit);
  try {
    pieces.forEach((p, i) => {
      if (i > 0) w.push("\n");
      write(p, w);
    });
  } catch (err) {
    if (err !== ENOUGH) throw err;
  }
  return w.parts.join("");
}

/**
 * The prompt as one string: tools, system, messages, then legacy `prompt`
 * and Titan `inputText`. Null when the body has none of them. Whole, for
 * tests; the hashes read only as much as they need.
 */
export function canonicalPromptStream(body: unknown): string | null {
  return streamOf(body, Number.POSITIVE_INFINITY);
}

/**
 * sha256 of the stream's first 4 KB, 16 KB and 64 KB (bytes), for each rung
 * the stream reaches, shortest first. Empty when the prompt is too short to
 * cache. Null when the body has no prompt, or is a shape this can't read:
 * this never throws.
 */
export function promptPrefixHashes(body: unknown): string[] | null {
  try {
    const stream = streamOf(body, LARGEST_RUNG);
    if (stream === null) return null;
    const bytes = Buffer.from(stream, "utf8");
    const out: string[] = [];
    for (const rung of PREFIX_RUNG_BYTES) {
      if (bytes.length >= rung) out.push(createHash("sha256").update(bytes.subarray(0, rung)).digest("hex"));
    }
    return out;
  } catch {
    return null;
  }
}

/** The observation's prompt_prefix_hashes, absent when there is nothing to say. */
export function prefixHashesField(hashes: string[] | null | undefined): { prompt_prefix_hashes?: string[] } {
  return Array.isArray(hashes) ? { prompt_prefix_hashes: hashes } : {};
}

/**
 * An InvokeModel request body, parsed. It reaches the SDK as a JSON string
 * or its bytes; anything else, or anything over 1 MB, is null.
 */
export function invokeModelBody(raw: unknown): unknown {
  try {
    let text: string;
    if (typeof raw === "string") {
      if (raw.length > MAX_PARSED_BODY_BYTES) return null;
      text = raw;
    } else if (isBinary(raw)) {
      if (raw.byteLength > MAX_PARSED_BODY_BYTES) return null;
      text = (raw instanceof ArrayBuffer
        ? Buffer.from(raw)
        : Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength)
      ).toString("utf8");
    } else {
      return null;
    }
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

/**
 * A Vertex generateContent request laid out as the stream reads it: the
 * config's tools, its systemInstruction as `system`, and `contents` as
 * `messages`. Null when the request isn't an object.
 */
export function vertexRequestBody(params: unknown): Record<string, unknown> | null {
  try {
    if (!isRecord(params)) return null;
    const config = isRecord(params.config) ? params.config : {};
    const tools = present(config.tools) ? config.tools : params.tools;
    const system = present(config.systemInstruction) ? config.systemInstruction : params.systemInstruction;
    const body: Record<string, unknown> = {};
    if (present(tools)) body.tools = tools;
    if (present(system)) body.system = system;
    if (present(params.contents)) body.messages = params.contents;
    return body;
  } catch {
    return null;
  }
}
