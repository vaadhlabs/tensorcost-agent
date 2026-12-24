/**
 * What one call of an agent's run was about, as a hash, so a run that keeps
 * making the same call can be spotted without keeping any of its text.
 *
 * Read from the call: what the agent was just told (a message, a tool
 * result) and what it had done to be told that. The second half matters. A
 * healthy agent writes forty files and hears "ok" forty times, or is nudged
 * with "continue"; only the call before the answer tells those apart from an
 * agent that is stuck. So the tool calls of the turn before are read, and
 * when there were none, that turn's words.
 *
 * In a tool's answer, ids, numbers and times are flattened to "#", since a
 * retry's answer differs from the first by exactly those. Everything else is
 * read as it was written, a person's words next to that answer included:
 * closing ticket 7 and closing ticket 8 are two pieces of work. Nothing is left out either. Text past FLATTEN_MAX is read
 * without flattening, so a long prompt with a fixed opening isn't taken for a
 * repeat, and a call with more parts than MAX_NODES gets no fingerprint.
 *
 * The hash is salted with the run's id, so the same prompt in two runs gives
 * two hashes, and starts with the version of these rules, so a change to them
 * never matches a hash made under the old ones.
 *
 * A copy of TensorCost's server-side function; the Python SDK has one too.
 * The vectors in __tests__/fixtures/loop-fingerprint-vectors.json are shared
 * byte for byte by all three, and each must match every one.
 */
import { createHash } from "node:crypto";

/** The version of the rules below, at the front of every fingerprint. */
const VERSION = 1;
/** Characters (code points) flattened in one call. Flattening is the slow part. */
const FLATTEN_MAX = 65_536;
/** Values and keys read in one call, and how deep they may nest. */
const MAX_NODES = 10_000;
const MAX_DEPTH = 100;

const END = "\u001f";
const KEY = "\u001e";

/** Keys that differ on every call, or say nothing about it. */
const SKIP_KEYS = new Set([
  "cache_control", "cachePoint", "id", "call_id", "tool_call_id", "tool_use_id", "toolUseId",
  "signature", "thoughtSignature", "thought_signature",
]);
/** Where a tool call keeps what it was asked to do. An "id" in there is the work, not a label. */
const ARGUMENT_KEYS = new Set(["input", "args", "arguments", "action"]);
/** The model thinking aloud, worded differently each time round a loop. */
const THINKING = new Set(["thinking", "redacted_thinking", "reasoning"]);

type Obj = Record<string, unknown>;
/** How to read a value: as written, flattened, or flattened only inside a tool's answer. */
type Mode = "asis" | "flat" | "answers";

const isBinary = (v: unknown): v is ArrayBuffer | ArrayBufferView => v instanceof ArrayBuffer || ArrayBuffer.isView(v);
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v) && !isBinary(v);
const isThinking = (v: unknown): boolean => isObj(v) && typeof v.type === "string" && THINKING.has(v.type);

/** One tool's answer: a whole message, or one block of a message that may hold a person's words too. */
function isAnswer(v: Obj): boolean {
  if (v.role === "tool" || v.role === "function") return true;
  if (typeof v.type === "string" && (v.type.endsWith("tool_result") || v.type.endsWith("_call_output"))) return true;
  return isObj(v.toolResult) || isObj(v.functionResponse) || isObj(v.function_response);
}

const UUID = /[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}/g;

/** The text with every id, number and time as "#", and runs of space as one. */
function flatten(s: string): string {
  return s
    .replace(UUID, "#")
    // A word is taken whole and then looked at: a pattern for "a word with a
    // digit in it" backtracks badly on a long word without one.
    .replace(/[A-Za-z0-9_]+/g, (w) => (/[0-9]/.test(w) ? "#" : w))
    .replace(/#(?:[.,:+/-]#)+/g, "#")
    .replace(/[ \t\r\n]+/g, " ")
    .replace(/^ | $/g, "");
}

class Writer {
  readonly parts: string[] = [];
  private toFlatten = FLATTEN_MAX;
  private nodes = 0;

  private count(n: number, depth: number): void {
    this.nodes += n;
    if (this.nodes > MAX_NODES || depth > MAX_DEPTH) throw new Error("too much to read");
  }

  private text(s: string, flat: boolean): void {
    if (!flat) return void this.parts.push(s, END);
    // Counted in code points, as Python counts.
    const chars = s.length <= this.toFlatten ? null : Array.from(s.slice(0, this.toFlatten * 2)).slice(0, this.toFlatten);
    const head = chars === null ? s : chars.join("");
    this.toFlatten -= chars === null ? Array.from(s).length : chars.length;
    this.parts.push(flatten(head), s.slice(head.length), END);
  }

  /** `ids` when the labels in SKIP_KEYS are to be read too. */
  write(v: unknown, as: Mode, ids = false, depth = 0): void {
    this.count(1, depth);
    const mode = as === "answers" && isObj(v) && isAnswer(v) ? "flat" : as;
    const flat = mode === "flat";
    if (typeof v === "string") return this.text(v, flat);
    if (typeof v === "number" || typeof v === "bigint") {
      return void this.parts.push(flat ? "#" : typeof v === "bigint" ? String(v) : JSON.stringify(v), END);
    }
    if (typeof v === "boolean") return void this.parts.push(v ? "true" : "false", END);
    if (isBinary(v)) {
      const bytes = v instanceof ArrayBuffer ? new Uint8Array(v) : new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
      return void this.parts.push("~", createHash("sha256").update(bytes).digest("hex"), END);
    }
    if (Array.isArray(v)) {
      this.count(v.length, depth);
      this.parts.push("[");
      for (const e of v) if (!isThinking(e)) this.write(e, mode, ids, depth + 1);
      this.parts.push("]");
      return;
    }
    if (isObj(v)) {
      const all = Object.keys(v);
      this.count(all.length, depth);
      const keys = all
        .filter((k) => (ids || !SKIP_KEYS.has(k)) && v[k] !== null && v[k] !== undefined)
        .sort((a, b) => Buffer.compare(Buffer.from(a, "utf8"), Buffer.from(b, "utf8")));
      this.parts.push("{");
      for (const k of keys) {
        this.parts.push(k, KEY);
        this.write(v[k], mode, ids || (!flat && ARGUMENT_KEYS.has(k)), depth + 1);
      }
      this.parts.push("}");
      return;
    }
    this.parts.push("~", END);
  }
}

/** The conversation, in whichever field this provider keeps it. */
function itemsOf(body: unknown): unknown[] | null {
  if (!isObj(body)) return null;
  for (const v of [body.messages, body.input, body.contents, body.prompt, body.inputText]) {
    if (typeof v === "string") return [v];
    if (Array.isArray(v)) return v;
    if (isObj(v)) return [v];
  }
  return null;
}

function madeByModel(item: unknown): boolean {
  if (!isObj(item)) return false;
  if (item.role === "assistant" || item.role === "model") return true;
  return typeof item.type === "string" && (item.type === "reasoning" || item.type.endsWith("_call"));
}

/** Chat roles that set the scene and are the same on every call. */
const SETUP_ROLES = new Set<unknown>(["system", "developer"]);
const isSetup = (item: unknown): boolean => isObj(item) && SETUP_ROLES.has(item.role);

/** The tool calls in one item the model made. */
function callsIn(item: unknown): unknown[] {
  if (!isObj(item)) return [];
  if (typeof item.type === "string" && item.type.endsWith("_call")) return [item];
  const out: unknown[] = [];
  if (Array.isArray(item.tool_calls)) out.push(...item.tool_calls);
  if (isObj(item.function_call)) out.push(item.function_call);
  for (const list of [item.content, item.parts]) {
    if (!Array.isArray(list)) continue;
    for (const b of list) {
      if (isObj(b) && (b.type === "tool_use" || isObj(b.toolUse) || isObj(b.functionCall) || isObj(b.function_call))) out.push(b);
    }
  }
  return out;
}

/** What gets hashed, before the run and the model are added. Null when the call holds no conversation; throws past MAX_NODES. */
export function loopText(body: unknown): string | null {
  const items = itemsOf(body);
  if (items === null) return null;
  let start = items.length;
  while (start > 0 && !madeByModel(items[start - 1])) start--;
  let from = start;
  while (from > 0 && madeByModel(items[from - 1])) from--;
  const told = items.slice(start).filter((i) => !isSetup(i));
  const made = items.slice(from, start);
  if (told.length === 0 && made.length === 0) return null;

  const calls = made.flatMap(callsIn);
  const w = new Writer();
  // An answer is flattened only when the call it answers is here to tell it apart.
  w.write(told, calls.length > 0 ? "answers" : "asis");
  w.write(calls.length > 0 ? calls : made, "asis");
  return w.parts.join("");
}

/** The call's fingerprint. Null when it has none; never throws. */
export function loopFingerprint(call: { workflowId: string; model: string; body: unknown }): string | null {
  try {
    const text = loopText(call.body);
    if (text === null) return null;
    const hash = createHash("sha256").update(`${call.workflowId}\n${call.model}\n${text}`, "utf8").digest("hex").slice(0, 32);
    return `${VERSION}:${hash}`;
  } catch {
    return null;
  }
}

/**
 * The observation's loop_fingerprint. Absent outside a run, and when the
 * request holds no conversation this can read.
 */
export function loopFingerprintField(
  workflowId: string | null | undefined,
  model: string,
  body: unknown,
): { loop_fingerprint?: string } {
  if (!workflowId) return {};
  const fp = loopFingerprint({ workflowId, model, body });
  return fp === null ? {} : { loop_fingerprint: fp };
}
