/**
 * Prompt prefix hashes: each call reports sha256 hashes of the first 4 KB,
 * 16 KB and 64 KB of its prompt, laid out the way providers cache it, so
 * TensorCost can estimate what prompt caching would save. Only the hashes
 * leave the process. The vector file is shared byte for byte with the Python
 * SDK and the server; every SDK must match every vector.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Wrapped so a test can see whether the providers asked for hashes at all.
vi.mock("../prompt-prefix.js", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../prompt-prefix.js")>();
  return { ...actual, promptPrefixHashes: vi.fn(actual.promptPrefixHashes) };
});

import {
  PREFIX_RUNG_BYTES,
  canonicalPromptStream,
  invokeModelBody,
  promptPrefixHashes,
  vertexRequestBody,
} from "../prompt-prefix.js";
import { wrap, __test__ as wrapTest } from "../wrap.js";
import { prewarm } from "../prewarm.js";
import { __test__ as runtimeTest } from "../runtime.js";
import { __test__ as anthropicTest } from "../providers/anthropic.js";
import { ObservationTransport } from "../transport.js";
import * as bedrockProvider from "../providers/bedrock.js";
import * as vertexProvider from "../providers/vertex.js";
import { fakeApiClient, jsonResponse } from "./fake-api-promise.js";

type Vector = { name: string; body: unknown; stream: string | null; hashes: string[] | null };
type Obs = Record<string, any>;

const VECTORS_URL = new URL("./fixtures/prompt-prefix-vectors.json", import.meta.url);
// JSON.parse, so a "__proto__" key stays an ordinary key.
const vectors = JSON.parse(readFileSync(VECTORS_URL, "utf8")) as Vector[];
const hashSpy = vi.mocked(promptPrefixHashes);

const sha = (b: Buffer) => createHash("sha256").update(b).digest("hex");
/** The hashes straight from the whole stream, as the server computes them. */
function fromWholeStream(body: unknown): string[] | null {
  const stream = canonicalPromptStream(body);
  if (stream === null) return null;
  const bytes = Buffer.from(stream, "utf8");
  return PREFIX_RUNG_BYTES.filter((r) => bytes.length >= r).map((r) => sha(bytes.subarray(0, r)));
}

/** ObservationService.normalizePromptPrefixHashes, the proxy's rule for keeping the field. */
const PREFIX_HASH_RE = /^[0-9a-f]{64}$/;
const proxyKeeps = (raw: unknown) =>
  Array.isArray(raw) && raw.length <= 3 && raw.every((h) => typeof h === "string" && PREFIX_HASH_RE.test(h));

// A long fixed opening, so every provider call below reaches at least one rung.
const POLICY = "Refund policy: answer in plain words and cite the ticket number. ".repeat(80);
const SECRET = "customer-7731-private-note";

describe("the shared vectors", () => {
  it("the vector file is the server's, unchanged, and the Python SDK's copy is the same bytes", () => {
    expect(vectors.length).toBeGreaterThanOrEqual(16);
    const python = new URL("../../../python/tests/fixtures/prompt-prefix-vectors.json", import.meta.url);
    if (existsSync(python)) {
      expect(readFileSync(python).equals(readFileSync(VECTORS_URL))).toBe(true);
    }
  });

  for (const v of vectors) {
    it(`matches the shared vector ${v.name}`, () => {
      expect(canonicalPromptStream(v.body)).toBe(v.stream);
      expect(promptPrefixHashes(v.body)).toEqual(v.hashes);
    });
  }
});

describe("promptPrefixHashes", () => {
  it("a prompt far past 64 KB hashes as the whole stream would, reading only the opening", () => {
    const body = {
      tools: [{ name: "t", input_schema: { type: "object" } }],
      system: "é".repeat(300_000),
      messages: [{ role: "user", content: "x".repeat(2_000_000) }],
    };
    const t0 = performance.now();
    const hashes = promptPrefixHashes(body);
    const ms = performance.now() - t0;
    expect(hashes).toHaveLength(3);
    expect(hashes).toEqual(fromWholeStream(body));
    expect(ms).toBeLessThan(250);
  });

  it("a multi-byte character across a rung is cut by bytes, as on the server", () => {
    const body = { system: "€".repeat(30_000) }; // 3 bytes each, 90 KB
    expect(promptPrefixHashes(body)).toEqual(fromWholeStream(body));
  });

  it("one long string, escapes and a surrogate pair at the cut, hashes as the whole stream", () => {
    for (const pad of [65_534, 65_535, 65_536, 65_537]) {
      const body = { system: "a".repeat(pad) + "😀\n\"\u0001".repeat(10_000) };
      expect(promptPrefixHashes(body)).toEqual(fromWholeStream(body));
    }
    const lone = { system: "b".repeat(65_535) + "\ud800" + "c".repeat(10) };
    expect(promptPrefixHashes(lone)).toEqual(fromWholeStream(lone));
  });

  it("an image's bytes hash as the base64 string the provider receives", () => {
    const png = Buffer.alloc(70_000, 7);
    const content = (bytes: unknown) => [
      { role: "user", content: [{ image: { format: "png", source: { bytes } } }, { text: "what is this?" }] },
    ];
    const asBase64 = { system: [{ text: POLICY }], messages: content(png.toString("base64")) };
    for (const bytes of [png, new Uint8Array(png), png.buffer.slice(png.byteOffset, png.byteOffset + png.length)]) {
      const asBytes = { system: [{ text: POLICY }], messages: content(bytes) };
      expect(promptPrefixHashes(asBytes)).toEqual(promptPrefixHashes(asBase64));
      expect(canonicalPromptStream(asBytes)).toBe(canonicalPromptStream(asBase64));
    }
    const small = Buffer.from("tiny");
    expect(canonicalPromptStream({ messages: [{ bytes: small }] })).toBe('[{"bytes":"dGlueQ=="}]');
  });

  it("unknown body shapes send no hashes and never throw", () => {
    const circular: Record<string, unknown> = { role: "user" };
    circular.self = circular;
    const throwing = {
      get messages() {
        throw new Error(SECRET);
      },
    };
    const hostile = new Proxy({}, { ownKeys: () => { throw new Error("no keys"); } });
    const shapes: unknown[] = [
      null,
      undefined,
      "a prompt as a bare string",
      42,
      [{ role: "user", content: "hi" }],
      new Map([["messages", []]]),
      throwing,
      { messages: hostile },
      { messages: [{ role: "user", content: 10n }] },
      { messages: circular },
      { system: () => "fn" },
    ];
    for (const s of shapes) {
      let out: string[] | null = null;
      expect(() => (out = promptPrefixHashes(s))).not.toThrow();
      expect(out === null || proxyKeeps(out)).toBe(true);
    }
    expect(promptPrefixHashes(throwing)).toBeNull();
    expect(promptPrefixHashes({ messages: hostile })).toBeNull();
    expect(promptPrefixHashes("a prompt as a bare string")).toBeNull();
  });

  it("an InvokeModel body is read from its JSON string or bytes, and not above 1 MB", () => {
    const body = { system: POLICY, messages: [{ role: "user", content: "hi" }] };
    const json = JSON.stringify(body);
    expect(invokeModelBody(json)).toEqual(body);
    expect(invokeModelBody(new TextEncoder().encode(json))).toEqual(body);
    expect(invokeModelBody("{not json")).toBeNull();
    expect(invokeModelBody({ some: "stream" })).toBeNull();
    expect(invokeModelBody(JSON.stringify({ inputText: "x".repeat(1024 * 1024) }))).toBeNull();
  });

  it("a Vertex request reads as tools, system, messages", () => {
    const params = {
      model: "gemini-2.5-flash",
      contents: [{ role: "user", parts: [{ text: "hi" }] }],
      config: { systemInstruction: POLICY, tools: [{ functionDeclarations: [{ name: "f" }] }], temperature: 0 },
    };
    expect(vertexRequestBody(params)).toEqual({
      tools: params.config.tools,
      system: POLICY,
      messages: params.contents,
    });
    expect(vertexRequestBody({ model: "m", contents: "hi" })).toEqual({ messages: "hi" });
    expect(vertexRequestBody("gemini")).toBeNull();
  });
});

// ── On the wire ─────────────────────────────────────────────────────────────

const TENANT = "11111111-1111-1111-1111-111111111111";
const TC = "http://api.tc.test";

function tc() {
  const observations: Obs[] = [];
  const bodies: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = typeof input === "string" ? input : (input as Request).url ?? String(input);
    if (url.includes("/sdk-token/exchange")) return jsonResponse(200, { token: "jwt", expires_in: 900 });
    if (url.includes("/v1/sdk-layer")) return jsonResponse(200, { published_layer: "observe" });
    if (url.includes("/inference-proxy/observation")) {
      bodies.push(String(init.body));
      observations.push(JSON.parse(String(init.body)) as Obs);
      return new Response(null, { status: 202 });
    }
    throw new TypeError(`fetch failed: unrouted ${url}`);
  }) as typeof fetch;
  return { observations, bodies };
}

const options = (extra: Record<string, unknown> = {}) => ({
  apiKey: "tc",
  tenantId: TENANT,
  baseUrl: TC,
  retry: { maxAttempts: 1, baseDelayMs: 1, maxDelayMs: 1 },
  ...extra,
});

const settle = () => new Promise((r) => setTimeout(r, 20));

async function observed(respond: () => Response, shape: "openai" | "anthropic", extra = {}) {
  const sent = tc();
  const fake = fakeApiClient(respond, shape);
  wrap(fake.client, options(extra));
  await prewarm(options(extra));
  return { ...sent, client: fake.client };
}

const chatOk = {
  id: "chatcmpl-1",
  object: "chat.completion",
  choices: [{ index: 0, message: { role: "assistant", content: "Ok." }, finish_reason: "stop" }],
  usage: { prompt_tokens: 900, completion_tokens: 2 },
};
const msgOk = {
  id: "msg_1",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "Ok." }],
  model: "claude-haiku-4-5",
  stop_reason: "end_turn",
  usage: { input_tokens: 900, output_tokens: 5 },
};
const askClaude = {
  model: "claude-haiku-4-5",
  max_tokens: 20,
  system: [{ type: "text", text: POLICY, cache_control: { type: "ephemeral" } }],
  messages: [{ role: "user", content: `Ticket ${SECRET}: where is my refund?` }],
};
const askGpt = {
  model: "gpt-4.1-mini",
  messages: [
    { role: "system", content: POLICY },
    { role: "user", content: `Ticket ${SECRET}: where is my refund?` },
  ],
};

const savedFetch = globalThis.fetch;
let warn: ReturnType<typeof vi.spyOn>;
beforeEach(() => {
  wrapTest.resetWarnings();
  anthropicTest.resetPinWarning();
  runtimeTest.clearRuntimes();
  hashSpy.mockClear();
  warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
});
afterEach(() => {
  globalThis.fetch = savedFetch;
  warn.mockRestore();
});

describe("each provider sends the hashes of the request it made", () => {
  it("Anthropic messages.create: the params as passed", async () => {
    const { observations, bodies, client } = await observed(() => jsonResponse(200, msgOk), "anthropic");
    await client.messages.create(askClaude);
    await settle();
    expect(observations).toHaveLength(1);
    expect(observations[0]!.prompt_prefix_hashes).toEqual(fromWholeStream(askClaude));
    expect(observations[0]!.prompt_prefix_hashes).toHaveLength(1);
    expect(bodies[0]).not.toContain(SECRET);
    expect(bodies[0]).not.toContain("Refund policy");
  });

  it("OpenAI chat.completions.create: the params as passed", async () => {
    const { observations, bodies, client } = await observed(() => jsonResponse(200, chatOk), "openai");
    await client.chat.completions.create(askGpt);
    await settle();
    expect(observations[0]!.prompt_prefix_hashes).toEqual(fromWholeStream(askGpt));
    expect(observations[0]!.prompt_prefix_hashes).toHaveLength(1);
    expect(bodies[0]).not.toContain(SECRET);
  });

  it("a prompt too short to cache sends an empty list", async () => {
    const { observations, client } = await observed(() => jsonResponse(200, chatOk), "openai");
    await client.chat.completions.create({ model: "gpt-4.1-mini", messages: [{ role: "user", content: "hi" }] });
    await settle();
    expect(observations[0]!.prompt_prefix_hashes).toEqual([]);
  });

  it("a failed call sends none", async () => {
    const { observations, client } = await observed(
      () => jsonResponse(400, { error: { message: "bad", type: "invalid_request_error" } }),
      "openai",
    );
    await expect(client.chat.completions.create(askGpt)).rejects.toBeDefined();
    await settle();
    expect(observations[0]!.status).toBe("error");
    expect(observations[0]).not.toHaveProperty("prompt_prefix_hashes");
  });

  it("a body the hasher can't read: the call goes through, no hashes", async () => {
    const { observations, client } = await observed(() => jsonResponse(200, msgOk), "anthropic");
    const hostile = new Proxy({}, { ownKeys: () => { throw new Error("no keys"); } });
    const out = await client.messages.create({ ...askClaude, messages: [hostile] } as any);
    expect((out as { id: string }).id).toBe("msg_1");
    await settle();
    expect(observations[0]!.status).toBe("success");
    expect(observations[0]).not.toHaveProperty("prompt_prefix_hashes");
  });

  it("Bedrock Converse and InvokeModel (JSON string and bytes)", async () => {
    const { transport, observations, bodies } = stubTransport();
    const converse = {
      modelId: "us.anthropic.claude-sonnet-4-6",
      system: [{ text: POLICY }, { cachePoint: { type: "default" } }],
      messages: [{ role: "user", content: [{ text: SECRET }] }],
      toolConfig: { tools: [{ toolSpec: { name: "lookup", inputSchema: { json: { type: "object" } } } }] },
    };
    const invokeBody = { anthropic_version: "bedrock-2023-05-31", system: POLICY, messages: [{ role: "user", content: SECRET }] };
    const client = bedrockClient(async () => ({ output: { usage: { inputTokens: 3, outputTokens: 4 } } }));
    bedrockProvider.install(client, transport, null, null, null);
    await client.send({ constructor: { name: "ConverseCommand" }, input: converse });
    await client.send({ constructor: { name: "InvokeModelCommand" }, input: { modelId: "m", body: JSON.stringify(invokeBody) } });
    await client.send({
      constructor: { name: "InvokeModelCommand" },
      input: { modelId: "m", body: new TextEncoder().encode(JSON.stringify(invokeBody)) },
    });
    await client.send({ constructor: { name: "InvokeModelCommand" }, input: { modelId: "m", body: { pipe: true } } });
    await flush();
    expect(observations).toHaveLength(4);
    // Delivery order isn't call order; group by operation.
    const conv = observations.filter((o) => o.operation === "bedrock.converse");
    const invoke = observations.filter((o) => o.operation === "bedrock.invoke_model");
    expect(conv).toHaveLength(1);
    expect(conv[0]!.prompt_prefix_hashes).toEqual(fromWholeStream(converse));
    expect(conv[0]!.prompt_prefix_hashes).toHaveLength(1);
    const invokeHashes = invoke.map((o) => o.prompt_prefix_hashes);
    expect(invokeHashes.filter((h) => h === undefined)).toHaveLength(1); // the body it can't read
    expect(invokeHashes.filter((h) => h !== undefined)).toEqual([fromWholeStream(invokeBody), fromWholeStream(invokeBody)]);
    for (const b of bodies) expect(b).not.toContain(SECRET);
  });

  it("Vertex generateContent: contents and systemInstruction", async () => {
    const { transport, observations } = stubTransport();
    const client = {
      vertexai: true,
      models: {
        generateContent: vi.fn(async () => ({ usageMetadata: { promptTokenCount: 900, candidatesTokenCount: 2 } })),
        generateContentStream: vi.fn(async () => (async function* () {})()),
      },
    };
    vertexProvider.install(client, transport, null, null, null);
    const params = {
      model: "gemini-2.5-flash",
      contents: [{ role: "user", parts: [{ text: SECRET }] }],
      config: { systemInstruction: POLICY },
    };
    await client.models.generateContent(params);
    await client.models.generateContentStream(params);
    await flush();
    const expected = fromWholeStream({ system: POLICY, messages: params.contents });
    expect(observations[0]!.prompt_prefix_hashes).toEqual(expected);
    expect(observations[1]!.prompt_prefix_hashes).toEqual(expected);
    expect(expected).toHaveLength(1);
  });
});

describe("turning it off", () => {
  it("opt-out never calls the hasher", async () => {
    const { observations, client } = await observed(() => jsonResponse(200, msgOk), "anthropic", { promptHashes: false });
    await client.messages.create(askClaude);
    await settle();
    expect(observations).toHaveLength(1);
    expect(observations[0]).not.toHaveProperty("prompt_prefix_hashes");
    expect(hashSpy).not.toHaveBeenCalled();

    runtimeTest.clearRuntimes();
    const gpt = await observed(() => jsonResponse(200, chatOk), "openai", { promptHashes: false });
    await gpt.client.chat.completions.create(askGpt);
    await settle();
    expect(gpt.observations[0]).not.toHaveProperty("prompt_prefix_hashes");
    expect(hashSpy).not.toHaveBeenCalled();
  });

  it("opt-out on Bedrock and Vertex", async () => {
    const { transport, observations } = stubTransport();
    const bedrock = bedrockClient(async () => ({ output: { usage: { inputTokens: 3, outputTokens: 4 } } }));
    bedrockProvider.install(bedrock, transport, null, null, null, null, null, null, null, null, null, {
      promptHashes: false,
    });
    await bedrock.send({ constructor: { name: "ConverseCommand" }, input: { modelId: "m", system: [{ text: POLICY }] } });
    const vertex = {
      vertexai: true,
      models: { generateContent: vi.fn(async () => ({ usageMetadata: { promptTokenCount: 9 } })) },
    };
    vertexProvider.install(vertex, transport, null, null, null, null, null, null, null, null, null, {
      promptHashes: false,
    });
    await vertex.models.generateContent({ model: "g", contents: POLICY });
    await flush();
    expect(observations).toHaveLength(2);
    for (const o of observations) expect(o).not.toHaveProperty("prompt_prefix_hashes");
    expect(hashSpy).not.toHaveBeenCalled();
  });

  it("on by default", async () => {
    const { client } = await observed(() => jsonResponse(200, msgOk), "anthropic");
    await client.messages.create(askClaude);
    await settle();
    expect(hashSpy).toHaveBeenCalledTimes(1);
  });
});

describe("the proxy", () => {
  it("observation with hashes is accepted by the current proxy DTO", async () => {
    const big = { system: "y".repeat(70 * 1024), messages: [{ role: "user", content: "go" }] };
    const { observations, client } = await observed(() => jsonResponse(200, msgOk), "anthropic");
    await client.messages.create({ ...askClaude, ...big });
    await client.messages.create(askClaude);
    await client.messages.create({ ...askClaude, system: "short", messages: [{ role: "user", content: "hi" }] });
    await settle();
    expect(observations.map((o) => o.prompt_prefix_hashes.length)).toEqual([3, 1, 0]);
    for (const o of observations) expect(proxyKeeps(o.prompt_prefix_hashes)).toBe(true);
    for (const v of vectors) if (v.hashes !== null) expect(proxyKeeps(v.hashes)).toBe(true);
  });
});

// ── Bedrock and Vertex: driven through their install() with a stub transport ──

function stubTransport() {
  const observations: Obs[] = [];
  const bodies: string[] = [];
  const fetchImpl: typeof fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input as URL).toString();
    if (url.includes("sdk-token/exchange")) return jsonResponse(200, { token: "tok", expires_in: 900 });
    if (url.includes("/api/inference-proxy/observation")) {
      bodies.push(init?.body as string);
      observations.push(JSON.parse(init?.body as string));
      return new Response(null, { status: 202 });
    }
    return new Response(null, { status: 404 });
  };
  const transport = new ObservationTransport({ tenantId: "t-1", baseUrl: "http://api.local", apiKey: "k", fetchImpl });
  return { transport, observations, bodies };
}

async function flush(times = 30) {
  for (let i = 0; i < times; i++) await Promise.resolve();
}

/** A Smithy-shaped client: send() runs the registered middleware around `terminal`. */
function bedrockClient(terminal: () => Promise<{ output: Record<string, unknown>; response?: unknown }>) {
  const middlewares: Array<(next: any, ctx: any) => any> = [];
  return {
    config: { serviceId: "Bedrock Runtime" },
    middlewareStack: {
      add(mw: (next: any, ctx: any) => any) {
        middlewares.push(mw);
      },
      identify() {
        return [];
      },
    },
    async send(command: { constructor: { name: string }; input: Record<string, unknown> }) {
      let chain: (args: any) => Promise<any> = () => terminal();
      for (let i = middlewares.length - 1; i >= 0; i--) chain = middlewares[i]!(chain, { commandName: command.constructor.name });
      return chain({ input: command.input });
    },
  };
}
