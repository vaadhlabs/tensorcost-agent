/**
 * Loop fingerprints: each answered call of a run reports a hash that repeats
 * when the run makes the same call again. The vector file is shared byte for
 * byte with the Python SDK and the server; every copy must match every vector.
 */
import { existsSync, readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { loopFingerprint } from "../loop-fingerprint.js";
import { prewarm } from "../prewarm.js";
import * as bedrockProvider from "../providers/bedrock.js";
import * as vertexProvider from "../providers/vertex.js";
import { __test__ as runtimeTest } from "../runtime.js";
import { wrap } from "../wrap.js";
import { fakeApiClient, jsonResponse } from "./fake-api-promise.js";

type Obs = Record<string, any>;
const VECTORS_URL = new URL("./fixtures/loop-fingerprint-vectors.json", import.meta.url);
const { vectors } = JSON.parse(readFileSync(VECTORS_URL, "utf8")) as {
  vectors: Array<{ name: string; workflow_id: string; model: string; body: unknown; fingerprint: string | null }>;
};
const SECRET = "customer-7731-private-note";
const messages = [{ role: "user", content: SECRET }];

describe("the shared vectors", () => {
  it("the Python SDK's copy is the same bytes", () => {
    const python = new URL("../../../python/tests/fixtures/loop-fingerprint-vectors.json", import.meta.url);
    if (existsSync(python)) expect(readFileSync(python).equals(readFileSync(VECTORS_URL))).toBe(true);
    expect(vectors.length).toBeGreaterThanOrEqual(19);
  });
  it.each(vectors.map((v) => [v.name, v] as const))("%s", (_n, v) => {
    expect(loopFingerprint({ workflowId: v.workflow_id, model: v.model, body: v.body })).toBe(v.fingerprint);
  });
});

describe("what each provider sends", () => {
  const savedFetch = globalThis.fetch;
  let bodies: string[];
  beforeEach(() => {
    runtimeTest.clearRuntimes();
    bodies = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init: RequestInit = {}) => {
      const url = String(input);
      if (url.includes("/sdk-token/exchange")) return jsonResponse(200, { token: "jwt", expires_in: 900 });
      if (url.includes("/v1/sdk-layer")) return jsonResponse(200, { published_layer: "observe" });
      bodies.push(String(init.body));
      return new Response(null, { status: 202 });
    }) as typeof fetch;
  });
  afterEach(() => {
    globalThis.fetch = savedFetch;
  });

  const answers = {
    openai: { id: "c1", object: "chat.completion", choices: [], usage: { prompt_tokens: 9, completion_tokens: 2 } },
    anthropic: { id: "m1", type: "message", role: "assistant", content: [], usage: { input_tokens: 9, output_tokens: 2 } },
  };
  async function sent(shape: "openai" | "anthropic", extra: Record<string, unknown>, o: { status?: number; meta?: Record<string, unknown> } = {}): Promise<Obs> {
    const { client } = fakeApiClient(() => jsonResponse(o.status ?? 200, answers[shape]), shape);
    const options = {
      apiKey: "tc", tenantId: "11111111-1111-1111-1111-111111111111", baseUrl: "http://api.tc.test",
      retry: { maxAttempts: 1, baseDelayMs: 1, maxDelayMs: 1 }, ...extra,
    };
    const wrapped = wrap(client, options) as any;
    await prewarm(options);
    const c = o.meta ? wrapped.withMeta(o.meta) : wrapped;
    const create = shape === "openai" ? c.chat.completions : c.messages;
    await create.create({ model: "m", max_tokens: 5, messages }).catch(() => undefined);
    await new Promise((r) => setTimeout(r, 20));
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).not.toContain(SECRET);
    return JSON.parse(bodies[0]!) as Obs;
  }
  const want = (workflowId: string, model = "m") => loopFingerprint({ workflowId, model, body: { messages } });

  it.each(["openai", "anthropic"] as const)("%s sends the call's fingerprint inside a run", async (shape) => {
    expect((await sent(shape, { workflowId: "run-1" })).loop_fingerprint).toBe(want("run-1"));
  });

  it("salts it with the run this call was given, not the client's", async () => {
    const obs = await sent("openai", { workflowId: "run-1" }, { meta: { workflowId: "run-2" } });
    expect(obs).toMatchObject({ workflow_id: "run-2", loop_fingerprint: want("run-2") });
  });

  it.each([
    ["outside a run", {}, {}],
    ["when hashing is off", { workflowId: "run-1", promptHashes: false }, {}],
    ["for a failed call", { workflowId: "run-1" }, { status: 400 }],
  ])("sends none %s", async (_n, extra, o) => {
    expect(await sent("openai", extra, o)).not.toHaveProperty("loop_fingerprint");
  });

  it("Bedrock and Vertex send it too, and not when hashing is off", async () => {
    const got: Obs[] = [];
    const transport = { post: vi.fn((o: Obs) => void got.push(o)) } as any;
    for (const scope of [{}, { promptHashes: false }]) {
      const vertex = { vertexai: true, models: { generateContent: async () => ({}), generateContentStream: async () => ({}) } } as any;
      vertexProvider.install(vertex, transport, null, null, null, null, null, null, "run-1", null, null, scope);
      await vertex.models.generateContent({ model: "g", contents: [{ role: "user", parts: [{ text: SECRET }] }] });
      let handler: any;
      const bedrock = { middlewareStack: { add: (mw: any) => void (handler = mw), identify: () => [] }, send: async () => undefined } as any;
      bedrockProvider.install(bedrock, transport, null, null, null, null, null, null, "run-1", null, null, scope);
      const next = async () => ({ output: {} });
      await handler(next, { commandName: "ConverseCommand" })({ input: { modelId: "m", messages } });
      await handler(next, { commandName: "InvokeModelCommand" })({ input: { modelId: "m", body: JSON.stringify({ messages }) } });
    }
    expect(got.map((o) => o.loop_fingerprint)).toEqual([
      loopFingerprint({ workflowId: "run-1", model: "g", body: { contents: [{ role: "user", parts: [{ text: SECRET }] }] } }),
      want("run-1"),
      want("run-1"),
      undefined,
      undefined,
      undefined,
    ]);
  });
});
