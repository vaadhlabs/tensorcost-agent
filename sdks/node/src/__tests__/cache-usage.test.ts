/**
 * Prompt-cache accounting: input_tokens is everything the model read, and
 * cached_input_tokens / cache_write_tokens are parts of it, sent only when
 * the provider reported them.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { wrap, __test__ as wrapTest } from "../wrap.js";
import { prewarm } from "../prewarm.js";
import { __test__ as runtimeTest } from "../runtime.js";
import { __test__ as anthropicTest } from "../providers/anthropic.js";
import { ObservationTransport } from "../transport.js";
import * as bedrockProvider from "../providers/bedrock.js";
import * as vertexProvider from "../providers/vertex.js";
import { fakeApiClient, jsonResponse, sseResponse } from "./fake-api-promise.js";

const TENANT = "11111111-1111-1111-1111-111111111111";
const TC = "http://api.tc.test";

type Obs = Record<string, any>;

function tc() {
  const observations: Obs[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = typeof input === "string" ? input : (input as Request).url ?? String(input);
    if (url.includes("/sdk-token/exchange")) return jsonResponse(200, { token: "jwt", expires_in: 900 });
    if (url.includes("/v1/sdk-layer")) return jsonResponse(200, { published_layer: "observe" });
    if (url.includes("/inference-proxy/observation")) {
      observations.push(JSON.parse(String(init.body)) as Obs);
      return new Response(null, { status: 202 });
    }
    throw new TypeError(`fetch failed: unrouted ${url}`);
  }) as typeof fetch;
  return observations;
}

const options = () => ({
  apiKey: "tc",
  tenantId: TENANT,
  baseUrl: TC,
  retry: { maxAttempts: 1, baseDelayMs: 1, maxDelayMs: 1 },
});

const settle = () => new Promise((r) => setTimeout(r, 20));

async function observed(respond: () => Response, shape: "openai" | "anthropic") {
  const observations = tc();
  const fake = fakeApiClient(respond, shape);
  wrap(fake.client, options());
  await prewarm(options());
  return { observations, client: fake.client };
}

const ask = { model: "gpt-4.1-mini", messages: [{ role: "user", content: "Say ok." }] };
const askClaude = { model: "claude-haiku-4-5", max_tokens: 20, messages: [{ role: "user", content: "Say ok." }] };

const msg = (usage: Record<string, number>) => ({
  id: "msg_1",
  type: "message",
  role: "assistant",
  content: [{ type: "text", text: "Ok." }],
  model: "claude-haiku-4-5",
  stop_reason: "end_turn",
  usage,
});
const chat = (usage: Record<string, unknown>) => ({
  id: "chatcmpl-1",
  object: "chat.completion",
  choices: [{ index: 0, message: { role: "assistant", content: "Ok." }, finish_reason: "stop" }],
  usage,
});
const claudeEvents = (start: Record<string, number>, delta: Record<string, number>) => [
  { type: "message_start", message: { id: "msg_s", usage: start } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Ok." } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: delta },
  { type: "message_stop" },
];

const savedFetch = globalThis.fetch;
let warn: ReturnType<typeof vi.spyOn>;
beforeEach(() => {
  wrapTest.resetWarnings();
  anthropicTest.resetPinWarning();
  runtimeTest.clearRuntimes();
  warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
});
afterEach(() => {
  globalThis.fetch = savedFetch;
  warn.mockRestore();
});

const START = { input_tokens: 50, cache_read_input_tokens: 9000, cache_creation_input_tokens: 1000, output_tokens: 1 };

describe("anthropic", () => {
  it("non-stream: input is the sum of the three counts", async () => {
    const { observations, client } = await observed(
      () => jsonResponse(200, msg({ ...START, output_tokens: 20 })),
      "anthropic",
    );
    await client.messages.create(askClaude);
    await settle();
    expect(observations[0]).toMatchObject({
      input_tokens: 10050,
      cached_input_tokens: 9000,
      cache_write_tokens: 1000,
      output_tokens: 20,
    });
  });

  it("stream cache fields: split across message_start and message_delta", async () => {
    const { observations, client } = await observed(
      () => sseResponse(claudeEvents(START, { output_tokens: 20 })),
      "anthropic",
    );
    const stream = await client.messages.create({ ...askClaude, stream: true });
    for await (const _ of stream) void _;
    await settle();
    expect(observations[0]).toMatchObject({
      input_tokens: 10050,
      cached_input_tokens: 9000,
      cache_write_tokens: 1000,
      output_tokens: 20,
    });
  });

  it("stream: totals on message_delta replace the start's", async () => {
    const { observations, client } = await observed(
      () => sseResponse(claudeEvents({ input_tokens: 1, output_tokens: 1 }, { ...START, output_tokens: 20 })),
      "anthropic",
    );
    const stream = await client.messages.create({ ...askClaude, stream: true });
    for await (const _ of stream) void _;
    await settle();
    expect(observations[0]).toMatchObject({ input_tokens: 10050, cached_input_tokens: 9000, cache_write_tokens: 1000 });
  });

  it("stream: current API repeats the same cache counts on both events and they are not added twice", async () => {
    const { observations, client } = await observed(
      () => sseResponse(claudeEvents(START, { ...START, output_tokens: 20 })),
      "anthropic",
    );
    const stream = await client.messages.create({ ...askClaude, stream: true });
    for await (const _ of stream) void _;
    await settle();
    expect(observations[0]).toMatchObject({
      input_tokens: 10050,
      cached_input_tokens: 9000,
      cache_write_tokens: 1000,
      output_tokens: 20,
    });
  });

  it("no cache fields when the provider reports none (a reported 0 counts as none)", async () => {
    const { observations, client } = await observed(
      () =>
        jsonResponse(
          200,
          msg({ input_tokens: 50, cache_read_input_tokens: 0, cache_creation_input_tokens: 0, output_tokens: 20 }),
        ),
      "anthropic",
    );
    await client.messages.create(askClaude);
    await settle();
    expect(observations[0]!.input_tokens).toBe(50);
    expect(observations[0]).not.toHaveProperty("cached_input_tokens");
    expect(observations[0]).not.toHaveProperty("cache_write_tokens");
  });
});

describe("openai", () => {
  it("non-stream: input unchanged, cached part reported, no write key", async () => {
    const { observations, client } = await observed(
      () =>
        jsonResponse(
          200,
          chat({ prompt_tokens: 10000, completion_tokens: 2, prompt_tokens_details: { cached_tokens: 8192 } }),
        ),
      "openai",
    );
    await client.chat.completions.create(ask);
    await settle();
    expect(observations[0]).toMatchObject({ input_tokens: 10000, cached_input_tokens: 8192 });
    expect(observations[0]).not.toHaveProperty("cache_write_tokens");
  });

  it("stream: cached tokens ride on the last chunk", async () => {
    const chunks = [
      { id: "c1", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: "Ok." } }], usage: null },
      {
        id: "c1",
        object: "chat.completion.chunk",
        choices: [],
        usage: { prompt_tokens: 10000, completion_tokens: 3, prompt_tokens_details: { cached_tokens: 8192 } },
      },
    ];
    const { observations, client } = await observed(() => sseResponse(chunks), "openai");
    const stream = await client.chat.completions.create({ ...ask, stream: true, stream_options: { include_usage: true } });
    for await (const _ of stream) void _;
    await settle();
    expect(observations[0]).toMatchObject({ input_tokens: 10000, cached_input_tokens: 8192 });
  });

  it("openai stream without usage sends no cache fields", async () => {
    const chunks = [
      { id: "c1", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: "Ok." } }], usage: null },
    ];
    const { observations, client } = await observed(() => sseResponse(chunks), "openai");
    const stream = await client.chat.completions.create({ ...ask, stream: true });
    for await (const _ of stream) void _;
    await settle();
    expect(observations).toHaveLength(1);
    expect(observations[0]).not.toHaveProperty("cached_input_tokens");
    expect(observations[0]).not.toHaveProperty("cache_write_tokens");
  });
});

function fakeTransport() {
  const observations: Obs[] = [];
  const fetchImpl: typeof fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : (input as URL).toString();
    if (url.includes("sdk-token/exchange")) return jsonResponse(200, { token: "tok", expires_in: 900 });
    if (url.includes("/api/inference-proxy/observation")) {
      observations.push(JSON.parse(init?.body as string));
      return new Response(null, { status: 202 });
    }
    return new Response(null, { status: 404 });
  };
  const transport = new ObservationTransport({ tenantId: "t-1", baseUrl: "http://api.local", apiKey: "k", fetchImpl });
  return { transport, observations };
}
const flush = async () => {
  for (let i = 0; i < 30; i++) await Promise.resolve();
};

describe("bedrock converse cache fields", () => {
  // Shape from AWS's Converse reference and prompt-caching guide (read 17 Dec 2026):
  // inputTokens counts only the non-cached tokens, so the total is the sum of the three.
  async function converse(usage: Record<string, number>) {
    const { transport, observations } = fakeTransport();
    const middlewares: Array<(next: any, ctx: any) => (args: any) => Promise<any>> = [];
    const client = {
      config: { serviceId: "Bedrock Runtime" },
      middlewareStack: {
        add: (m: any) => middlewares.push(m),
        identify: () => [],
      },
    };
    bedrockProvider.install(client as any, transport, null, null, null);
    const handler = middlewares[0]!(async () => ({ output: { output: { message: {} }, usage } }), {
      commandName: "ConverseCommand",
    });
    await handler({ input: { modelId: "us.anthropic.claude-sonnet-4-6" } });
    await flush();
    return observations[0]!;
  }

  it("adds reads and writes to inputTokens", async () => {
    const obs = await converse({
      inputTokens: 50,
      outputTokens: 20,
      totalTokens: 10070,
      cacheReadInputTokens: 9000,
      cacheWriteInputTokens: 1000,
    });
    expect(obs).toMatchObject({ input_tokens: 10050, cached_input_tokens: 9000, cache_write_tokens: 1000 });
  });

  it("leaves the keys off when none are reported", async () => {
    const obs = await converse({ inputTokens: 50, outputTokens: 20, totalTokens: 70 });
    expect(obs.input_tokens).toBe(50);
    expect(obs).not.toHaveProperty("cached_input_tokens");
    expect(obs).not.toHaveProperty("cache_write_tokens");
  });
});

describe("vertex cached content", () => {
  it("reports cachedContentTokenCount; promptTokenCount unchanged", async () => {
    const { transport, observations } = fakeTransport();
    const client = {
      vertexai: true,
      models: {
        generateContent: vi.fn(async () => ({
          text: "4",
          usageMetadata: { promptTokenCount: 1000, candidatesTokenCount: 17, cachedContentTokenCount: 600 },
        })),
        generateContentStream: vi.fn(async () => (async function* () {})()),
      },
    };
    vertexProvider.install(client, transport, null, null, null);
    await client.models.generateContent({ model: "gemini-2.0-flash", contents: "hi" });
    await flush();
    expect(observations[0]).toMatchObject({ input_tokens: 1000, cached_input_tokens: 600 });
    expect(observations[0]).not.toHaveProperty("cache_write_tokens");
  });
});

describe("bedrock InvokeModel with a Claude body", () => {
  // Bedrock sets the token-count headers on every InvokeModel response, and
  // AWS documents no cache split for them
  // (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html, read 17 Dec 2026).
  // So a Claude body that reports cache reads or writes wins over them.
  const HEADERS = { "x-amzn-bedrock-input-token-count": "50", "x-amzn-bedrock-output-token-count": "20" };
  async function invoke(output: Record<string, unknown>, headers?: Record<string, string>) {
    const { transport, observations } = fakeTransport();
    const middlewares: Array<(next: any, ctx: any) => (args: any) => Promise<any>> = [];
    const client = {
      config: { serviceId: "Bedrock Runtime" },
      middlewareStack: { add: (m: any) => middlewares.push(m), identify: () => [] },
    };
    bedrockProvider.install(client as any, transport, null, null, null);
    const handler = middlewares[0]!(async () => ({ output, response: headers ? { headers } : undefined }), {
      commandName: "InvokeModelCommand",
    });
    await handler({ input: { modelId: "us.anthropic.claude-sonnet-4-6", body: Buffer.from("{}") } });
    await flush();
    return observations[0]!;
  }
  const body = (usage: Record<string, number>) => ({ body: Buffer.from(JSON.stringify({ type: "message", usage })) });

  it("adds cache reads and writes to input_tokens and reports them", async () => {
    const obs = await invoke(body({ ...START, output_tokens: 20 }));
    expect(obs).toMatchObject({ input_tokens: 10050, cached_input_tokens: 9000, cache_write_tokens: 1000, output_tokens: 20 });
  });

  it("a body with no cache fields is counted as before", async () => {
    const obs = await invoke(body({ input_tokens: 50, output_tokens: 20 }));
    expect(obs.input_tokens).toBe(50);
    expect(obs).not.toHaveProperty("cached_input_tokens");
  });

  it("headers and a Claude body with cache: the body wins", async () => {
    const obs = await invoke(body({ ...START, output_tokens: 20 }), HEADERS);
    expect(obs).toMatchObject({ input_tokens: 10050, cached_input_tokens: 9000, cache_write_tokens: 1000, output_tokens: 20 });
  });

  it("headers and a Claude body that only wrote to the cache: the body wins", async () => {
    const obs = await invoke(
      body({ input_tokens: 50, cache_creation_input_tokens: 4000, output_tokens: 20 }),
      HEADERS,
    );
    expect(obs).toMatchObject({ input_tokens: 4050, cache_write_tokens: 4000, output_tokens: 20 });
    expect(obs).not.toHaveProperty("cached_input_tokens");
  });

  it("headers and a Claude body without cache: the headers, as before", async () => {
    const obs = await invoke(body({ input_tokens: 999, output_tokens: 999 }), HEADERS);
    expect(obs).toMatchObject({ input_tokens: 50, output_tokens: 20 });
    expect(obs).not.toHaveProperty("cached_input_tokens");
    expect(obs).not.toHaveProperty("cache_write_tokens");
  });

  it("headers and a non-Claude body: the headers, as before", async () => {
    for (const other of [
      { body: Buffer.from(JSON.stringify({ usage: { inputTokens: 999, outputTokens: 999, cacheReadInputTokens: 7 } })) },
      { body: Buffer.from(JSON.stringify({ prompt_token_count: 999, generation_token_count: 999 })) },
      { body: Buffer.from("not json") },
    ]) {
      const obs = await invoke(other, HEADERS);
      expect(obs).toMatchObject({ input_tokens: 50, output_tokens: 20 });
      expect(obs).not.toHaveProperty("cached_input_tokens");
    }
  });

  it("the caller still reads the body after the SDK has", async () => {
    const out = body({ ...START, output_tokens: 20 });
    await invoke(out, HEADERS);
    expect(JSON.parse(Buffer.from(out.body).toString("utf8")).usage.cache_read_input_tokens).toBe(9000);
  });
});
