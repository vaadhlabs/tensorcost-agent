/**
 * wrap(client, { selfHosted: true }): a client that calls a server the
 * customer runs (vLLM, Ollama) reports its calls as self_hosted_gpu, so
 * TensorCost files them under the customer's own GPUs at $0 and not under
 * OpenAI. The customer says so; the SDK never works it out from the host,
 * since a private address is often a gateway in front of a paid provider.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { wrap } from "../wrap.js";
import { ObservationTransport } from "../transport.js";
import { TensorCostConfigError } from "../errors.js";
import type { Observation } from "../types.js";

function openAiClient(baseURL: string) {
  return {
    baseURL,
    apiKey: "not-needed",
    defaultHeaders: {} as Record<string, string>,
    chat: {
      completions: {
        create: async (_args: unknown) => ({
          id: "chatcmpl-local-1",
          usage: { prompt_tokens: 900, completion_tokens: 300 },
        }),
      },
    },
  };
}

function anthropicClient() {
  return {
    baseURL: "http://10.0.0.12:8080",
    apiKey: "x",
    defaultHeaders: {} as Record<string, string>,
    messages: { create: async (_args: unknown) => ({ id: "msg_1", usage: { input_tokens: 1, output_tokens: 1 } }) },
  };
}

function spyOnTransport(): { posted: Observation[]; restore: () => void } {
  const posted: Observation[] = [];
  const original = ObservationTransport.prototype.post;
  ObservationTransport.prototype.post = function (obs: Observation) {
    posted.push(obs);
  };
  return { posted, restore: () => { ObservationTransport.prototype.post = original; } };
}

const base = { apiKey: "k", baseUrl: "http://localhost:1" };

afterEach(() => vi.restoreAllMocks());

describe("wrap() selfHosted", () => {
  it("reports the call as self_hosted_gpu, with its model and tokens", async () => {
    const { posted, restore } = spyOnTransport();
    try {
      const client = openAiClient("http://10.0.0.12:8000/v1");
      wrap(client, { ...base, selfHosted: true });
      await (client as any).chat.completions.create({ model: "qwen2.5-coder", messages: [] });
      expect(posted).toHaveLength(1);
      expect(posted[0]).toMatchObject({ provider: "self_hosted_gpu", model: "qwen2.5-coder", input_tokens: 900, output_tokens: 300 });
    } finally {
      restore();
    }
  });

  it("sends nothing about the host it called", async () => {
    const { posted, restore } = spyOnTransport();
    try {
      const client = openAiClient("http://vllm.internal.acme.example:8000/v1");
      wrap(client, { ...base, selfHosted: true });
      await (client as any).chat.completions.create({ model: "qwen2.5-coder", messages: [] });
      expect(JSON.stringify(posted[0])).not.toContain("acme.example");
      expect(posted[0]).not.toHaveProperty("billing_account");
    } finally {
      restore();
    }
  });

  it("without the option the same client is still reported as openai", async () => {
    const { posted, restore } = spyOnTransport();
    try {
      const client = openAiClient("http://10.0.0.12:8000/v1");
      wrap(client, base);
      await (client as any).chat.completions.create({ model: "qwen2.5-coder", messages: [] });
      expect(posted[0]!.provider).toBe("openai");
    } finally {
      restore();
    }
  });

  it.each([
    "https://api.openai.com/v1",
    "https://contoso.openai.azure.com/openai",
    "https://contoso.services.ai.azure.com/openai",
    "https://api.anthropic.com",
    "https://bedrock-runtime.us-east-1.amazonaws.com",
    "https://us-central1-aiplatform.googleapis.com/v1",
    "https://generativelanguage.googleapis.com/v1beta/openai",
    // Other paid vendors with an OpenAI-compatible API (review, Dec 22: these
    // were accepted, and their billed calls recorded at $0).
    "https://api.groq.com/openai/v1",
    "https://api.together.xyz/v1",
    "https://api.fireworks.ai/inference/v1",
    "https://openrouter.ai/api/v1",
    "https://api.mistral.ai/v1",
    "https://api.deepinfra.com/v1/openai",
    "https://api.perplexity.ai",
    "https://api.x.ai/v1",
    "https://api.deepseek.com",
    "https://api.cerebras.ai/v1",
    "https://api.sambanova.ai/v1",
    "https://api.ai21.com/studio/v1",
    "https://api.cohere.ai/compatibility/v1",
  ])("is refused on a client that calls a provider's own API: %s", (baseURL) => {
    expect(() => wrap(openAiClient(baseURL), { ...base, selfHosted: true })).toThrow(TensorCostConfigError);
    expect(() => wrap(openAiClient(baseURL), { ...base, selfHosted: true })).toThrow(/selfHosted/);
  });

  it("names the vendor it refused, and still takes a host that only looks like one", () => {
    expect(() => wrap(openAiClient("https://api.groq.com/openai/v1"), { ...base, selfHosted: true })).toThrow(/Groq/);
    // A label boundary, never a substring.
    const mine = openAiClient("https://notgroq.com.internal.example/v1");
    expect(() => wrap(mine, { ...base, selfHosted: true })).not.toThrow();
  });

  it("is refused on a client that isn't OpenAI-compatible", () => {
    expect(() => wrap(anthropicClient(), { ...base, selfHosted: true })).toThrow(/OpenAI-compatible/);
  });

  it("only observes, whatever layer was asked for, and says so once", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { posted, restore } = spyOnTransport();
    const saved = globalThis.fetch;
    const fetched: string[] = [];
    globalThis.fetch = (async (url: unknown) => {
      fetched.push(String(url));
      return new Response("{}", { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
    try {
      const client = openAiClient("http://10.0.0.12:8000/v1");
      wrap(client, { ...base, tenantId: "11111111-1111-1111-1111-111111111111", maxLayer: "route", proxyUrl: "https://proxy.tensorcost.example", selfHosted: true });
      // The client still points at the customer's server: nothing was put in its path.
      expect(client.baseURL).toBe("http://10.0.0.12:8000/v1");
      const out = await (client as any).chat.completions.create({ model: "qwen2.5-coder", messages: [] });
      expect(out.id).toBe("chatcmpl-local-1");
      expect(fetched.filter((u) => /admit|chat\/completions/.test(u))).toEqual([]);
      expect(posted[0]!.provider).toBe("self_hosted_gpu");
      expect(warn.mock.calls.map((c) => String(c[0])).filter((m) => m.includes("selfHosted"))).toHaveLength(1);
    } finally {
      globalThis.fetch = saved;
      restore();
    }
  });
});
