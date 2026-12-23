/**
 * wrap(client, { region }): where an AzureOpenAI client's deployments run,
 * sent on the govern check. An Azure address doesn't name its region, and a
 * compliance profile that limits regions refuses a call it can't place.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { admitRequest } from "../admit-client.js";
import { markRegion, regionOf } from "../applied.js";
import * as openaiProvider from "../providers/openai.js";
import { wrap } from "../wrap.js";
import { defaultHardening } from "./test-harness.js";

const base = { apiKey: "k", baseUrl: "http://localhost:1", tenantId: "11111111-1111-1111-1111-111111111111" };
const clientAt = (baseURL: string) => ({
  baseURL,
  apiKey: "k",
  defaultHeaders: {} as Record<string, string>,
  chat: { completions: { create: async (_args: unknown) => ({ id: "x" }) } },
});

afterEach(() => vi.restoreAllMocks());

describe("wrap() region", () => {
  it("is kept for an AzureOpenAI client", () => {
    const client = clientAt("https://contoso.openai.azure.com/openai");
    wrap(client, { ...base, region: " swedencentral " });
    expect(regionOf(client)).toBe("swedencentral");
  });

  it("is not kept for OpenAI's own API, and says so", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const client = clientAt("https://api.openai.com/v1");
    wrap(client, { ...base, region: "swedencentral" });
    expect(regionOf(client)).toBeNull();
    expect(warn.mock.calls.flat().join(" ")).toContain("region is only used on an AzureOpenAI client");
  });

  it.each([["swedencentral", ["swedencentral"]], [null, undefined]])("a govern call from a client marked %s sends regions %s", async (region, want) => {
    const bodies: any[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_url: unknown, init: { body: string }) => {
      bodies.push(JSON.parse(init.body));
      return new Response(null, { status: 204 });
    }));
    const client: any = { azure: true, chat: { completions: { create: async () => ({ id: "x" }) } } };
    if (region) markRegion(client, region);
    openaiProvider.install(client, { post: () => {}, getToken: async () => "tok" } as never, base.tenantId, null, null, defaultHardening({ maxLayer: "govern" }), null, null, null, null);
    await client.chat.completions.create({ model: "gpt-4o", messages: [] });
    vi.unstubAllGlobals();
    expect(bodies[0]).toMatchObject({ provider: "azure_openai", model: "gpt-4o" });
    expect(bodies[0].regions).toEqual(want);
  });

  it("admitRequest leaves an empty list out", async () => {
    const fetchImpl = vi.fn(async (_u: unknown, _i: { body: string }) => new Response(null, { status: 204 }));
    await admitRequest({ baseUrl: "http://t", bearerToken: "t", maxLayer: "govern", metadata: { provider: "azure_openai", model: "m", operation: "chat.completions", correlation_id: "c", regions: [] }, fetchImpl: fetchImpl as unknown as typeof fetch });
    expect(JSON.parse(fetchImpl.mock.calls[0]![1].body)).not.toHaveProperty("regions");
  });
});
