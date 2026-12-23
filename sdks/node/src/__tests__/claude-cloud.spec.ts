/**
 * Claude called through @anthropic-ai/bedrock-sdk and
 * @anthropic-ai/vertex-sdk is reported under Bedrock and Vertex, with the
 * region in its address. The fakes carry those clients' base URLs, class
 * names and project field.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { claudeBillingUrl, claudeProviderFor, claudeRegionOf } from "../claude-host.js";
import * as anthropicProvider from "../providers/anthropic.js";
import type { Observation } from "../types.js";
import { FakeAPIPromise } from "./fake-api-promise.js";
import { defaultHardening } from "./test-harness.js";

const TENANT = "11111111-1111-1111-1111-111111111111";
const EU = "https://bedrock-runtime.eu-west-1.amazonaws.com";

class Anthropic {
  messages: { create: (args: unknown) => unknown } = { create: () => undefined };
  constructor(public baseURL: string, extra: Record<string, unknown> = {}) {
    Object.assign(this, extra);
  }
}
class AnthropicBedrock extends Anthropic {}
class AnthropicBedrockMantle extends Anthropic {}
class AnthropicVertex extends Anthropic {}
class AnthropicFoundry extends Anthropic {}
class AnthropicAws extends Anthropic {}
class AcmeClaude extends AnthropicBedrock {}

afterEach(() => vi.unstubAllGlobals());

describe("claudeProviderFor / claudeRegionOf", () => {
  it.each([
    [new Anthropic("https://api.anthropic.com"), "anthropic", null],
    [new AnthropicBedrock(EU), "bedrock", "eu-west-1"],
    [new AnthropicBedrock("https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com"), "bedrock", "us-gov-west-1"],
    [new AnthropicBedrock("https://vpce-0ab-1cd.bedrock-runtime.eu-central-1.vpce.amazonaws.com"), "bedrock", "eu-central-1"],
    [new AnthropicBedrockMantle("https://bedrock-mantle.us-east-1.api.aws/anthropic"), "bedrock", "us-east-1"],
    [new AnthropicVertex("https://europe-west1-aiplatform.googleapis.com/v1"), "vertex", "europe-west1"],
    [new AnthropicVertex("https://aiplatform.eu.rep.googleapis.com/v1"), "vertex", "eu"],
    [new AnthropicVertex("https://aiplatform.googleapis.com/v1"), "vertex", null],
    // A minified or plain client is told by its address.
    [new Anthropic(EU), "bedrock", "eu-west-1"],
    // Behind a gateway the class says the provider, and nothing says the region.
    [new AnthropicBedrock("https://llm.acme.internal", { awsRegion: "eu-west-1" }), "bedrock", null],
    [new AcmeClaude("https://llm.acme.internal"), "bedrock", null],
    [new AnthropicVertex("https://llm.acme.internal", { region: "europe-west1" }), "vertex", null],
    [new AnthropicFoundry("https://contoso.services.ai.azure.com/anthropic/"), "azure_openai", null],
    [new Anthropic("https://contoso.services.ai.azure.com/anthropic"), "azure_openai", null],
    [new AnthropicFoundry("https://llm.acme.internal"), "azure_openai", null],
    [new Anthropic("https://contoso.services.ai.azure.com.evil.example"), "anthropic", null],
    // Claude Platform on AWS is Anthropic's own service.
    [new AnthropicAws("https://aws-external-anthropic.us-east-1.api.aws"), "anthropic", null],
    [new Anthropic("https://bedrock-runtime.eu-west-1.amazonaws.com.evil.example"), "anthropic", null],
    [{ messages: {} }, "anthropic", null],
  ])("%o is %s in %s", (client, provider, region) => {
    expect(claudeProviderFor(client)).toBe(provider);
    expect(claudeRegionOf(client)).toBe(region);
  });

  it("names a Vertex client's project once the client knows it", () => {
    const client: any = new AnthropicVertex("https://aiplatform.eu.rep.googleapis.com/v1", { projectId: null });
    expect(claudeBillingUrl(client)).toBeNull();
    client.projectId = "acme-prod";
    expect(claudeBillingUrl(client)).toBe("https://aiplatform.googleapis.com/v1/projects/acme-prod/");
  });
});

const BODY = { id: "msg_bdrk_01", type: "message", model: "claude-sonnet-4-5-20250929", usage: { input_tokens: 10, output_tokens: 5 } };

async function callThrough(client: any, headers: Record<string, string>, read: (p: any) => Promise<unknown> = (p) => p) {
  const observations: Observation[] = [];
  const admits: any[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: unknown, init: { body: string }) => {
    admits.push(JSON.parse(init.body));
    return new Response(null, { status: 204 });
  }));
  client.messages.create = () => {
    // The Vertex client learns its project from the credentials here.
    if ("projectId" in client) client.projectId = "acme-prod";
    const response = new Response(JSON.stringify(BODY), { headers: { "content-type": "application/json", ...headers } });
    return new FakeAPIPromise(Promise.resolve({ response, options: { stream: false } }));
  };
  anthropicProvider.install(client, { post: (o: Observation) => observations.push(o), getToken: async () => "tok" } as never, TENANT, null, null, defaultHardening({ maxLayer: "govern" }), null, null, null, null);
  await read(client.messages.create({ model: "eu.anthropic.claude-sonnet-4-5-20250929-v1:0", max_tokens: 1, messages: [] }));
  await vi.waitFor(() => expect(observations).toHaveLength(1));
  return { observation: observations[0]!, admit: admits[0] };
}

describe("a govern call", () => {
  it("on Bedrock is checked and recorded as Bedrock, under AWS's request id", async () => {
    const { observation, admit } = await callThrough(new AnthropicBedrock(EU), { "x-amzn-requestid": "req-1" });
    expect(admit).toMatchObject({ provider: "bedrock", regions: ["eu-west-1"], operation: "messages" });
    expect(observation).toMatchObject({ provider: "bedrock", provider_response_id: "req-1", input_tokens: 10, output_tokens: 5 });
  });

  it("on Bedrock keeps the request id when the caller only takes the raw response", async () => {
    const { observation } = await callThrough(new AnthropicBedrock(EU), { "x-amzn-requestid": "req-2" }, (p) => p.asResponse());
    expect(observation).toMatchObject({ provider: "bedrock", provider_response_id: "req-2", input_tokens: 10 });
  });

  it("on Bedrock never sends the msg_bdrk_ id, which no AWS record has", async () => {
    const { observation } = await callThrough(new AnthropicBedrock(EU), {});
    expect(observation.provider).toBe("bedrock");
    expect(observation).not.toHaveProperty("provider_response_id");
  });

  it("on Vertex is recorded as Vertex, under the project the client resolved", async () => {
    const { observation, admit } = await callThrough(new AnthropicVertex("https://europe-west1-aiplatform.googleapis.com/v1", { projectId: null }), {});
    expect(admit).toMatchObject({ provider: "vertex", regions: ["europe-west1"] });
    expect(observation).toMatchObject({ provider: "vertex", billing_account: "acme-prod", provider_response_id: "msg_bdrk_01" });
  });

  it("on Microsoft Foundry is recorded under the Azure resource, with the model that ran", async () => {
    const { observation, admit } = await callThrough(new AnthropicFoundry("https://contoso.services.ai.azure.com/anthropic/"), {});
    expect(admit.provider).toBe("azure_openai");
    expect(admit).not.toHaveProperty("regions");
    expect(observation).toMatchObject({
      provider: "azure_openai",
      billing_account: "contoso",
      response_model: "claude-sonnet-4-5-20250929",
      provider_response_id: "msg_bdrk_01",
    });
  });

  it("on Anthropic's own API is unchanged", async () => {
    const { observation, admit } = await callThrough(new Anthropic("https://api.anthropic.com"), { "anthropic-organization-id": "org-a", "x-amzn-requestid": "no" });
    expect(admit.provider).toBe("anthropic");
    expect(admit).not.toHaveProperty("regions");
    expect(observation).toMatchObject({ provider: "anthropic", billing_account: "org-a", provider_response_id: "msg_bdrk_01" });
  });
});
