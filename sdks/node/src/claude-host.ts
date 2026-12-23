/**
 * Where a Claude client's calls really go.
 *
 * AnthropicBedrock (@anthropic-ai/bedrock-sdk) and AnthropicVertex
 * (@anthropic-ai/vertex-sdk) have the plain Anthropic client's shape, so
 * their calls used to be reported as "anthropic": the spend sat under
 * Anthropic while AWS or Google sent the bill, a budget on Bedrock or
 * Vertex never saw it, and a compliance profile that limits regions refused
 * it because Anthropic's own API names none.
 *
 * AnthropicFoundry (@anthropic-ai/foundry-sdk) is Claude in Microsoft
 * Foundry. Azure bills it, against the Foundry resource, and LiteLLM and
 * the gateways file it as azure_openai, so this does too. It has no region:
 * Claude there is only a Global or US Data Zone deployment.
 *
 * The address decides, then the class name for a client pointed at a
 * gateway or a private name. AnthropicAws (Claude Platform on AWS) stays
 * "anthropic": Anthropic runs it, outside Bedrock.
 */
import { clientBaseUrl } from "./billing-account.js";

export type ClaudeProvider = "anthropic" | "bedrock" | "vertex" | "azure_openai";

const BEDROCK_HOSTS = [
  /^bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?$/,
  // An interface endpoint: vpce-0ab-1cd.bedrock-runtime.eu-west-1.vpce.amazonaws.com
  /^[a-z0-9-]+\.bedrock-runtime(?:-fips)?\.([a-z0-9-]+)\.vpce\.amazonaws\.com$/,
  /^bedrock-mantle\.([a-z0-9-]+)\.api\.aws$/,
];
const VERTEX_HOSTS = [
  /^([a-z0-9-]+)-aiplatform\.googleapis\.com$/,
  // The eu and us multi-regions.
  /^aiplatform\.([a-z]+)\.rep\.googleapis\.com$/,
];
/** Contracts azure-openai-host.ts: one resource label before the family. */
const AZURE_HOST = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:openai|cognitiveservices|services\.ai)\.azure\.com$/;
const VERTEX_GLOBAL_HOST = "aiplatform.googleapis.com";

const CLASS_PROVIDERS: Readonly<Record<string, ClaudeProvider>> = {
  AnthropicBedrock: "bedrock",
  AnthropicBedrockMantle: "bedrock",
  AnthropicVertex: "vertex",
  AnthropicFoundry: "azure_openai",
};

function hostOf(client: unknown): string {
  try {
    return new URL(clientBaseUrl(client) ?? "").hostname.toLowerCase();
  } catch {
    return "";
  }
}

function firstMatch(host: string, patterns: readonly RegExp[]): string | null {
  for (const p of patterns) {
    const m = p.exec(host);
    if (m) return m[1]!;
  }
  return null;
}

function providerOfClass(client: unknown): ClaudeProvider | null {
  try {
    // The chain, so a customer's own subclass is still its parent's provider.
    for (let p = Object.getPrototypeOf(client); p; p = Object.getPrototypeOf(p)) {
      const name: unknown = p.constructor?.name;
      if (typeof name === "string" && Object.hasOwn(CLASS_PROVIDERS, name)) return CLASS_PROVIDERS[name]!;
    }
  } catch {
    /* not a client we can read */
  }
  return null;
}

/** The provider an Anthropic-shaped client calls, on observations and the govern check. */
export function claudeProviderFor(client: unknown): ClaudeProvider {
  const host = hostOf(client);
  if (firstMatch(host, BEDROCK_HOSTS) !== null) return "bedrock";
  if (host === VERTEX_GLOBAL_HOST || firstMatch(host, VERTEX_HOSTS) !== null) return "vertex";
  if (AZURE_HOST.test(host)) return "azure_openai";
  return providerOfClass(client) ?? "anthropic";
}

/**
 * The region in the address the client sends to, or null: Vertex's global
 * endpoint runs anywhere, an Azure address names none, and a gateway's address says nothing. Never the
 * client's own region setting, which an overridden base URL can contradict.
 */
export function claudeRegionOf(client: unknown): string | null {
  const host = hostOf(client);
  return firstMatch(host, BEDROCK_HOSTS) ?? firstMatch(host, VERTEX_HOSTS);
}

/**
 * The URL that names the call's billing account (billing-account.ts). A
 * Vertex client's base URL has no project: the client adds it per request,
 * and may only learn it from its credentials on the first one, so read this
 * after the call. Built on the global host, since only the project is read
 * from it and the multi-region hosts aren't in that rule.
 */
export function claudeBillingUrl(client: unknown): string | null {
  if (claudeProviderFor(client) !== "vertex") return clientBaseUrl(client);
  try {
    const project = (client as { projectId?: unknown }).projectId;
    return typeof project === "string" && project
      ? `https://${VERTEX_GLOBAL_HOST}/v1/projects/${encodeURIComponent(project)}/`
      : null;
  } catch {
    return null;
  }
}
