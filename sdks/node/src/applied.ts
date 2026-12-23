/**
 * Applied-mode wiring — Layer 2.
 *
 * When the customer opts into applied mode, the SDK routes every inference
 * request through the TensorCost inference-proxy instead of directly to the
 * upstream AI provider. The proxy decides per-request whether to re-route
 * or pass through unchanged; the SDK doesn't make that call.
 *
 * The mechanism is straightforward: at `wrap()` time we read the
 * provider's original baseURL and auth from the client, permanently
 * redirect the client's baseURL to the proxy endpoint, and inject two
 * custom headers the proxy expects:
 *
 *   x-tc-provider-url   — the original provider base URL
 *   x-tc-provider-auth  — the auth header value to forward upstream
 *
 * Both the OpenAI SDK and the Anthropic SDK expose `baseURL` and
 * `defaultHeaders` as first-class properties, so we can set them
 * without monkey-patching the HTTP layer.
 *
 * Bedrock is not supported in v1. The AWS SDK uses SigV4 signing on
 * regional endpoints and doesn't expose baseURL / defaultHeaders in
 * the same shape. Passing a Bedrock-shaped client with appliedMode=true
 * throws `TensorCostConfigError` at wrap time.
 *
 * Observe-only telemetry (the 0.2.x substrate) continues to fire
 * after every call regardless of this setting.
 */

import { TensorCostConfigError } from "./config.js";

/** Proxy chat-completions path — fixed in v1. */
const PROXY_PATH = "/api/inference-proxy/v1/chat/completions";

/**
 * Client shapes we understand. All detection is duck-typed; no import
 * of the actual openai or @anthropic-ai/sdk packages.
 */

/** Header value the proxy expects for OpenAI + Azure OpenAI. */
function bearerAuth(apiKey: string): string {
  return `Bearer ${apiKey}`;
}

/** Header value the proxy expects for Anthropic. */
function anthropicAuth(apiKey: string): string {
  return `x-api-key ${apiKey}`;
}

/**
 * Read the original baseURL from a duck-typed client. Both the OpenAI
 * and Anthropic SDKs expose a `baseURL` string property on the client
 * instance (the actual HTTP origin, e.g. "https://api.openai.com/v1").
 * Returns null when the property is absent or not a string.
 */
function readBaseUrl(client: Record<string, unknown>): string | null {
  const raw = client["baseURL"];
  if (typeof raw === "string" && raw.length > 0) {
    return raw.replace(/\/+$/, "");
  }
  return null;
}

/**
 * Read the API key from the client. OpenAI SDK exposes `client.apiKey`;
 * Anthropic SDK exposes `client.apiKey` too. Returns null when absent.
 */
function readApiKey(client: Record<string, unknown>): string | null {
  const raw = client["apiKey"];
  return typeof raw === "string" && raw.length > 0 ? raw : null;
}

/**
 * Detect whether this client looks like an Azure OpenAI client (the
 * openai package's `AzureOpenAI` subclass). Azure uses `api-key` header
 * auth and a custom endpoint URL, so the auth value we forward differs
 * from vanilla OpenAI.
 *
 * Detection: Azure clients have an `azure` property set to true, OR
 * their baseURL contains `.openai.azure.com`.
 */
/** Hosts Azure serves OpenAI models from: classic, AI Services and AI Foundry. */
const AZURE_OPENAI_HOSTS = [".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com"];

function isAzureOpenAI(client: Record<string, unknown>): boolean {
  if (client["azure"] === true) return true;
  const ctor = (client as { constructor?: { name?: unknown } }).constructor;
  if (ctor && ctor.name === "AzureOpenAI") return true;
  const url = (readBaseUrl(client) ?? "").toLowerCase();
  let host = "";
  try {
    host = new URL(url).hostname;
  } catch {
    host = url;
  }
  return AZURE_OPENAI_HOSTS.some((h) => host.endsWith(h) || host.includes(h));
}

/**
 * The provider an OpenAI-shaped client really calls. An AzureOpenAI client
 * is an OpenAI subclass, so the wrapper used to report its calls as
 * "openai": Azure spend landed under OpenAI, a provider-scoped budget on
 * azure_openai never saw it, and it couldn't be paired with the Azure bill
 * line for the same call. Observations and the govern check now say
 * azure_openai; the proxy route is unchanged.
 */
export function openAiProviderFor(client: unknown): "openai" | "azure_openai" | "self_hosted_gpu" {
  if (client !== null && typeof client === "object" && SELF_HOSTED.has(client)) return "self_hosted_gpu";
  const c = (client && typeof client === "object" ? client : {}) as Record<string, unknown>;
  return isAzureOpenAI(c) ? "azure_openai" : "openai";
}

/** The region wrap()'s `region` option gave each Azure client. */
const REGION = new WeakMap<object, string>();

/** Records where an AzureOpenAI client's deployments run. */
export function markRegion(client: unknown, region: string): void {
  if (client !== null && typeof client === "object") REGION.set(client, region);
}

/** The region wrap() was given for this client, or null. */
export function regionOf(client: unknown): string | null {
  return client !== null && typeof client === "object" ? (REGION.get(client) ?? null) : null;
}

/** The clients wrap() was told call a server the customer runs (WrapOptions.selfHosted). */
const SELF_HOSTED = new WeakSet<object>();

/** Records that `client` calls a server the customer runs; its observations then say self_hosted_gpu. */
export function markSelfHosted(client: unknown): void {
  if (client !== null && typeof client === "object") SELF_HOSTED.add(client);
}

/**
 * The provider whose own API `url` is, or null. selfHosted is refused on
 * such a client: these hosts are never a server the customer runs, and a
 * call to one filed at $0 would hide what the provider bills for it. The
 * rule runs here, on the customer's machine; the address is not sent.
 */
export function providerApiOfUrl(url: string | null): string | null {
  if (url === null) return null;
  let host: string;
  try {
    host = new URL(url).hostname.toLowerCase();
  } catch {
    return null;
  }
  const is = (domain: string) => host === domain || host.endsWith(`.${domain}`);
  if (is("openai.com")) return "OpenAI";
  if (is("anthropic.com")) return "Anthropic";
  if (is("openai.azure.com") || is("cognitiveservices.azure.com") || is("services.ai.azure.com")) return "Azure OpenAI";
  if (/^bedrock(-runtime)?(-fips)?\.[a-z0-9-]+\.amazonaws\.com$/.test(host)) return "AWS Bedrock";
  if (/^(?:(?:[a-z0-9-]+-)?aiplatform|aiplatform\.[a-z]+\.rep)\.googleapis\.com$/.test(host)) return "Google Vertex AI";
  if (host === "generativelanguage.googleapis.com") return "the Gemini API";
  for (const [domain, vendor] of PAID_VENDOR_HOSTS) {
    if (is(domain)) return vendor;
  }
  return null;
}

/**
 * Other inference vendors' own hosts. Each bills the call under the
 * customer's account with it, so a client that calls one is not calling the
 * customer's own server. The same domains TensorCost treats as a third
 * party's (contracts THIRD_PARTY_INFERENCE_HOSTS); keep the two in step.
 */
const PAID_VENDOR_HOSTS: ReadonlyArray<readonly [string, string]> = [
  ["groq.com", "Groq"],
  ["together.xyz", "Together AI"],
  ["together.ai", "Together AI"],
  ["fireworks.ai", "Fireworks AI"],
  ["replicate.com", "Replicate"],
  ["deepinfra.com", "DeepInfra"],
  ["perplexity.ai", "Perplexity"],
  ["mistral.ai", "Mistral"],
  ["openrouter.ai", "OpenRouter"],
  ["anyscale.com", "Anyscale"],
  ["cohere.com", "Cohere"],
  ["cohere.ai", "Cohere"],
  ["x.ai", "xAI"],
  ["deepseek.com", "DeepSeek"],
  ["cerebras.ai", "Cerebras"],
  ["sambanova.ai", "SambaNova"],
  ["ai21.com", "AI21"],
];

/**
 * Azure OpenAI uses an `api-key` header rather than `Authorization: Bearer`.
 * The proxy forwards `x-tc-provider-auth` verbatim as the upstream auth
 * header, so we need to format it as the proxy expects: "api-key <value>".
 *
 * Note: The proxy currently only supports `Authorization` and `api-key`
 * style headers. This value is forwarded in the `x-tc-provider-auth`
 * header and then sent by the proxy as the upstream Authorization.
 */
function azureAuth(apiKey: string): string {
  return `api-key ${apiKey}`;
}

/**
 * Check a client can be used in applied mode. Called once by `wrap()`.
 *
 * Since 1.5.0 it changes nothing on the client (see the note at the end);
 * the wrapper sends the proxied call itself with the values from
 * `providerTarget()`.
 *
 * @param client   - The customer's AI SDK client (duck-typed).
 * @param proxyUrl - The TensorCost proxy base URL (already stripped of trailing slash).
 * @param provider - "openai" | "anthropic", as detected by detectProvider().
 *
 * @throws TensorCostConfigError
 *   - If the client doesn't expose `baseURL` (can't determine the original
 *     provider URL to forward in `x-tc-provider-url`).
 *   - If the client doesn't expose `apiKey` (can't build `x-tc-provider-auth`).
 *   - If the provider is "bedrock" (not yet supported in v1).
 */
export function installAppliedMode(
  client: unknown,
  proxyUrl: string,
  provider: "openai" | "anthropic",
  scope?: {
    application?: string | null;
    tags?: string[];
    customer?: string | null;
    feature?: string | null;
    teamId?: string | null;
  },
): void {
  if (provider as string === "bedrock") {
    // Bedrock uses SigV4 signing on regional HTTPS endpoints. The AWS
    // SDK does not expose baseURL / defaultHeaders in the same shape,
    // so we can't intercept the request path in v1. Pass-through-only
    // mode is the correct posture; applied mode for Bedrock is a
    // follow-up workstream.
    throw new TensorCostConfigError(
      "TensorCost applied mode is not yet supported for AWS Bedrock clients. " +
        "Set appliedMode: false to continue with observe-only mode, or use " +
        "an OpenAI / Anthropic client.",
    );
  }

  const c = client as Record<string, unknown>;

  const originalBaseUrl = readBaseUrl(c);
  if (!originalBaseUrl) {
    throw new TensorCostConfigError(
      "TensorCost applied mode requires a client with a readable `baseURL` " +
        "property (the original provider endpoint). The client passed to " +
        "wrap() does not expose one.",
    );
  }

  const apiKey = readApiKey(c);
  if (!apiKey) {
    throw new TensorCostConfigError(
      "TensorCost applied mode requires a client with a readable `apiKey` " +
        "property to forward provider auth. The client passed to wrap() does " +
        "not expose one.",
    );
  }

  // Nothing on the client is changed. Until 1.5.0 this rewrote
  // `client.baseURL` to the proxy and replaced `client.defaultHeaders` with
  // a plain object. openai@4 has `defaultHeaders()` as a method, so every
  // call that reached the client's own request path (the fail-open
  // fallback, and every call below steer) died with "this.defaultHeaders is
  // not a function"; and the fallback, when it worked, went to the proxy
  // URL rather than the provider. The SDK sends the proxied call itself, so
  // the client only needs to be read, and `providerTarget()` reads it per
  // call so a rotated key is picked up.
  void scope;
}

function providerAuthFor(
  c: Record<string, unknown>,
  provider: "openai" | "anthropic",
  apiKey: string,
): string {
  if (provider === "anthropic") return anthropicAuth(apiKey);
  if (isAzureOpenAI(c)) return azureAuth(apiKey);
  return bearerAuth(apiKey);
}

/**
 * The provider base the proxy expects in `x-tc-provider-url`: the client's
 * base URL without a trailing API version. The proxy appends the versioned
 * path itself (`/v1/chat/completions`), so openai-node's default baseURL,
 * "https://api.openai.com/v1", has to go as "https://api.openai.com"; sent
 * as is, the proxy asked for /v1/v1/chat/completions and every route-mode
 * call from a default `new OpenAI()` came back 404 (1.7.0). The Python SDK
 * has always stripped it (`openai_provider_base_url`), with the same rule:
 * only a final `/v<digits>` goes, so an Azure deployment path stays whole
 * and Azure's `/openai/v1` becomes `/openai`.
 */
export function providerBaseUrl(url: string): string {
  return url.replace(/\/+$/, "").replace(/\/v\d+$/, "");
}

/**
 * Where the proxy should forward this client's call: the client's own base
 * URL and its auth, formatted for `x-tc-provider-url` / `x-tc-provider-auth`.
 *
 * A client that already carries those as plain `defaultHeaders` entries
 * (callers who set them by hand) keeps them, the URL normalised the same way.
 */
export function providerTarget(
  client: unknown,
  provider: "openai" | "anthropic",
  defaultUrl: string,
): { providerUrl: string; providerAuth: string } {
  const c = (client && typeof client === "object" ? client : {}) as Record<string, unknown>;
  const dh = c["defaultHeaders"];
  const manual =
    dh && typeof dh === "object" && !Array.isArray(dh) ? (dh as Record<string, unknown>) : {};
  const manualUrl = typeof manual["x-tc-provider-url"] === "string" ? manual["x-tc-provider-url"] : null;
  const manualAuth =
    typeof manual["x-tc-provider-auth"] === "string" ? manual["x-tc-provider-auth"] : null;
  const apiKey = readApiKey(c);
  return {
    providerUrl: providerBaseUrl(manualUrl ?? readBaseUrl(c) ?? defaultUrl),
    providerAuth: manualAuth ?? (apiKey ? providerAuthFor(c, provider, apiKey) : ""),
  };
}

export const PROXY_PATH_SUFFIX = PROXY_PATH;

export const __test__ = {
  readBaseUrl,
  readApiKey,
  isAzureOpenAI,
  bearerAuth,
  anthropicAuth,
  azureAuth,
};
