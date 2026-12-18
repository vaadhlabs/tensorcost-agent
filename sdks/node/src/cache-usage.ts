/**
 * Prompt-cache accounting. The observation's `input_tokens` counts everything
 * the model read; `cached_input_tokens` (read from the cache) and
 * `cache_write_tokens` (written to it) are parts of it. A count is sent only
 * when the provider reported a positive one, so a call that cached nothing
 * carries neither key.
 */

/** A cache token count worth sending: a positive integer, else null. */
export function cacheCount(v: unknown): number | null {
  return typeof v === "number" && Number.isInteger(v) && v > 0 ? v : null;
}

/**
 * Input for a provider whose input count leaves cache tokens out (Anthropic's
 * `input_tokens`, Bedrock Converse's `inputTokens`): the sum of all three.
 */
export function inputWithCache(
  input: number | null,
  cachedInput: number | null,
  cacheWrite: number | null,
): number | null {
  if (cachedInput === null && cacheWrite === null) return input;
  return (input ?? 0) + (cachedInput ?? 0) + (cacheWrite ?? 0);
}

/** `cached_input_tokens` and `cache_write_tokens`, each absent when not reported. */
export function cacheFields(u: {
  cachedInput?: number | null;
  cacheWrite?: number | null;
} | null | undefined): { cached_input_tokens?: number; cache_write_tokens?: number } {
  const out: { cached_input_tokens?: number; cache_write_tokens?: number } = {};
  const read = cacheCount(u?.cachedInput);
  const write = cacheCount(u?.cacheWrite);
  if (read !== null) out.cached_input_tokens = read;
  if (write !== null) out.cache_write_tokens = write;
  return out;
}

const obj = (v: unknown): Record<string, unknown> | null =>
  v && typeof v === "object" ? (v as Record<string, unknown>) : null;

/** Anthropic usage: reads and writes are outside `input_tokens`. */
export function anthropicCache(u: Record<string, unknown>): { cachedInput: number | null; cacheWrite: number | null } {
  return {
    cachedInput: cacheCount(u["cache_read_input_tokens"]),
    cacheWrite: cacheCount(u["cache_creation_input_tokens"]),
  };
}

/** OpenAI usage: `prompt_tokens_details.cached_tokens`, already inside `prompt_tokens`. */
export function openAiCachedInput(u: Record<string, unknown>): number | null {
  return cacheCount(obj(u["prompt_tokens_details"])?.["cached_tokens"]);
}

/**
 * Bedrock Converse usage. AWS's prompt-caching guide says: "When prompt
 * caching is enabled, the `inputTokens` field represents only the non-cached
 * input tokens ... total input tokens = inputTokens + cacheReadInputTokens +
 * cacheWriteInputTokens"
 * (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html;
 * fields: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_TokenUsage.html;
 * read 17 Dec 2026).
 */
export function bedrockCache(u: Record<string, unknown>): { cachedInput: number | null; cacheWrite: number | null } {
  return {
    cachedInput: cacheCount(u["cacheReadInputTokens"]),
    cacheWrite: cacheCount(u["cacheWriteInputTokens"]),
  };
}

/** Vertex usage metadata: `cachedContentTokenCount`, already inside `promptTokenCount`. */
export function vertexCachedInput(u: Record<string, unknown>): number | null {
  return cacheCount(u["cachedContentTokenCount"] ?? u["cached_content_token_count"]);
}
