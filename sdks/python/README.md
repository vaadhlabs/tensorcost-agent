# TensorCost SDK for Python

[![PyPI](https://img.shields.io/pypi/v/tensorcost.svg)](https://pypi.org/project/tensorcost/)
[![Python](https://img.shields.io/pypi/pyversions/tensorcost.svg)](https://pypi.org/project/tensorcost/)
[![license](https://img.shields.io/pypi/l/tensorcost.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Wrap your OpenAI, Anthropic, AWS Bedrock or Google Vertex AI client in one line, and every call shows up in [TensorCost](https://tensorcost.com): what it cost, which model, team, customer and agent it was for. Your code keeps calling the provider exactly as before.

When you want more than visibility, the same wrapper can enforce budgets and policies before a call goes out, and route calls to a cheaper model through the TensorCost proxy.

- **One line.** `wrap(client)` and nothing else changes.
- **Never in your way.** Telemetry is fire-and-forget. If TensorCost is slow or down, your call still goes through.
- **Metadata only.** Prompts and completions never leave your process.

## Install

```bash
pip install tensorcost
```

Python 3.9 or later. The only dependency is `httpx`.

## Quick start

```python
import os
from openai import OpenAI
from tensorcost import wrap

client = wrap(
    OpenAI(),
    api_key=os.environ["TENSORCOST_API_KEY"],
    tenant_id=os.environ["TENSORCOST_TENANT_ID"],
)

reply = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}],
)
```

Anthropic works the same way:

```python
from anthropic import Anthropic
from tensorcost import wrap

client = wrap(Anthropic())  # reads TENSORCOST_API_KEY and TENSORCOST_TENANT_ID

client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=256,
    messages=[{"role": "user", "content": "Hello"}],
)
```

### Your keys

In the TensorCost console:

- **Connect › API keys** creates the SDK key (`TENSORCOST_API_KEY`).
- **Connect › SDK setup** shows your tenant id (`TENSORCOST_TENANT_ID`).

The SDK trades the key for a short-lived token and refreshes it on its own.

## Configuration

Arguments passed to `wrap()` win over environment variables, which win over defaults.

| Environment variable | What it's for | Required |
|---|---|---|
| `TENSORCOST_API_KEY` | Your SDK key | Yes |
| `TENSORCOST_TENANT_ID` | Your tenant id | Yes |
| `TENSORCOST_BASE_URL` | TensorCost API (default `https://api.tensorcost.com`) | No |
| `TENSORCOST_PROXY_URL` | TensorCost proxy, for the `steer` and `route` layers | For `steer` / `route` |
| `TENSORCOST_ENVIRONMENT` | Environment tag on every call (`production`, `staging`, …) | No |
| `TENSORCOST_APPLICATION` | Application the calls belong to | No |
| `TENSORCOST_TAGS` | Comma-separated tags | No |
| `TENSORCOST_TEAM_ID` | Team the calls belong to | No |
| `TENSORCOST_AGENT_ID` / `TENSORCOST_WORKFLOW_ID` | Default agent and run | No |
| `TENSORCOST_AUTO_WORKFLOW_ID` | Set to `1` to give each wrapped client with an agent a fresh run id | No |
| `TENSORCOST_CUSTOMER` / `TENSORCOST_FEATURE` | Default customer and feature, for chargeback | No |
| `TENSORCOST_FLUSH_ON_EXIT` | Set to `0` to skip the drain at interpreter exit | No |
| `TENSORCOST_SPOOL_DIR` | Directory for the disk spool (off when unset) | No |

```python
client = wrap(
    OpenAI(),
    application="customer-support",
    tags=["tier:enterprise"],
)
```

Without a tenant id, `observe` warns once and sends nothing; `govern` and above raise `MissingConfigError` when you call `wrap()`.

## Control layers

How much TensorCost may do with a call is a ladder:

| Layer | Path | What happens |
|---|---|---|
| `off` | Direct | Nothing. The client comes back unwrapped. |
| `observe` | Direct | Telemetry only. **The default.** |
| `govern` | Direct | A metadata-only check before each call. Budgets, approved models, guardrails and compliance profiles can refuse it. |
| `steer` | Via proxy | The call goes through the TensorCost proxy, which can apply policy to it. |
| `route` | Via proxy | The proxy can send the call to another model under your routing policies. |

The layer you set is a ceiling, not a switch. TensorCost uses the lower of your `max_layer` and the layer published in the console (**Authority › Routing**), so you can turn control up or down without a deploy.

```python
client = wrap(
    OpenAI(),
    max_layer="route",
    proxy_url=os.environ["TENSORCOST_PROXY_URL"],
)
```

`steer` and `route` need a `proxy_url`; `wrap()` raises `MissingConfigError` without one. `govern` doesn't.

A sensible rollout is `observe`, then `govern`, then `route`, raising the console's layer only once each step looks right. A call at `route` only moves to another model when a routing policy for it is switched on; until then it goes to your provider unchanged, and the decision is recorded.

The SDK caches the console's layer for 30 seconds and never waits more than 250 ms for it. If TensorCost can't be reached for five minutes, it settles at `govern`: it keeps checking, and never raises itself to `route` on its own.

### Compliance profiles

When your workspace assigns compliance profiles (GDPR, HIPAA, PCI-DSS, the EU AI Act, data residency), the SDK enforces them at `govern` and above. Pattern detectors run inside your process before the provider is called, so a matched secret never leaves it and never reaches TensorCost. Set `team_id` to apply a team's profile.

## Attribution

Every call can say who and what it was for. Set defaults on `wrap()`, or per call with `with_meta()`:

```python
client = wrap(OpenAI(), agent_id="support-bot")

client.with_meta(workflow_id="ticket-48291", customer="acme", feature="ticket-triage").chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize this ticket"}],
)
```

| Field | Shows up as |
|---|---|
| `application`, `tags` | Spend by application and tag |
| `agent_id`, `workflow_id` | Agent runs and run caps |
| `customer`, `feature` | Cost per customer and feature |

`with_meta()` works on OpenAI and Anthropic clients. Bedrock and Vertex take the defaults set on `wrap()`.

## Reliability

If TensorCost is down, your call still reaches the provider. The SDK goes around TensorCost only when the call provably never reached the provider: TensorCost couldn't be reached at all (connection refused, DNS, a TLS handshake failure), the circuit is open, or TensorCost answered before forwarding (a 429 or 402 with no refusal in it, the proxy's or the gateway's own 503), or TensorCost couldn't connect to the provider itself (a 502 with `x-tc-upstream-error: provider_unreachable`, which the proxy has already retried once and doesn't retry again), and only while `fail_open_enabled` is on (the default). Anything TensorCost actually answers as a decision reaches your code as an error, and is never retried or sent around it.

A failure after the call may have reached the provider is never sent again, through TensorCost or around it: a timeout once the request was sent, a dropped connection, a 5xx the provider sent (marked `x-tc-error-origin: provider`, raised as the provider SDK's own error), any other 5xx TensorCost can't prove it sent before forwarding, and anything with `x-should-retry: false`. Those reach your code as the error, with `may_have_reached_provider` set to true, because resending could bill the call twice. Through 1.7.0 the SDK retried those and then called the provider directly, so one call could run up to six times.

- **Retries.** Only calls that provably never reached the provider are retried, with jittered backoff, honouring `Retry-After` on a 429. The admission check retries a bare 429 too, inside its 500 ms budget (see below).
- **Timeouts.** The check before a call is capped at 500 ms. Through the proxy, a call waits up to `timeout_s` (60 s).
- **Circuit breaker.** After three proxy failures in a row, calls go straight to the provider. Every 5 s one call probes the proxy with a single attempt, never retried: if it fails, that call goes to the provider at once and the circuit stays open for another 5 s. Once probes succeed calls go through the proxy again. A call never retries through a circuit that opened while it was running.
- **Streaming.** At `steer` and `route`, `stream=True` calls go straight to the provider (with `fail_open_enabled=False` they raise `MissingConfigError` instead).

```python
from tensorcost import RetryConfig, wrap

client = wrap(
    OpenAI(),
    max_layer="route",
    proxy_url=os.environ["TENSORCOST_PROXY_URL"],
    retry=RetryConfig(max_attempts=5, base_delay_ms=500.0, max_delay_ms=30_000.0),
    timeout_s=60.0,
    on_lifecycle_event=lambda e: print(e.kind, e.model),
)
```

Where calls must never go around TensorCost (a proxy inside your VPC, say), set `fail_open_enabled=False` and proxy failures raise instead.

Warnings go to the `tensorcost` logger.

### Unchecked calls, and when TensorCost is pacing you

A bare 429 from TensorCost (no refusal code in it) means TensorCost is pacing this process, not that it is down. Before 1.9.0 the govern layer treated it as an outage and let the call through, unrecorded. Now the admission check retries it inside its own 500 ms budget: after `Retry-After` when that fits, otherwise after a short jittered backoff, and every call to the same TensorCost waits out a `Retry-After` it has already been given rather than asking again. The proxy route already retried a 429 (`retry`, honouring `Retry-After`) before going around TensorCost. A bare 402 (the plan's request ceiling) is not retried.

If TensorCost is still pacing you when the budget or the retries run out, the fail mode applies exactly as for an outage. With `fail_open_enabled` on (the default) the call goes to the provider without a budget or governance check; with it off the call raises `TensorCostQuotaError` (govern) or `TensorCostProxyError` (route) and the provider is never called.

Every call that goes to the provider unchecked is recorded, whatever the reason:

- Its observation carries `decision_action: allow` and a `decision_reason`: `admit_throttled`, `admit_plan_limit` or `admit_unavailable` at govern; `proxy_throttled`, `proxy_plan_limit`, `proxy_unavailable` or `circuit_open` through the proxy.
- `on_fallback` fires with the same `reason`.
- A warning is logged per reason, at most once a minute, with how many calls went through.
- `unchecked_calls()` returns the count per reason since the process started.

```python
from tensorcost import unchecked_calls

# from a health check
counts = unchecked_calls()  # {"admit_throttled": 0, "proxy_throttled": 0, ...}
```

### Observation delivery

Observations are sent from background threads and never slow your call down. One that fails to send (a network error, a timeout, a 5xx, a 408 or a 429) waits in memory and is retried with backoff: 1 s, doubling to 60 s, with jitter, and `Retry-After` honoured on a 429. While TensorCost is unreachable only one request at a time probes it. Each retry resends the same body with the same `correlation_id`, and ingestion dedupes on it, so nothing is counted twice. A 4xx other than 408 and 429 (a 400, 401, 403 or 422, say) is not retried, since the same body would get the same answer: it is counted in `observation_stats().rejected` and logged once, then at most once a minute. An observation is given up on after an hour. When delivery recovers after an outage the SDK logs it once, and `observation_stats().delivered_after_retry` counts what was held back and then delivered.

Up to `max_buffered_observations` (10 000) or `max_buffered_bytes` (32 MiB) wait at once. Past that the oldest goes, with at most one warning a minute, and `observation_stats().dropped` counts it.

At interpreter exit an `atexit` hook spends up to 2 s sending what is queued. `atexit` runs on a normal exit and under servers that turn SIGTERM into a clean shutdown (gunicorn, uvicorn); a bare SIGTERM or SIGKILL skips it. Set `flush_on_exit=False` to turn the hook off.

With `spool_dir` set, observations that would otherwise be lost (the buffer was full, or they were still undelivered at exit) are written there as JSONL and sent on the next start. The directory is capped at `spool_max_bytes` (64 MiB) by deleting the oldest files. Processes can share one directory, and the format is the same as the Node SDK's.

```python
from tensorcost import observation_stats, wrap

client = wrap(OpenAI(), spool_dir="/var/lib/myapp/tensorcost")
# later, from a health check
stats = observation_stats()
print(stats.buffered, stats.dropped, stats.spooled)
```

## Errors

Every error is a `TensorCostError`. Refusals all extend `TensorCostRefusedError`, so one `except` covers them, including any refusal this version doesn't know by name:

| Error | When |
|---|---|
| `TensorCostBudgetHardCapError` | A budget's hard cap was reached. `retryable` is true when its spend isn't counted yet. |
| `TensorCostPeriodBudgetExceededError` | A daily or monthly cap was reached (`scope`, `period`, `cap_cents`, `spent_cents`). |
| `TensorCostRunBudgetExceededError` | A run reached its cap. |
| `TensorCostRunStoppedError` | Someone stopped the run. |
| `TensorCostModelGovernanceDeniedError` | The model isn't approved for this team. |
| `TensorCostGuardrailHardStopError` | A guardrail stopped the call. |
| `TensorCostComplianceDeniedError` | A compliance profile refused the call. |

```python
from tensorcost import TensorCostRefusedError

try:
    client.chat.completions.create(model="gpt-4o", messages=messages)
except TensorCostRefusedError as err:
    print("TensorCost refused the call:", err.code, err.reason)
    raise
```

A provider's own error (a bad request, say) reaches you as the provider SDK's error, as it would without TensorCost. Configuration problems raise `MissingConfigError` when you call `wrap()`.

## Serverless

`prewarm()` at import time fetches the token and the console's layer before the first request arrives, so the first call doesn't wait for them. A Lambda is frozen between invocations rather than exited, so the `atexit` drain never runs there: before the handler returns, call `flush_observations()`, which sends anything queued or waiting to retry. If TensorCost is unreachable it gives up after one attempt instead of using the whole timeout, and what is left goes out on a later invocation. It returns how many observations are still waiting (0 when everything landed).

```python
from tensorcost import flush_observations, prewarm, wrap

prewarm(max_layer="route")
client = wrap(OpenAI(), max_layer="route", proxy_url=os.environ["TENSORCOST_PROXY_URL"])

def handler(event, context):
    reply = client.chat.completions.create(model="gpt-4o-mini", messages=event["messages"])
    flush_observations(timeout_s=3.0)
    return reply.choices[0].message.content
```

## Supported providers

| Provider | Client | Layers | Calls |
|---|---|---|---|
| OpenAI | `openai` 1.x | `observe` to `route` | Chat, completions, embeddings, responses, streamed or not |
| Azure OpenAI | `openai` (`AzureOpenAI`) | `observe` to `route` | As OpenAI |
| Anthropic | `anthropic` | `observe`, `govern` | Messages, streamed or not |
| Claude on Bedrock | `anthropic` (`AnthropicBedrock`) | `observe`, `govern` | As Anthropic |
| Claude on Vertex AI | `anthropic` (`AnthropicVertex`) | `observe`, `govern` | As Anthropic |
| Claude in Microsoft Foundry | `anthropic` (`AnthropicFoundry`) | `observe`, `govern` | As Anthropic. Reported under Azure OpenAI, which is where Azure bills it |
| AWS Bedrock | `boto3` (`bedrock-runtime`) | `observe` | invoke_model, converse, and their streams |
| Google Vertex AI | `google-genai` (`vertexai=True`) | `observe` | generate_content, streamed or not |

Bedrock and Vertex sign requests inside their own SDKs, so they can't go through the proxy: `steer` and `route` raise `MissingConfigError`, and `govern` is accepted but not enforced yet (the SDK warns once). Anthropic at `steer` or `route` runs at `govern`. That includes Claude on Bedrock or Vertex through Anthropic's own clients, which is checked at `govern` and recorded under Bedrock or Vertex.

```python
import boto3
from tensorcost import wrap

bedrock = wrap(boto3.client("bedrock-runtime", region_name="us-east-1"))
```

### Your own model servers

If you run a model server yourself (vLLM, Ollama, LM Studio, your own endpoint on your own GPUs), you call it with the `openai` client and a `base_url` of your own. Tell TensorCost so when you wrap that client:

```python
from openai import OpenAI
from tensorcost import wrap

local = wrap(OpenAI(base_url="http://10.0.0.12:8000/v1", api_key="not-needed"), self_hosted=True)
```

Its calls are then recorded under your own GPUs at $0, with their tokens, team and application. Nobody bills a call to your own server. Its cost is the hardware, which your GPU fleet's cost already carries. Without `self_hosted` the same calls are recorded under OpenAI.

Only you can say a server is yours. The SDK doesn't work it out from the address, and it sends nothing about the address: a private host is often a gateway in front of a paid provider, and recording that at $0 would hide real spend. For the same reason `wrap()` raises `MissingConfigError` if you set `self_hosted` on a client that calls a provider's own API (`api.openai.com`, an Azure OpenAI resource, Bedrock, Vertex), or another paid vendor's (Groq, Together, OpenRouter and the like), or on a client that isn't the `openai` one.

A self-hosted client is observed only. TensorCost's proxy sends nothing to an address that isn't a provider's, so stops, caps and routing don't apply to those calls, whatever `max_layer` says. The SDK warns once if you asked for more.

### An Azure client under a profile that limits regions

```python
azure = wrap(AzureOpenAI(azure_endpoint=endpoint, api_version=version), max_layer="govern", region="swedencentral")
```

At govern, a compliance profile that limits regions (EU data residency, for example) refuses a call whose region it isn't told. An Azure address doesn't name its region, so `region` is how you tell it. Leave it out for a Global or Data Zone deployment, which can run in other regions: the profile then refuses the call. OpenAI's and Anthropic's own APIs name no region either, so a profile like that refuses their calls.

Claude called through `AnthropicBedrock` or `AnthropicVertex` needs no `region`: the SDK reads it from the client's address. A client pointed at your own gateway, or at Vertex's global endpoint, names no region there, so a profile like that refuses its calls. It refuses `AnthropicFoundry` calls too, because Claude in Microsoft Foundry runs as a Global or US Data Zone deployment.

## What's sent

Metadata only, never prompt or completion text:

- provider, model, operation, token counts, timings and status;
- the environment, application, tags, team, agent, run, customer and feature you set;
- the provider account the call was billed under, read from the provider's response: the Anthropic or OpenAI organization id, the Azure OpenAI resource, the Vertex project, or the AWS account when your credentials name it. Never your provider key.
- three short hashes of how the prompt opens (see below);
- inside an agent run, one short hash of what the call was about (see below).

TensorCost uses the account to match each call with the provider's own bill, so discounts and credits reach your cost figures.

### Prompt hashes

A support bot that sends the same 6,000-token policy ahead of every question pays the full input price for that policy on every call, unless the prompt is cached. To spot calls like these, the SDK sends a fingerprint of how each request opens: SHA-256 hashes of its first 4 KB, 16 KB and 64 KB, read in the order providers cache a prompt (tools, system prompt, messages). Calls whose hashes match share that opening, and TensorCost uses the matches to estimate what prompt caching would save you.

The text itself never leaves your process. A hash can't be turned back into the text, though anyone who already holds that exact text could compute the same hash. A prompt shorter than 4 KB sends an empty list, because it is too short to cache. Hashing runs after the response arrives and reads at most the first 64 KB, and a request the SDK can't read sends no hashes instead of failing the call.

A call with a run id (`workflow_id`) sends one more: a short code that comes out the same when the run makes the same call again, so TensorCost can notice an agent stuck in a loop. It is a hash of the newest message or tool result, and of the tool calls the model made just before it, or the model's reply when it called no tool. Ids, numbers and dates in a tool's result are left out, since those change on every retry. The run's id is mixed in, so the same prompt in two runs gives two different codes. As with the hashes above, someone who has the code and the run's id can confirm a guess at a very short message.

To turn both off:

```python
client = wrap(Anthropic(), prompt_hashes=False)
```

With it off, the SDK skips the hashing, not just the field.

## Learn more

- [SDK guide](https://docs.tensorcost.com/developer-tools)
- [TensorCost documentation](https://docs.tensorcost.com)
- [tensorcost.com](https://tensorcost.com)

## License

Apache-2.0
