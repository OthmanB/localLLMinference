# LAN Inference Gateway

`lan-inference-gateway` gives LAN clients one OpenAI-compatible API while routing requests to independently configured `llama.cpp`, FreeToken, or vLLM backends. It does not load models, manage GPUs, or encode model-specific launch flags.

## Client contract

- `GET /healthz`: gateway process status.
- `GET /readyz`: configured backend health probes; uses the gateway bearer token when configured.
- `GET /metrics`: unauthenticated Prometheus text for bounded pool-routing counters.
- `GET /v1/models`: configured model IDs and their owning backend.
- `POST /v1/chat/completions`: OpenAI-compatible chat-completions request and response, including SSE streaming.

The first adapter is `openai`, which expects an upstream OpenAI-compatible `/v1/chat/completions` endpoint. Adding a non-compatible runtime means adding an adapter; clients and model routing remain unchanged.

## Install and run

```bash
cd /path/to/localLLMinference/lan-inference-gateway
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
export LAN_INFERENCE_BACKENDS='[
  {
    "name": "llama-cpp",
    "base_url": "http://127.0.0.1:8080",
    "models": ["qwen3.8-27b-q5-gpukv64"],
    "health_path": "/health"
  },
  {
    "name": "freetoken",
    "base_url": "http://127.0.0.1:1919",
    "models": ["qwen3.8-27b-nvfp4"],
    "health_path": "/health"
  }
]'
.venv/bin/lan-inference-gateway
```

For independent replicas of one model, keep the explicit model IDs on their
backends and configure the pooled public ID separately. Pool entries must name
existing backends; the limit applies independently to each replica. A pool
accepts one or more session headers (`session_headers`), checked in order; the
legacy single-value `session_header` is still supported. With several headers,
the first one present on the request wins, which lets clients that already send
a standard header (for example OpenCode's `X-Session-Id`) get affinity without a
custom header:

```bash
export LAN_INFERENCE_POOLS='[
  {
    "name": "qwen-atx-pool",
    "model": "qwen3.8-27b-atx-iq4xs-m-262144",
    "replicas": ["qwen_atx_gpu1", "qwen_atx_gpu2"],
    "session_headers": ["X-Inference-Session", "X-Session-Id"],
    "max_inflight": 1
  }
]'
```

The console command binds to `0.0.0.0:8088` for LAN use. Restrict it with a host firewall. To require a client bearer token, store the token in a separate environment variable and configure its name:

```bash
export LAN_GATEWAY_CLIENT_TOKEN='replace-with-a-random-secret'
export LAN_INFERENCE_CLIENT_API_KEY_ENV=LAN_GATEWAY_CLIENT_TOKEN
```

Backends can use their own bearer token without exposing it to clients:

```bash
export VLLM_UPSTREAM_TOKEN='replace-with-a-backend-secret'
```

Then add `"api_key_env": "VLLM_UPSTREAM_TOKEN"` to that backend object. Do not place secrets in `LAN_INFERENCE_BACKENDS`.

Two mutually exclusive Qwen profiles can be prepared on GPU 0: FreeToken for
short-context work, and llama.cpp for a native long-context window. See the
local runtime documentation for the selected backend. Configure only the
currently active profile as ready, and expose only this authenticated gateway
to the LAN.

## Routing and health

Singleton model IDs map exactly to one configured backend. Pool model IDs are
selected across healthy replicas: a request carrying a configured session header
is routed by deterministic rendezvous affinity, while requests without one use
the least-inflight replica with round-robin tie-breaking, so sequential traffic
spreads across the pool. A pinned saturated replica returns a retryable `503`
rather than spilling the session to another replica.

An unlisted model returns OpenAI-style `model_not_found` unless
`LAN_INFERENCE_DEFAULT_BACKEND` is explicitly configured. Configure explicit
IDs for predictable model selection. Inference responses include
`X-Inference-Replica`; cold health failover also includes
`X-Inference-Failover: true`.

Each backend's `health_path` defaults to `/health`. Set it to `null` when the upstream runtime has no suitable probe; `/readyz` will report that backend as `not_configured` and return `503` until a probe is configured.

A probe may also verify the response content, not just the status code. Add an optional `health_json` object to the backend; the probe then has to return an HTTP success whose body is a JSON object matching `health_json` as a strict typed subtree: every key in `health_json` must exist in the response with a strictly typed equal value (extra response keys are ignored, booleans never match numbers, integers never match strings or floats, and lists must have the same length with strictly typed elements). A successful response that fails the match reports the backend as `not_loaded` and keeps `/readyz` at `503`. Backends without `health_json` keep the status-code-only behavior:

```bash
export LAN_INFERENCE_BACKENDS='[
  {
    "name": "qwen4-strata",
    "base_url": "http://127.0.0.1:18081",
    "models": ["qwen4-35b-a3b-q4-strata-native"],
    "health_path": "/v1/status",
    "health_json": {
      "loaded": true,
      "model": "qwen4-35b-a3b-q4-strata-native",
      "context": { "native": 524288 },
      "concurrency": { "serving": 4 }
    }
  }
]'
```

```bash
curl http://gateway-host:8088/v1/models
curl http://gateway-host:8088/readyz -H 'authorization: Bearer replace-with-a-random-secret'
curl http://gateway-host:8088/metrics
curl http://gateway-host:8088/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3.8-27b-q5-gpukv64","messages":[{"role":"user","content":"Explain this error."}]}'
```

## Long-request admission

For a dedicated long-context backend, add an optional `cold_admission` object to the backend. A request whose estimated input length (message characters / 4, conservative) reaches `cold_min_input_tokens` takes an admission lease before dispatch: it is only sent upstream while the gateway holds fewer than `max_active_leases` leases, the bounded waiting queue (`queue_depth`) has a slot, and the upstream scheduler reports at most `dispatch_running_limit` running requests and none waiting. `cold_min_input_tokens: 0` gates every request, including short ones; shorter requests bypass admission entirely.

| key | default | meaning |
| --- | --- | --- |
| `metrics_url` | required | loopback URL of the upstream scheduler metrics; Strata's content-negotiated view is `/metrics?format=prometheus` |
| `target_model` | required | model the scheduler metrics are filtered by |
| `max_active_leases` | `3` | maximum leases the gateway holds for this backend |
| `dispatch_running_limit` | `2` | maximum upstream running requests at which a new request is dispatched |
| `cold_min_input_tokens` | `100000` | estimated input tokens at which a request takes a lease; `0` gates all requests |
| `poll_interval_seconds` | `1.0` | scheduler poll interval while queued |
| `queue_depth` | `3` | maximum requests waiting for a lease |
| `queue_timeout_seconds` | `900.0` | maximum time a request may wait for a lease |
| `upstream_timeout_seconds` | `600.0` | per-request upstream timeout for admitted requests |

The scheduler state is read from `vllm:num_requests_running` / `vllm:num_requests_waiting` samples labelled with `target_model`. The probe sends `Accept: text/plain`, so a runtime that serves its metrics content-negotiated (Strata's `/metrics`, JSON by default) answers with the Prometheus text view that carries vLLM's names.

Admitted responses carry `X-Inference-Admission: cN`, where `N` is the configured `dispatch_running_limit` (the legacy default dispatch limit of 2 reports `c2`), plus `X-Inference-Gateway-Admission-Wait-Ms` with the wait in the queue. A full queue returns a retryable `503 admission_queue_full`, a waited-out deadline `504 admission_queue_deadline_exceeded`, and a client that goes away before dispatch `499 request_cancelled`. Leases are released when the upstream response finishes or fails, including cancelled and failed streams.

## Verification

```bash
.venv/bin/pytest
```

The tests use an in-memory upstream transport. They validate singleton and
replica-pool routing, session affinity, saturation, failover, non-streaming and
streaming OpenAI response forwarding, gateway authentication, status-code and
strict-subtree (`health_json`) readiness probes, and the bounded
long-request admission gate (lease caps, queue overflow, zero-token threshold,
cancellation and stream-failure release) without requiring a local model runtime.

`/metrics` exposes pool counters with only `pool`, `replica`, and bounded
`reason` labels. It exports route decisions, affinity hits and misses,
saturation rejections, and cold failovers. Session IDs are never emitted as
metric labels or logs.
