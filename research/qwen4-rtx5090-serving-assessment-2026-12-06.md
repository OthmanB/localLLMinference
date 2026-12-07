# Qwen4-35B-A3B Strata Serving Assessment, Two RTX 5090 (2026-12-06)

> Pre-measurement serving assessment. The [measured capacity and speed report](qwen4-rtx5090-capacity-and-speed-2026-12-07.md)
> supersedes the memory forecasts and provisional runtime settings below. No permanent cutover was made.
> The selected four-slot integration and guarded commands are in the
> [migration runbook](../operations/qwen4-strata-4x512k-migration.md).
> Three-slot examples below are historical planning examples, not activation instructions.

Status: assessment only. No production edits, no code changes, no tests or
benchmarks were run for this document. Every performance figure is labeled
**measured** (with source) or **predicted** (inference, to be verified by the
cutover validation in section 9). Nothing here is a measurement on this host.

## 1. Scope and current state

Goal: replace the live Qwen3.8-27B vLLM TP2 stack on the two RTX 5090 GPUs
(32,607 MiB each, driver 610.43.03, sm_120) with the Strata Qwen4-35B-A3B
UD-IQ4_XS + DFlash2 runtime qualified on one RTX 3090, sized for three
independent 524,288-token sessions, with an optional profile of four
1,048,576-token sessions. Capacity, speed, and concurrency only; no
agentic-quality campaign.

Live state on this host (observed 2026-12-06):

| Item | Value |
| --- | --- |
| Private backend | `ai-qwen3.8-vllm-tp2.service`, vLLM 0.29.1rc1.dev438, `127.0.0.1:18081`, model `qwen3.8-27b-q4-gpukv-native`, TP2, 262,144 ctx, `--max-num-seqs 3`, FP8 KV, Triton attention |
| Public gateway | `ai-qwen3.8-vllm-tp2-gateway.service`, `0.0.0.0:8080`; unauthenticated probes of `/readyz` and `/v1/models` returned HTTP 401 on 2026-12-07. Preserve the existing authentication policy and secrets. The older deployment record's unauthenticated policy is historical. |
| Admission | Gateway C<=2 cold admission: `max_active_leases=3`, `dispatch_running_limit=2`, `cold_min_input_tokens=100000`, `poll 1.0s`, `queue_depth=3`, `queue_timeout=900s`, `upstream_timeout=600s` (source: `operations/config/ai-qwen3.8-vllm-tp2-gateway.env`) |
| Gateway timeout | `LAN_INFERENCE_REQUEST_TIMEOUT_SECONDS=600`; `LAN_INFERENCE_POOLS=[]` |
| Exporter | `ai-qwen3.8-vllm-tp2-metrics.service` → `tools/ai_metrics_exporter.py` on port 9108, backend config from root-only `/etc/ai-server/ai-qwen3.8-vllm-tp2-metrics.env` |
| Monitors | `ai-qwen3.8-vllm-tp2-monitor@0/1.service` → `tools/qwen_gpu_monitor.py --url http://127.0.0.1:18081/health --gpu %i` |
| GPU memory | ~29,183 MiB (GPU 0) and ~28,386 MiB (GPU 1) in use by vLLM; both GPUs at 500 W limit via `nvidia-qwen3.8-gpu-policy.service` |
| Rollback assets | vLLM TP2 stack (live, untouched); `llama-qwen3.8-q4-native.service` + `ai-qwen3.8-q4-native-monitor.service` (installed, disabled) |
| Host RAM | 377 GiB total, ~243 GiB available (measured 2026-12-06); 192 CPUs |

The two Strata reference deployments already in this repository are the 3090
host's: `operations/systemd/strata-flash-512k.service` (Flash-Next, GPUs 0/1,
`--engine strata`, layer split, `parallel: 1`) and
`research/qwen4-35b-a3b-single-3090-512k-2026-12-05.md` (Qwen4 512K, the
configuration to port). Neither unit is installed on this host.

## 2. Reference runtime and its HTTP/OpenAI surface

Reference fork: [Noir-Lime/Strata](https://github.com/Noir-Lime/Strata) at
revision `9595b03181cfe61b9a12e88bf81e8e7fa7538711` (Strata 0.2.27 base,
Qwen4-specific: wide-batch verifier up to 128 rows, CUDA `q4_lite` paths, the
16Q:2KV / N=2048 Qwen4 DFlash2 drafter path, causal block attention; open
upstream PR `#7810`). A local clone at exactly that revision is at
`/home/michel/LLMs-tests/rtx5090-qwen4-bench/strata` (verified by `git rev-parse
HEAD`); all serve/engine citations below are from that tree.

The HTTP server is `python -m serve.server --engine strata --config <json>
--port <port>` (fork `terminal/serve/server.py`). Endpoints relevant to this
deployment:

| Endpoint | Behavior (fork evidence) |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat, SSE and non-stream. SSE emits `: keep-alive` comment lines while no token is ready, so an idle-streaming client keeps receiving bytes during a long prefill (`server.py` `_openai`). Supports `max_tokens`/`max_completion_tokens`, `stream`, `stream_options.include_usage`, `response_format` (json_object/json_schema, prompt-validated, no constrained decoding), `logprobs` (with `--batch`, `max_tokens=1` only), `tool_choice`, `stop`, `reasoning_effort`/`enable_thinking` via the Qwen4 dialect (levels `off/low/high/xhigh`, default `high`; `medium` maps to `high`) |
| `GET /v1/models`, `/models`, `/v1/models/{id}` | Lists the model with `max_model_len`/`context_length` = engine context; empty when unloaded |
| `GET /health`, `/api/health` | 200 JSON `{"status":"ok","max_context":...,"model":...,"loaded":bool,...}` — note it answers 200 even when the model is unloaded |
| `GET /v1/status` | `model`, `context`, `loaded`, and `concurrency.serving` = the engine's actual `batch_slots` (1 when one-at-a-time) |
| `GET /v1/telemetry` | Bounded v1 telemetry (slots, stages, queue, admission, devices); auth via `--api-key`/telemetry key when set |
| `GET /metrics` | **JSON by default; Prometheus text only when the request sends `Accept: text/plain` or `openmetrics`, or `?format=prometheus`** (`terminal/serve/prometheus.py` `wants_prometheus`) |
| `GET /metrics/prometheus` | Always text, native **`llamacpp:*` / `strata:*`** metrics. Uncached prompt tokens and cached tokens are disjoint counters. The separate `/metrics?format=prometheus` or `Accept: text/plain` view uses model-labelled **vLLM** names, including scheduler running/waiting counters and histograms. |
| `POST /slots/{id}?action=save|restore` | llama-server-style saved-conversation API (opt-in `--slot-save-path`) |
| `POST /load`, `/unload` | Manual load/unload; `/unload` returns 409 when busy |
| Errors | 400 invalid_request_error; 404 model_not_found (with `strict_model`, or a mismatched Strata-catalog ID); 409 model_busy; 429 `admission_full` (`Retry-After: 1`) when `--max-queue` is exceeded; 429 `queue_wait_timeout` when the engine queue deadline expires; 503 server error |

Concurrency model (fork `docs/BATCHING.md`, `docs/MULTI_GPU.md`, `server.py`):

- Default: one request at a time; the rest wait in the server's FIFO.
- `"parallel": N` in the run config (injected as engine `--batch N`; 2..8
  without a layer split, more per pipeline group with one) opens up to N batch
  slots that decode **together** — one token of each conversation per verify
  window. The engine may run fewer than asked; it reports the real count as
  `INFO batch_slots=N` in its log, and the server surfaces it in
  `GET /v1/status` `concurrency.serving`.
- Admissions are serialized: each new prompt is read one at a time through the
  prompt path; already-running slots decode between the prompt's
  `--prefill` chunks. A running request is moved into a batch slot when a
  second request arrives; a lone request returns to the solo path (shared
  drafter; batch slots run their own per-slot DFlash2 drafters by default —
  section 5).
- `--max-queue N` (0..4096) bounds the pending engine queue;
  `--queue-timeout S` (0.1..**600, hard CLI cap**) bounds the wait for the
  first engine turn, else 429. `--queue-timeout` requires `--max-queue`.
- Each batch slot is a conversation cache: a finished slot keeps its prompt,
  answer, and turn-boundary checkpoint; the next turn of that conversation is
  routed to the slot that holds its start; a new conversation takes an empty
  or least-recently-used slot. `--conversation-cache-mib` additionally parks
  completed conversations in RAM beyond the live slots.
- Two GPUs: `"gpu": [0,1]` + `"layer_split": "auto"` is **pipeline**
  parallelism (contiguous layer ranges; the last card runs the head and the
  drafter; `--trim-stage-weights` makes each card load only its own dense
  weights; each card keeps an expert cache for its own layers; host RAM holds
  the shared expert arena once). The layer split pays most when experts would
  otherwise run on the CPU pool.
- Per-slot memory cost (fork `docs/BATCHING.md`, **measured on an RTX 5090**
  with KV streaming): ~0.95 GiB VRAM per slot at 262K context, ~2.27 GiB at
  1M; each slot's full KV cache takes pinned host RAM (~1.6 GB at 128K,
  ~12.4 GiB at 1M).
- `--split-serve PREFILL,DECODE` (read prompt on one card, answer on the
  other) is **not** recommended on two identical cards and provides no
  concurrency; not used here.

3090-qualified Qwen4 512K run (measured, source:
`research/qwen4-35b-a3b-single-3090-512k-2026-12-05.md`; RTX 3090, sm_86 build
of this revision, UD-IQ4_XS trunk + IQ4_NL PLE table via direct I/O, Q4
DFlash2 drafter, 240 W cap, 8 CPU cores):

| Quantity | Value |
| --- | ---: |
| Uncached 520,063-token prefill | 2,505.6 tok/s, 207.6 s, TTFT 208.30 s |
| Decode | 160.6 tok/s (256-token greedy cap) |
| Peak VRAM (2 s sampling) | 23,348 MiB |
| GPU expert cache | 16.25 GiB, all 10,240 slots resident |
| Pinned host KV | 5.16 GiB (single 512K sequence) |
| Cached follow-up | reused 520,318 / new 2,379 tokens, TTFT 2.60 s, 163.6 tok/s |
| Process-tree PSS (short-prompt run, same allocation) | ~9.31 GiB |

Principal engine flags of that run (verbatim from the research doc):
`--expert-cache 10240 --ple-io direct --prefill 2048 --no-prefill-borrow
--max-context 524288 --kv int8 --kv-resident 65536 --draft dflash2
--draft-fallback none --draft-tap block-input --spec 6 --lookup-max-t 6
--draft-conf 0.35 --suffix-draft 0 --mmap-experts --ssd-experts
--conversation-cache-mib 4096 --conversation-cache-slots 8
--conversation-spill-mib 0`; environment
`STRATA_QWEN4_FAST=exact STRATA_SELECT_TWO_PASS=1 STRATA_KV_PREFETCH=1
STRATA_DEQUANT_WIDE=1 STRATA_DF2_ATTN_MODE=causal`.

Engine availability on this host (predicted-compatible, verify at cutover):
the fork's prebuilt release `v0.2.27-qwen4-fast` ships Linux x86_64 binaries
with cubins for sm_80/86/89/120 plus compute_120 PTX, CUDA 13 runtime
bundled, driver >= 580 required — this host runs 610.43.03 / sm_120
(fork `docs/QWEN4_FAST.md`). Alternatively build the pinned local clone with
`-DCMAKE_CUDA_ARCHITECTURES=120`. Model preparation artifacts (trunk-40 GGUF
from the UD-IQ4_XS pair via `qwen4_split_gguf.py`, expert pack via
`iq_pack.py`, PLE shard 2, uniform 40x256 expert profile via
`make_profile.py`, DFlash2 pack via `dflash2_pack.py`) are the parent's
engine/model preparation task; recipes are in `docs/QWEN4_35B.md` and
`docs/QWEN4_FAST.md` of the fork.

## 3. vLLM-specific cold-admission incompatibilities with Strata

The gateway's `ColdAdmissionController`
(`lan-inference-gateway/src/lan_inference_gateway/admission.py`) is
functionally portable to Strata; these are the exact incompatibilities:

1. **Prometheus text vs JSON under the default `Accept` header.** The gateway
   polls `metrics_url` with plain `httpx` (default `Accept: */*`). vLLM's
   `/metrics` always returns Prometheus text. Strata's `/metrics` returns
   **JSON** unless the request sends `Accept: text/plain`/`openmetrics` or
   `?format=prometheus` (`serve/prometheus.py` `wants_prometheus`). As
   configured today, every scheduler probe would fail to parse
   (`parse_scheduler_metrics` raises), the probe would count as
   `idle_probe_failed`, and no long request would ever dispatch. **Fix is
   config-only:** point `metrics_url` at `http://127.0.0.1:<port>/metrics?format=prometheus`
   (vLLM-named text; no auth when the server runs without `--api-key`). The
   gateway's URL validation only checks scheme/host/port, so a path or query
   string is accepted.
2. **`model_name` label must equal `target_model` exactly.** The parser
   requires `model_name="<target_model>"` in the label set of both
   `vllm:num_requests_running` and `vllm:num_requests_waiting`. Strata labels
   every metric with `model_name="<run-config model_name>"` (family default
   `qwen4-35b-a3b` when unset). Set the run config's `model_name` to the
   public model ID and use the same string for `target_model`.
3. **`waiting` semantics differ.** vLLM: sequences queued in the scheduler.
   Strata: `live.queued + live.waiting` (requests waiting for a slot or the
   engine control lines). The gate `running <= dispatch_running_limit and
   waiting == 0` still behaves sensibly — it blocks a new dispatch while the
   engine itself has queue waiters — but the numbers will not match vLLM
   history, so do not compare absolute values across runtimes.
4. **`running` includes prefill-only requests.** In vLLM, running means
   sequences in the continuous batcher. In Strata, a request reading its
   512K prompt counts as running while admissions are serialized. With
   `--parallel 3` and three long requests, the steady state is: all three in
   flight (the third dispatches while `running == 2`), the fourth queued in
   the gateway. Prefill is serialized inside the engine; decode is
   concurrent. This is a behavioral difference, not a config error.
5. **`/health` answers 200 even when the model is unloaded.** The gateway's
   `_probe_backend` treats any 200 on `health_path` as ready. Run Strata
   **without** `--lazy` so the engine loads at startup, and gate cutover
   acceptance on `GET /v1/status` `loaded: true` plus
   `concurrency.serving == 3` (section 9), not on `/health` alone.
6. **Exporter mapping, corrected during migration preparation.** Native
   `/metrics/prometheus` emits `llamacpp:*` and `strata:*`, not vLLM names.
   Configure `runtime: "strata"` and explicit `metrics_format: "strata"`.
   The prepared parser maps uncached prompt tokens, cached prompt tokens,
   generated tokens and completed requests separately, preserving honest
   cached-input accounting. Runtime labels no longer select this parser.
   Existing backends without an explicit format keep their previous behavior.
7. **Timeout limits (see section 7).** The vLLM stack qualified at 600 s
   upstream / 900 s queue because vLLM continuous batching bounds a single
   request's prefill by chunked prefill. Strata serializes cold prefill
   admissions, and its own `--queue-timeout` is hard-capped at 600 s, so the
   gateway's 600 s/900 s values are too tight for 512K-serialized and 1M
   workloads.

Non-incompatible notes: the gateway's `estimate_input_tokens`
(message characters / 4) and `request.is_disconnected()` cancel path are
runtime-neutral. The gateway's pool/session-affinity mechanism is unused in
the recommended design (section 5). The `ai_gateway_cold_admission_*` metrics
the exporter relays are gateway-owned and unaffected.

## 4. Model IDs

One identifier, used verbatim in four places:

1. Strata run config `model_name` — becomes the `model_name` label on all
   Strata metrics and the ID in `/v1/models`.
2. Gateway `LAN_INFERENCE_BACKENDS[*].models[0]` — the public model ID
   clients request.
3. Gateway `cold_admission.target_model` — must equal (1).
4. Exporter `AI_METRICS_BACKENDS[*].model` — must equal (1) for the
   normalized model label; the native source counters are unlabelled.

Proposed public ID: `qwen4-35b-a3b-q4-strata-native` (parent decides the
final string; if it differs, all four sites change together). Set
`"strict_model": true` in the run config so any mismatched ID is a 404
instead of a silent accept (without it, Strata accepts arbitrary client
placeholders). The gateway forwards the client's `model` field unchanged
(`ChatCompletionRequest` has `extra="allow"`), so no per-request mapping is
needed. Note for clients: the gateway validates `reasoning_effort` against
`none|low|medium|high|xhigh`; Qwen4 maps `medium`→`high` and `none`→off, and
does not accept `max` (400 at the engine if sent raw).

## 5. Concurrency design: true concurrent generation vs saved conversation caches

**True concurrency comes from batch slots, not from the conversation cache.**
`"parallel": 3` opens three engine slots that decode together (one token per
conversation per verify window); that is the only thing that makes three
512K sessions generate independently at the same time. The conversation cache
(slot retention + `--conversation-cache-mib` parking) only makes the *next
turn* of an existing session fast; it provides zero concurrency by itself.
Verification that slots are really active: engine log `INFO batch_slots=3`,
`/v1/status` `concurrency.serving == 3`, and `/metrics` JSON `live.slots`
showing three slots in reading/decoding states during a three-session load.

Topology for this host (leading candidate; selection provisional until the
section 9 matrix):

- **One engine, layer split across GPUs 0 and 1, `parallel: 3`** (primary
  512K profile). Matches the qualified 3090 engine configuration, reuses the
  production C<=2 gateway machinery, and needs no replica routing.
- Fourth session (optional): queues. Engine side `--max-queue 4
  --queue-timeout 600` (the CLI maximum) turns overload into clean 429s;
  gateway side `queue_depth=3` / `queue_timeout` bounds the wait before a 504.
- Alternatives for the measurement matrix (not pre-rejected):
  - Two data-parallel replicas (`--replicas 2`, one engine per GPU): the
    open risk is predicted per-card headroom — each 5090 would hold the
    whole 512K resident state (~23.3 GiB measured on the 3090 single-card
    run) plus per-slot overhead for 2 slots per replica — and one more
    moving part (replica router). Candidate if the single split engine
    cannot reach `batch_slots=3`.
  - `--split-serve 0,1`: excluded on structure — single-session
    prefill/decode pipeline, no concurrency; the fork's own docs mark it
    not recommended on two alike cards.
  - Gateway pool with `max_inflight=3` and no cold admission (the 3090
    host's Qwen4 pattern): the fourth concurrent request gets an immediate
    503 `pool_saturated` instead of a bounded queue; pools also cannot
    coexist with `cold_admission` on the same backend. Documented alternative
    only.

Session affinity: with a single engine there is nothing to route. The
gateway's `X-Inference-Session` rendezvous pools stay disabled
(`LAN_INFERENCE_POOLS=[]`, as today). Inside the engine, follow-up turns are
automatically routed to the slot holding the conversation; a new session
takes an empty slot, else the LRU one. No client-visible affinity header is
required.

DFlash2 under concurrency: per-slot DFlash2 drafters are **default-on** for
explicit `--draft dflash2` with `--batch >= 2` under `--serve`
(engine `generate.cpp`; `STRATA_BATCH_DF2=0` turns them off). On a layer
split, slot drafts run only in serial windows: the default two-card NVIDIA
layer split pipelines its groups, so slots decode undrafted there; adding
`--batch-groups 1` forces serial windows and enables one drafter per slot
(shared pack, own ring). Two candidate windowings, selection provisional
until the matrix:

- **Piped undrafted** (default groups; section 8.1 as written): slots decode
  one token per window without drafts; groups pipeline across the cards.
  In-source anchor (2-GPU layer split, 4 streams): pipelined groups 25-30 %
  faster than serial MTP windows (engine `generate.cpp` comment).
- **Serial drafted** (`--batch-groups 1`): all slots decode with their own
  DFlash2 drafter; windows run GPU-after-GPU. In-source anchor (2x A6000):
  +25 % / +9 % over no drafts at 2 / 3 active slots, level at 4 (fork
  `RESULTS-DF2MGPU.md` section 3, cited by the engine source).

A lone request keeps the shared solo-path drafter either way.

Reader/writer mitigation: with pipelined groups a new cold prompt read would
otherwise stop decoding slots (measured on 3x V100: writers 9-33 tok/s;
with `STRATA_PIPED_CONCURRENT=1`: writers 29-47 tok/s, reader 4.2-4.4K tok/s
— fork `docs/QWEN4_35B.md` §10-11, measured). Set `STRATA_PIPED_CONCURRENT=1`
in the engine `env`.

## 6. Capacity and memory budget

Measured anchors: 3090 single 512K sequence: 23,348 MiB peak VRAM (incl.
16.25 GiB expert cache), 5.16 GiB pinned host KV, ~9.31 GiB process-tree PSS
(short-prompt run). 5090 per-slot: 0.95 GiB VRAM @262K, 2.27 GiB @1M
(fork-measured, `--kv-resident` streaming); pinned RAM per slot 1.6 GB @128K,
12.4 GiB @1M (fork-measured).

**Predicted** budget for this host (layer split, experts resident on both
cards, int8 KV, `--kv-resident 65536`, UD-IQ4_XS; per-card base ≈ (16.25 +
(23.35 − 16.25)) / 2 ≈ 11.7 GiB plus ~1.5 GiB prompt-path buffers per card at
`--prefill 2048`, plus drafter ~0.8 GiB on the last card):

| Profile | VRAM per card (of 32,607 MiB) | Pinned host RAM | Notes |
| --- | ---: | ---: | --- |
| 3 × 512K slots | ~13.5–15 GiB (base + 3 × ~1.6 GiB slot state / 2 cards) | ~15.5–18 GiB (3 × 5.2–6.2 GiB 512K int8 KV) + expert arena + ~9 GiB process | Fits with >50 % per-card headroom |
| 4 × 1M slots | ~15–17 GiB | ~50–56 GiB (4 × 12.4–14 GiB 1M int8 KV) + arena + process | Fits in 377 GiB host RAM, but the pinned-KV DRAM traffic per decode step is the heat/bandwidth risk; requires the thermal soak of section 9 |

These are predictions from the cited anchors, not measurements on this host;
the cutover validation records actual `nvidia-smi` and `/proc/meminfo`
values. Host RAM heat: three 512K sessions touch ~16 GiB of pinned KV every
decode step; four 1M sessions ~50 GiB. If the 1M profile shows unacceptable
package power or temperature, reduce to three 1M slots or `--kv-resident
20480` (smaller GPU window, more streaming) — both are config-only changes.

## 7. Timeout limits at 512K and 1M

| Limit | Today (vLLM) | Strata requirement | Recommended |
| --- | ---: | --- | --- |
| Gateway `LAN_INFERENCE_REQUEST_TIMEOUT_SECONDS` | 600 | Applies to the non-admission path; must cover a 1M cold non-streaming request end-to-end | 1800 |
| Gateway `cold_admission.upstream_timeout_seconds` | 600 | Non-streaming long request must finish inside it. Admissions are serialized, so the in-flight third request's TTFT includes the first two full prefills; with the 3090 solo 512K prefill measured at 207.6 s and the 5090 rate unmeasured on this stack, 600 s is at risk for the third request and too tight for 1M | 1800 |
| Gateway `cold_admission.queue_timeout_seconds` | 900 | Fourth session waits for a free one of the three in-flight leases; a 1M fourth request can wait longer than 900 s | 1800 |
| Strata `--queue-timeout` | n/a | **Hard CLI cap 0.1–600 s**; a request waiting in the engine queue longer than this for its first engine turn gets 429 `queue_wait_timeout` with `Retry-After: 1` | 600 (maximum; paired with `--max-queue 4`) |
| Strata `--max-queue` | n/a | Bounds engine-side pending calls (`batch + max_queue`); above it: 429 `admission_full` | 4 |
| Streaming TTFT | 600 read | **Not a practical limit:** Strata's SSE keep-alive comments reset the httpx read timeout during prefill (predicted behavior of `aiter_bytes` against those comment lines; confirm with one observed long prefill) | unchanged |
| systemd `TimeoutStartSec` (backend) | 900 | Model load (≈25 GiB experts + 10.7 GiB PLE + drafter, warm page cache) predicted 1–5 min | 900 |
| Context fit | `--max-model-len 262144` | `--max-context 524288` (primary) / `1048576` (optional); a prompt alone that does not fit is 400; `fit_max_tokens` (default on) clamps `prompt + max_tokens` to the remaining context | 524288 / 1048576 |

Known RoPE caveat (measured behavior of the fork): the engine warns that
`--max-context` past the model's trained rotation value (262,144 in its
RoPE bookkeeping, `engine/src/program/generate.cpp`) runs without scaling
(the checkpoint metadata claims 1,048,576 native). The 3090 qualification
accepted that warning at 512K. This does not establish long-context
correctness; it is out of scope for a capacity/speed deployment.

## 8. Exact required configuration changes (proposed; installed at cutover)

No code changes are required. Gateway and exporter run unmodified.
Placeholder model paths below are finalized by the parent's model
preparation; the engine binary path follows the pinned-revision install.

### 8.1 Strata run config — `/etc/ai-server/qwen4-strata-512k.json` (0600)

```json
{
  "arch": "qwen4exp_q4_lite",
  "exe": "/opt/ai-server/strata-qwen4-9595b03/bin/strata",
  "model_name": "qwen4-35b-a3b-q4-strata-native",
  "gpu": [0, 1],
  "layer_split": "auto",
  "parallel": 3,
  "strict_model": true,
  "host": "127.0.0.1",
  "port": 18082,
  "open_browser": false,
  "reasoning_effort": "high",
  "log": "/var/log/ai-server/qwen4-strata-engine.log",
  "args": [
    "--pack", "<model-store>/qwen4-35b-a3b/UD-IQ4_XS/pack-trunk40",
    "--native", "<model-store>/qwen4-35b-a3b/UD-IQ4_XS/qwen4-35b-a3b-trunk40.gguf",
    "--native-dense-gguf", "<model-store>/qwen4-35b-a3b/UD-IQ4_XS/qwen4-35b-a3b-trunk40.gguf",
    "--ple-gguf", "<model-store>/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "--expert-profile", "<model-store>/qwen4-35b-a3b/expert-profile-40x256.bin",
    "--expert-cache", "10240",
    "--ple-io", "direct",
    "--prefill", "2048",
    "--no-prefill-borrow",
    "--max-context", "524288",
    "--kv", "int8",
    "--kv-resident", "65536",
    "--draft", "dflash2",
    "--draft-model", "<model-store>/qwen4-35b-a3b/df2-qwen4-q4.pack",
    "--draft-fallback", "none",
    "--draft-tap", "block-input",
    "--spec", "6",
    "--lookup-max-t", "6",
    "--draft-conf", "0.35",
    "--suffix-draft", "0",
    "--mmap-experts",
    "--ssd-experts",
    "--conversation-cache-mib", "4096",
    "--conversation-cache-slots", "8",
    "--conversation-spill-mib", "0",
    "--max-queue", "4",
    "--queue-timeout", "600"
  ],
  "env": {
    "STRATA_QWEN4_FAST": "exact",
    "STRATA_SELECT_TWO_PASS": "1",
    "STRATA_KV_PREFETCH": "1",
    "STRATA_DEQUANT_WIDE": "1",
    "STRATA_DF2_ATTN_MODE": "causal",
    "STRATA_PIPED_CONCURRENT": "1"
  }
}
```

Notes: `parallel: 3` is injected as engine `--batch 3` (do **not** also put
`--batch` in `args`; the serve refuses a saved `--batch` next to
`--parallel`). `host 127.0.0.1` keeps the backend loopback-only; the gateway
owns public 8080, as today. The 1M profile is the same file with
`--max-context 1048576`, `parallel: 4`, and `--kv-resident 65536` kept (or
reduced to 20480 if host RAM heat is unacceptable). `CUDA_DEVICE_ORDER` and
`CUDA_VISIBLE_DEVICES` are set in the unit (section 8.2), not here. The args
shown are the **piped undrafted** windowing arm (default `--batch-groups`);
the **serial drafted** arm adds `"--batch-groups", "1"` to `args`
(section 5) — which arm runs first is provisional until the matrix decides.

### 8.2 systemd units (new; drafted here, installed at cutover)

`operations/systemd/ai-qwen4-strata.service`:

```ini
[Unit]
Description=Private Qwen4-35B-A3B Strata 512K 3-slot backend
Wants=network-online.target nvidia-persistenced.service
After=network-online.target nvidia-persistenced.service nvidia-qwen3.8-gpu0-policy.service
Requires=nvidia-qwen3.8-gpu0-policy.service
Conflicts=ai-qwen3.8-vllm-tp2.service llama-qwen3.8-q4-native.service
StartLimitIntervalSec=300
StartLimitBurst=3

[Service]
Type=simple
User=michel
Group=michel
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
Environment=CUDA_VISIBLE_DEVICES=GPU-dfca3a7f-54b9-cc0a-a031-81f19c4430cf,GPU-8e28ecfd-fd2e-d821-49bf-70e324d8f9fe
Environment=PYTHONDONTWRITEBYTECODE=1
WorkingDirectory=/opt/ai-server/strata-qwen4-9595b03
ExecStart=/opt/ai-server/strata-qwen4-9595b03/.venv/bin/python -m serve.server --engine strata --config /etc/ai-server/qwen4-strata-512k.json --port 18082
Restart=on-failure
RestartSec=10
TimeoutStartSec=900
TimeoutStopSec=90
KillMode=control-group
LimitNOFILE=1048576
MemorySwapMax=0
UMask=0077

[Install]
WantedBy=multi-user.target
```

`ai-qwen4-strata-gateway.service`: same shape as
`ai-qwen3.8-vllm-tp2-gateway.service` (port 8080,
`PYTHONPATH=/home/michel/LLMs-tests/localLLMinference/lan-inference-gateway/src`,
uvicorn `lan_inference_gateway.app:app`), with
`EnvironmentFile=/etc/ai-server/ai-qwen4-strata-gateway.env`,
`After=ai-qwen4-strata.service`, `Requires=`/`BindsTo=`/`PartOf=`
`ai-qwen4-strata.service`, and `Conflicts=ai-qwen3.8-vllm-tp2-gateway.service`.

`ai-qwen4-strata-monitor@.service`: copy of
`ai-qwen3.8-vllm-tp2-monitor@.service` with
`--url http://127.0.0.1:18082/health` and the BindsTo/Requires/After
references retargeted to `ai-qwen4-strata.service` (the monitor script
`tools/qwen_gpu_monitor.py` needs no change).

`ai-qwen4-strata-metrics.service`: copy of
`ai-qwen3.8-vllm-tp2-metrics.service` with
`EnvironmentFile=/etc/ai-server/ai-qwen4-strata-metrics.env` and
`--state-path /var/lib/ai-qwen4-strata-metrics/cost-accounting-state.json`.

The legacy vLLM and Q4 unit files remain installed, unmodified, and are the
rollback targets (section 10).

### 8.3 Gateway environment — `/etc/ai-server/ai-qwen4-strata-gateway.env`

Copy the current gateway environment privately, preserving its authentication and secret settings,
then change only the non-secret entries below. Do not create an authentication-free replacement.

```ini
# Preserve existing client authentication and secret environment settings.
LAN_INFERENCE_REQUEST_TIMEOUT_SECONDS=1800
LAN_INFERENCE_BACKENDS='[{"name":"qwen4-strata","base_url":"http://127.0.0.1:18082","models":["qwen4-35b-a3b-q4-strata-native"],"health_path":"/health","cold_admission":{"metrics_url":"http://127.0.0.1:18082/metrics?format=prometheus","target_model":"qwen4-35b-a3b-q4-strata-native","max_active_leases":3,"dispatch_running_limit":2,"cold_min_input_tokens":100000,"poll_interval_seconds":1.0,"queue_depth":3,"queue_timeout_seconds":1800.0,"upstream_timeout_seconds":1800.0}}]'
LAN_INFERENCE_DEFAULT_BACKEND=qwen4-strata
LAN_INFERENCE_POOLS=[]
```

Differences from today's gateway env: new backend name/URL/model;
`metrics_url` switched to Strata's vLLM-compatible `/metrics?format=prometheus`
(incompatibility 3.1); `upstream_timeout_seconds` 600→1800 and
`queue_timeout_seconds` 900→1800 (section 7); `LAN_INFERENCE_REQUEST_TIMEOUT_SECONDS`
600→1800. Admission lease/dispatch/threshold values are unchanged (they match
the three-slot engine exactly).

### 8.4 Exporter environment — `/etc/ai-server/ai-qwen4-strata-metrics.env`

```ini
AI_SERVING_PROFILE=qwen4-strata-512k
AI_METRICS_BACKENDS={"qwen4_strata":{"url":"http://127.0.0.1:18082/metrics/prometheus","model":"qwen4-35b-a3b-q4-strata-native","gpus":["0","1"],"runtime":"strata","metrics_format":"strata","cached_input_mode":"observed"}}
AI_GATEWAY_METRICS_URL=http://127.0.0.1:8080/metrics
```

The explicit `metrics_format: "strata"` selects native Strata counter
normalization independently of its honest runtime label. Both GPUs belong to
this backend. Cached tokens are observed separately and are not added to the
uncached prompt-input charge.

## 9. Cutover and validation plan

Staging (no production impact):

1. Prepare the Strata runtime: install the pinned revision (prebuilt
   `v0.2.27-qwen4-fast` release with SHA256SUMS verification, or a local
   build of `9595b031` for sm_120) plus `terminal/requirements.txt` venv at
   `/opt/ai-server/strata-qwen4-9595b03`; record the binary SHA-256 and the
   fork revision in a root-owned deployment record under
   `/var/lib/ai-server/` (pattern: the 2026-09-22 cutover capture).
2. Stage model artifacts (parent's task) and record their SHA-256 in the same
   record.
3. Install the four new units and the three env files (0600, root-owned),
   **do not start them**; run `systemd-analyze verify` on each; confirm the
   gateway validates the new backend JSON (start the gateway once against the
   new env against a dead backend is NOT acceptable — instead validate the
   JSON with the gateway's own config loader in a dry run, or review against
   `config.py` rules: unique names, loopback metrics_url,
   `dispatch_running_limit < max_active_leases <= 3`, `queue_depth <= 3`).

Activation (maintenance window; vLLM and Strata cannot share the GPUs):

4. Stop, in order: `ai-qwen3.8-vllm-tp2-gateway.service`,
   `ai-qwen3.8-vllm-tp2-monitor@0/1.service`, `ai-qwen3.8-vllm-tp2.service`
   (do not disable them yet). Confirm ports 8080/18081 released and both GPUs
   back under 1.5 GiB used.
5. Start `ai-qwen4-strata.service`. Gates, all required:
   - `curl -fsS http://127.0.0.1:18082/health` → `loaded: true`,
     `model` = the public ID, `max_context` 524288;
   - `GET /v1/status` → `concurrency.serving == 3` (if lower, the engine
     could not fit three slots — abort to rollback; do not run with fewer);
   - `GET /v1/models` lists the ID; `GET /metrics?format=prometheus` contains
     `vllm:num_requests_running{model_name="<id>}"` and the waiting line;
   - engine log: `INFO batch_slots=3`, a `layer split:` line naming both
     cards, expert-cache residency line showing all profiled pairs on the
     cards, **no** `parallel requests: 3 asked, the engine runs one at a
     time` warning;
   - `nvidia-smi`: both GPUs owned by the Strata engine, memory in the
     predicted 13–16 GiB band, temperatures below 85 C, 500 W limits intact.
6. Start `ai-qwen4-strata-gateway.service` (new env) and
   `ai-qwen4-strata-monitor@0/1.service`. Gates: `/healthz` ok, `/readyz`
   ready, `/v1/models` via 8080 lists the Qwen4 ID.
7. Functional gates through public 8080:
   - non-streaming chat completion (short, `reasoning_effort: "none"`,
     `max_tokens` 512) returns 200;
   - streaming completion streams and terminates with `data: [DONE]`;
   - tool-call smoke (Qwen3-coder XML tools) returns a parsed call;
   - three concurrent short completions all succeed;
   - one request with >=100,000-token `messages` returns
     `X-Inference-Admission: c2` and
     `X-Inference-Gateway-Admission-Wait-Ms` headers, and the gateway
     `/metrics` shows `ai_gateway_cold_admission_events_total`
     `enqueued`/`dispatched_*` plus `ai_gateway_cold_admission_idle_observation_info{status=...}`;
   - with three long requests in flight, a fourth long request queues
     (`ai_gateway_cold_admission_queue_depth` 1) and dispatches when one
     completes; beyond `queue_depth` it gets 503 `admission_queue_full`
     `Retry-After: 1`.
8. Start `ai-qwen4-strata-metrics.service`; verify
   `ai_model_up{backend="qwen4_strata"} 1`, nonzero
   `ai_model_prompt_tokens_total`/`ai_model_completion_tokens_total` after
   traffic, `ai_model_requests_active` tracking the in-flight load, and the
   relayed `ai_gateway_cold_admission_*` series with `host_id`.
9. Soak (capacity/speed evidence, recorded in the research run folder):
   three independent 512K sessions (distinct conversation histories, e.g.
   large repeated-code corpora like the 3090 campaign) generating
   concurrently; record per-session prefill tok/s, TTFT, decode tok/s,
   per-card VRAM/temperature/power, host `MemAvailable` delta, swap usage,
   and confirm all three slots are simultaneously active
   (`/metrics` JSON `live.slots`). This is the measurement the 3090 campaign
   left untested ("two simultaneous 512K Qwen4 sessions on GPUs 0 and 1").
10. Only then: disable the old vLLM units (keep installed), enable the new
    four units at boot, and capture the enabled state in the deployment
    record.

## 10. Rollback plan

Triggers: any failed readiness gate (step 5-8), `concurrency.serving < 3`,
sustained temperature >= 85 C, unexpected GPU ownership, growing swap,
host-RAM thermal issue, or any client-visible chat regression.

1. Stop `ai-qwen4-strata-metrics.service`,
   `ai-qwen4-strata-gateway.service`, `ai-qwen4-strata-monitor@0/1.service`,
   `ai-qwen4-strata.service` (keep installed). Confirm 18082 released and
   both GPUs back under 1.5 GiB.
2. Restore `/etc/ai-server/ai-qwen3.8-vllm-tp2-gateway.env` and
   `/etc/ai-server/ai-qwen3.8-vllm-tp2-metrics.env` byte-for-byte from the
   deployment record; re-enable and start
   `ai-qwen3.8-vllm-tp2.service` + monitors, then the old gateway and old
   metrics units.
3. Verify the legacy contract (cookbook "Status And Health"): `/healthz`,
   `/readyz`, `/v1/models` with `qwen3.8-27b-q4-gpukv-native`, the vLLM
   scheduler metric lines on 18081, both GPUs owned by vLLM. Rollback is
   complete only when that passes.
4. Last resort (vLLM itself damaged): cookbook "Rollback To Q4" via
   `operations/deploy-qwen3.8-vllm-tp2-cutover.sh --rollback` semantics
   (restore `llama-qwen3.8-q4-native.service`).

Because the vLLM units, their env files, and the vLLM model are never
modified during activation, rollback is a pure stop/restore with no
in-place runtime edits.

## 11. Predictions vs measured

Measured elsewhere (usable only as anchors):

| Fact | Value | Source |
| --- | --- | --- |
| 512K cold prefill, 1 seq, 3090 sm_86 Q4 240 W | 2,505.6 tok/s, 207.6 s | 3090 research doc |
| 512K decode, 1 seq, 3090 | 160.6 tok/s | 3090 research doc |
| 512K 1-seq peak VRAM / pinned KV / expert cache | 23,348 MiB / 5.16 GiB / 16.25 GiB | 3090 research doc |
| Cached 512K follow-up TTFT | 2.60 s | 3090 research doc |
| Per-slot VRAM @262K / @1M on 5090 | 0.95 / 2.27 GiB | fork `docs/BATCHING.md` |
| Pinned RAM per slot @128K / @1M | 1.6 GB / 12.4 GiB | fork `docs/BATCHING.md` |
| 3×V100, 8 slots × 256K, aggregate decode | 166–218 tok/s, 28–72 per stream | fork `docs/QWEN4_35B.md` |
| Reader + 3 writers without / with `STRATA_PIPED_CONCURRENT` | 9–33 / 29–47 tok/s writers | fork `docs/QWEN4_35B.md` |
| 2 cards, 16 × 128K, aggregate / per stream | 477.4 / 30.6–33.4 tok/s | fork `docs/QWEN4_35B.md` |
| 5090 solo 1M decode (NVFP4, different quant) | 388–582 tok/s | fork `docs/QWEN4_FAST.md` |

Predicted for this deployment (to be confirmed by the section 9 soak):

- Per-session prefill/decode times and the drafted-vs-undrafted difference
  on this hardware are **not predicted here**; they are the first
  measurements of the parent's matrix (no V100/A6000 anchor transfers to
  sm_120 without a run).
- Structure, no speed claims: the third request's TTFT ≈ sum of the
  serialized first two prefills; the fourth session waits (gateway queue,
  ≤1800 s) or gets 429 at the engine's 600 s cap.
- Per-card VRAM 13–16 GiB; pinned host RAM ~16 GiB (512K×3) / ~50 GiB
  (1M×4); no swap growth expected at 512K×3, unverified at 1M×4.

Unverified and material: two simultaneous 512K Qwen4 sessions on GPUs 0/1
crashed an earlier 3090-host campaign with no established cause; three
concurrent 512K sessions on this 5090 pair are entirely unmeasured. The
first activation is therefore a live experiment, which is why sections 9-10
gate every transition and keep the vLLM stack untouched as rollback.

## 12. Open risks and follow-ups

- Long-context correctness at 512K/1M beyond the RoPE warning: out of scope
  (no quality campaign), inherited from the 3090 decision.
- 1M × 4 pinned RAM (~50 GiB) is a heat/bandwidth risk on this host; decide
  after the 512K soak, not before.
- Exporter cached-prompt counter gap (section 3.6): small exporter change to
  map `vllm:prefix_cache_hits_total` if cache-inclusive cost matters; not
  required for serving.
- `--expert-cache 10240` assumes the full profiled pair set resident on the
  two cards; if the engine log shows misses, the 1M profile is the first to
  degrade (predictable, config-tunable).
- Model preparation (section 2) and engine build are the parent's task; this
  document's placeholders must be resolved before staging.

## 13. Evidence index

- Live services: `operations/systemd/ai-qwen3.8-vllm-tp2*.service`,
  `operations/config/ai-qwen3.8-vllm-tp2-gateway.env`,
  `research/qwen3.8-27b-rtx5090-vllm-tp2-production-cutover-2026-09-22.md`,
  `operations/qwen3.8-vllm-tp2-cookbook.md`, `operations/monitoring.md`.
- Gateway source: `lan-inference-gateway/src/lan_inference_gateway/`
  `admission.py` (scheduler parse, lease gates), `config.py` (env schema,
  pool/admission validation), `app.py` (probe/timeout wiring, SSE relay),
  `models.py` (passthrough request model), `routing.py` (pools).
- Exporter: `tools/ai_metrics_exporter.py` (`parse_vllm_metrics`,
  `parse_llama_metrics`, `VLLM_COLD_ADMISSION_METRICS`, GPU-ownership
  validation).
- 3090 qualification: `research/qwen4-35b-a3b-single-3090-512k-2026-12-05.md`;
  3090 host Strata service/config references:
  `operations/systemd/strata-flash-512k.service`,
  `operations/config/flash-512k.json`,
  `operations/config/lan-inference-gateway.env.example`,
  `operations/config/ai-metrics-exporter.env.example`.
- Fork at pinned revision 9595b031
  (`/home/michel/LLMs-tests/rtx5090-qwen4-bench/strata`):
  `terminal/serve/server.py` (endpoints, queue/admission, model checks),
  `terminal/serve/prometheus.py` (vLLM-name text metrics),
  `terminal/serve/server_parts/engines.py` (`--batch` injection,
  `PARALLEL_MAX`), `terminal/serve/qwen4_kind.py` /
  `qwen4_dialect.py` (Qwen4 template/effort levels), `docs/QWEN4_35B.md`,
  `docs/QWEN4_FAST.md`, `docs/BATCHING.md`, `docs/MULTI_GPU.md`,
  `docs/SPLIT_SERVE.md`, `docs/TERMINAL_TELEMETRY_FIELDS.md`,
  `engine/src/program/generate.cpp` (RoPE warning).
