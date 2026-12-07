# Qwen4 on two RTX 5090s: capacity, concurrency, and speed (2026-12-07)

## Decision

**The RTX 3090 reference's Qwen4-35B-A3B UD-IQ4_XS and Qwen4-specific
Strata/DFlash2 fork work on this host.** Three independent 524,288-token slots
fit with the entire INT8 KV allocation and all 10,240 experts on the GPUs.
Their measured warm decode exceeded both the reported Qwen3.8 aggregate
baseline and the single-stream RTX 3090 reference on this workload. No model
quantization downgrade was needed; this is not a model-quality comparison.

The preferred baseline is **one engine, a 20/20 layer split, three slots,
serial drafted windows, and GPU-resident KV**. Do not copy the 3090's streamed
host-KV policy merely because it was needed on a 24 GiB card.

Three 1M slots with Q4 KV also fit, with substantially more VRAM headroom than
four 1M slots. One measured stream fell below 160 tokens/s. Keep the 512K
profile when that per-stream floor matters.

Four simultaneous 1,048,576-token slots passed a near-full-context test
without lowering the model's IQ4_XS quantization. They require **Q4 KV**, a
smaller prefill workspace, and tighter VRAM reserves, with still lower
per-stream rates. This is a capacity option, not the same speed or operational
headroom as the three-slot 512K profile.

Four 512K slots also fit and narrowly met the per-stream reference in this
run. Their aggregate throughput was essentially unchanged from three slots.
Use that profile for an additional active client, not for a material increase
in total throughput; three slots leave more per-stream speed margin.

No permanent cutover was performed. The existing vLLM services, model, public
routing, authentication, GPU power policy, and boot enablement were preserved.

## Full-context measurements

All rows use both cards, DFlash2 Q4, the fork's `exact` preset, greedy
non-thinking generation, and a repeated Python-code capacity corpus. Prefill
is the engine's rate for **uncached input**, not a sum of three or four
simultaneous prefill rates. Strata admits prompt work serially. Decode is a
concurrent continuation **after all independent prefixes have been filled**.

| Model / allocated slots | KV | Cold prefill tok/s, per request | Continuation tok/s, per stream | Aggregate continuation tok/s | Peak GPU 0 / 1 GiB | Peak host PSS GiB |
|---|---|---:|---:|---:|---:|---:|
| UD-IQ4_XS, 3 × 524,288 | INT8, all GPU | 9,746.6–14,323.8 | 212.9–243.7 | 633.8 | 24.65 / 24.99 | 5.66 |
| RadixArk NVFP4, 3 × 524,288 | INT8, all GPU | 12,330.0–21,477.1 | 173.3–269.5 | 531.5 | 24.81 / 25.27 | 5.91 |
| UD-IQ4_XS, 4 × 524,288 | INT8, all GPU | 9,744.2–14,358.7 | 160.9–161.3 | 639.4 | 27.71 / 28.11 | 5.83 |
| UD-IQ4_XS, 3 × 1,048,576 | Q4_0, all GPU | 7,450.0–11,442.6 | 147.9–170.7 | 441.6 | 27.49 / 27.83 | 5.96 |
| UD-IQ4_XS, 4 × 1,048,576 | Q4_0, all GPU | 4,869.8–6,461.3 | 106.4–139.5 | 441.3 | 30.81 / 31.21 | 6.28 |

These are single runs, not confidence intervals or sustained-load guarantees.
The aggregate rate is total generated tokens divided by the client-observed
first-to-last generation interval across streams; it is **not** the sum of
per-request engine rates. Every row had overlapping decode intervals and
reported all 10,240 experts resident, `kv_resident=0`, and `arena_mib=0`.

### Prompt accounting and latency

- The 512K runs ingested **514,991 uncached tokens per session**. All three
  IQ4_XS follow-ups generated 8,192 tokens and reached **523,466 total tokens
  per session**, within the 524,288 allocation. Reused prefixes were
  514,996–515,246 tokens. Cold TTFT was **38.3–144.1 s** across the three
  simultaneously submitted requests; follow-up TTFT was **0.18–0.58 s**.
- NVFP4 used the same input-token counts. Its cold TTFT was **26.3–110.1 s**;
  follow-up TTFT was **1.76–2.13 s**. Its continuations ended naturally after
  2,866–6,083 tokens, whereas IQ4_XS reached the 8,192-token cap. Greedy text
  and draft acceptance differed; unique session markers and admission order
  also differed. This is an observed serving comparison,
  **not an isolated kernel-speed or quality ranking**.
- The four-slot 512K run ingested **514,991 uncached tokens per session**.
  Every follow-up generated 8,192 tokens and reached **523,465–523,466 total
  tokens**; reused prefixes were 514,996–515,246 tokens. All four decode
  intervals overlapped. With two cold requests in flight, filling the four
  prefixes took **196.5 s**. Per-dispatch cold TTFT was **37.0–103.8 s**,
  excluding the client admission queue; cached TTFT was **0.20–0.66 s**.
- The three-slot 1M run ingested **1,038,980 uncached tokens per session**.
  Follow-ups reused **1,039,235 tokens each**, generated 8,184–8,192 tokens,
  and reached **1,047,447–1,047,455 total tokens**. All three decode intervals
  overlapped. Cold HTTP concurrency was two; filling all three prefixes took
  **373.3 s**. Per-dispatch cold TTFT was **93.2–275.8 s**, excluding the
  benchmark's client admission queue; cached TTFT was **0.30–0.84 s**.
- The four-slot 1M run ingested **1,038,980 uncached tokens per session**.
  Follow-ups reused **1,038,982–1,039,235 tokens** and reached
  **1,042,767–1,047,455 total tokens**. One stream stopped after 3,504 output
  tokens; the other three generated 8,192. All four decode intervals overlapped.
- The 1M run bounded cold HTTP concurrency at two, then started all four cached
  follow-ups together. Filling the four cold prefixes took **803.4 s** from
  first dispatch to last cold completion. Per-dispatch cold TTFT was
  **163.1–424.4 s**, excluding time waiting in the benchmark's client-side
  admission queue; cached follow-up TTFT was **0.36–1.24 s**.

Cold requests used unique session markers and reported zero cached tokens.
The server was loaded before timing; OS file caches were not deliberately
flushed. Input was checked against token usage, output fitting/clamping was
disabled, and a cached continuation was required for every session. An allocated
window alone was not accepted as proof of full-context serving.

## Capacity and topology findings

Additional bounded probes used approximately 8K actual input tokens with the
full advertised context allocation. The following are **allocation/concurrency
probes, not full-context speed results**:

| Probe | Outcome | Peak server-tree PSS |
|---|---|---:|
| IQ4_XS, four 1M slots, streamed INT8 KV | Worked, but large host-KV pools | 57.32 GiB |
| Two IQ4_XS replicas, 2+1 slots, streamed INT8 KV | Worked; 1,030.6 aggregate tok/s on the 8K probe, not at 512K actual input | 28.44 GiB |
| IQ3_S, four 1M slots, all-GPU Q4 KV, prefill 1024 / reserve 384 MiB | All experts resident; four cached continuations overlapped; 756.1 aggregate tok/s on the 8K probe | 5.25 GiB |

The replica probe was faster on short prefixes but used substantially more host
RAM. Its streamed-KV bandwidth and DIMM temperatures at full contexts were not
measured; do not extrapolate its 8K rate to a 512K deployment. The lower IQ3_S
model quantization was not needed to establish the IQ4_XS capacity result and
did not improve aggregate decode in the matched 8K four-slot comparison
(IQ4_XS: 761.1 tokens/s). No quality advantage or equivalence was established.

Important rejected configurations:

- **Three 1M slots with fully GPU-resident INT8 KV** started, but silently
  reduced the expert cache to **1,917/10,240** slots. Short requests timed out.
  This is not an acceptable fully resident configuration merely because its
  context and slot counts appear correct.
- **Four 1M Q4-KV slots with prefill 2048** reduced the IQ4_XS expert cache to
  8,997 slots. Prefill 512 still left 9,979; prefill 256 with 512 MiB reserves
  left 10,200. The tested full-residency profile uses **prefill 256 and 384 MiB
  reserves on both stages**, and verified 10,240 slots at startup.
- The pipelined `batch-groups=2` probe did not retain two of three independent
  prefixes for cached follow-ups. It is not qualified here for the requested
  retained-session service. The selected `batch-groups=1` path did retain them
  and ran DFlash2 under concurrency.
- Completely isolated sequential cold requests with conversation parking off
  did not retain all prefixes in the tested profile. **Bounding cold requests
  at two in flight**, rather than serializing entire responses, preserved the
  batch-slot prefixes while avoiding a long backend FIFO.

### Why VRAM totals alone are insufficient

The current fork carves a main/solo session **plus N batch sessions**. KV and
GDN state are distributed by each stage's layer ownership, not duplicated in
full on both cards. Nevertheless, KV arithmetic must include **N+1**, plus QSA
index state, dense weights, drafters, prefill buffers, and reserves.

INT8 KV costs 10,560 bytes/token across the model's QSA layers; Q4_0 costs
5,760. That is approximately **10.31 GiB versus 5.625 GiB per 1M session**, before
other state. The runtime can silently shrink its GPU expert cache when these
allocations grow. `--require-full-experts` checks the **effective** engine
report rather than trusting the requested `--expert-cache 10240`.

## RAM and thermal limits

The low-RAM profiles used all-GPU KV, no resident CPU expert arena, direct-I/O
Engram/PLE, and no extra parked-conversation RAM cache. The IQ4_NL Engram table
remains on SSD; this is not a claim that every model component is in VRAM or
that host RAM traffic is zero.

PSS is the sum across the HTTP frontend and its engine descendants, counting
shared mappings proportionally. It is not checkpoint disk size, total machine
RAM use, or total OS page-cache footprint. Do not add a pinned-memory estimate
to PSS as if those were disjoint measurements.

| Full-context run | Peak CPU °C | Peak GPU core 0 / 1 °C | Process-tree swap |
|---|---:|---:|---:|
| IQ4_XS, 3 × 512K | 64.0 | 61 / 52 | 0 |
| NVFP4, 3 × 512K | 64.8 | 64 / 54 | 0 |
| IQ4_XS, 4 × 512K | 65.6 | 63 / 53 | 0 |
| IQ4_XS, 3 × 1M | 68.8 | 67 / 54 | 0 |
| IQ4_XS, 4 × 1M | 68.9 | 64 / 53 | 0 |

**DIMM temperatures were not exposed by the installed hwmon sensors.** These
runs cannot certify that RAM will not overheat, nor quantify sustained DRAM
bandwidth. Keeping KV and experts on the GPUs avoids the large host-KV pools
of the streamed profiles, but does not replace DIMM temperature monitoring.

The four-slot 1M run left only **649 MiB sampled headroom on GPU 1**. Its smaller
reserves are a capacity tradeoff, not a general production default. More GPU
users, a different prefill policy, or longer-lived allocations can change fit.
The three-slot 512K profile has much more headroom.

## Runtime, assets, and exact settings

- Two RTX 5090s, **32,607 MiB each**, existing **500 W/card** caps unchanged.
  GPU 0's unrelated RAG process, approximately 792 MiB, stayed loaded and is
  included in the per-card VRAM samples. CPU affinity was **CPU IDs 0–7** for the
  full-context runs; the expert pool was capped at eight workers.
- Host memory inventory: four 96 GiB DDR5 modules, about 377 GiB usable.
  PCIe links were reported as Gen5 x16 / x8; P2P read/write probes returned
  `GNS` in both directions. Layer splitting does not require P2P or NVLink.
- Inference binary: [Noir-Lime/Strata `9595b031`](https://github.com/Noir-Lime/Strata/commit/9595b03181cfe61b9a12e88bf81e8e7fa7538711),
  [release `v0.2.27-qwen4-fast`](https://github.com/Noir-Lime/Strata/releases/tag/v0.2.27-qwen4-fast),
  the same fork revision as the [3090 report](qwen4-35b-a3b-single-3090-512k-2026-12-05.md).
  The Linux prebuilt includes sm_120. Its archive SHA-256 was verified:
  `09b3646b1d5002065eabc73152d8609438a6d7a02c21ceba8ae0b42ad886521d`.
  It is based on Strata 0.2.27; the engine's INFO version is `0.1.74.2`.
- Model and IQ4_NL PLE: [Unsloth Qwen4-35B-A3B GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
  revision `85a51187d937d87d799be9a10fa30732ee31432c`. Both UD-IQ4_XS shards were
  downloaded; the trunk was split to 40 blocks and expert-packed. IQ3_S used
  the same repository revision for its capacity comparison.
- Drafter: [RadixArk Qwen4 DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
  revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, packed with `--q4_0`.
- Alternative: [RadixArk Qwen4 NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4),
  revision `7d83fac3c8f038eebf69d6373e332853fb5001a7`. Source shards were size- and
  SHA-256-verified. Preparing it required adding the published
  `Qwen4MoeForConditionalGeneration` name to the vendored converter's text and
  vision registration/module maps in
  `engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py` and
  `engine/third_party/strata-gguf-py/converter/conversion/__init__.py`,
  and downloading its `tokenizer-compat`
  serialization/vocabulary to the preparation directory. The inference binary
  was not patched. Token-ID maps and 40-layer/1M-context geometry matched the
  IQ4_XS preparation. Conversion used isolated CPU Torch, not the production
  vLLM environment.

Shared engine controls, in addition to the actual pack/native/PLE/profile paths:

```text
--expert-cache 10240 --mmap-experts --ssd-experts --pool-workers 8
--ple-io direct --kv-resident 0 --no-prefill-borrow
--draft dflash2 --draft-model /home/michel/LLMs-tests/rtx5090-qwen4-bench/models/df2-qwen4-q4.pack
--draft-tap block-input --draft-fallback none
--spec 6 --lookup-max-t 6 --draft-conf 0.35 --suffix-draft 0
--batch-groups 1
--prompt-cache 1 --prompt-cache-every 0 --prompt-cache-root 0
--conversation-cache-mib 0 --conversation-spill-mib 0
--yarn-orig-ctx 1048576
```

Run-config fields: `arch=qwen4exp_q4_lite`, `gpu=[0,1]`, `layer_split="20"`,
`drafting="manual"`, `reasoning_effort="none"`, `fit_max_tokens=false`, and
`parallel` equal to the required slot count. Strata's `--max-context` is
**per slot**; do not divide it by `parallel` as the old llama.cpp benchmark does.
The native checkpoint declares 1,048,576 positions. `--yarn-orig-ctx` aligns
bookkeeping; no RoPE scaling was enabled.

Environment: `STRATA_QWEN4_FAST=exact`, `STRATA_SELECT_TWO_PASS=1`,
`STRATA_KV_PREFETCH=1`, `STRATA_DEQUANT_WIDE=1`,
`STRATA_DF2_ATTN_MODE=causal`, `STRATA_BATCH_DF2=1`,
`STRATA_NO_ARENA_THP=1`, `STRATA_SLOT_RAM_RESERVE_GIB=64`, and
`CUDA_DEVICE_ORDER=PCI_BUS_ID`.

| Profile | Slots | Context/slot | KV | Prefill chunk | GPU reserve MiB |
|---|---:|---:|---|---:|---:|
| `split3-512k-gpukv` | 3 | 524288 | int8 | 2048 | runtime default |
| `split3-512k-nvfp4` | 3 | 524288 | int8 | 2048 | runtime default |
| `split3-1m-q4kv` | 3 | 1048576 | q4_0 | 2048 | runtime default |
| `split4-512k-gpukv` | 4 | 524288 | int8 | 2048 | runtime default |
| `split4-1m-q4kv-prefill256-r384` | 4 | 1048576 | q4_0 | 256 | 384, both stages |

## Serving changes before a permanent deployment

The selected four-slot deployment is now prepared in the
[guarded migration runbook](../operations/qwen4-strata-4x512k-migration.md).
The list below records integration requirements identified during the capacity
campaign; staging is not permanent activation.

The OpenAI-compatible gateway can remain the public API; **vLLM itself is not
required**. Required integration work is not a blind backend URL swap:

1. Use the pinned Qwen4 fork and explicit Qwen4 run config, not the stock
   installer's older model catalog. Give Qwen4 its own model ID; update client,
   backend, gateway-admission, and exporter model labels together.
2. Point scheduler scraping at **`/metrics?format=prometheus`** with
   `Accept: text/plain` for the model-labelled vLLM-compatible counters.
   Plain `/metrics` defaults to JSON. The distinct `/metrics/prometheus`
   endpoint emits native `llamacpp:*` / `strata:*` counters for the exporter.
3. Preserve the current authentication policy and secret environment. Public
   `/v1/models` and `/readyz` unauthenticated probes returned **401** here;
   the historical unauthenticated deployment record is not current policy.
4. Check **`/v1/status` `loaded=true`, context, and effective
   `concurrency.serving`**, not just `/health` HTTP 200. Strata can answer 200
   while unloaded. A permanent readiness integration must check loaded state.
5. Match gateway leases to three or four slots, bound cold admission, and
   preserve backend affinity if replicas are ever used. The measured 1M
   profile used two cold requests in flight and all sessions together for
   continuation. Strata's server queue timeout is capped at **600 s**; the
   gateway must own longer waits rather than blindly filling that FIFO.
   The existing controller classifies large requests using message characters
   divided by four (`ColdAdmissionController.acquire` / `estimate_input_tokens`
   in `lan-inference-gateway/src/lan_inference_gateway/admission.py`).
   Cached million-token histories cross that threshold too. The benchmark's
   separate two-cold/N-warm limits were client-side, not a qualification of the
   existing gateway policy; verify or adjust admission rather than assuming a
   URL/model-label change reproduces them.
6. Review the existing 600 s upstream / 900 s queue deadlines. Four cold 1M
   prefixes took 803 s to fill. A **1,800 s request/queue budget** is a
   conservative candidate, not a reason to allow an unbounded cold backlog.
7. Choose idle-session retention separately from active concurrency. No extra
   parked-conversation RAM budget was used here. The measured concurrent slots
   retained their prefixes, but isolated sequential initialization did not;
   do not assume arbitrary idle/resume histories remain cached at this RAM
   budget.
8. Update monitors, readiness, metrics, and systemd dependencies with the
   backend. The exporter currently selects its vLLM-named metric parser using
   the runtime label: separate parser selection from the displayed runtime,
   or explicitly account for that adapter limitation. Cached-token accounting
   is also not identical between the backends.

The [serving assessment](qwen4-rtx5090-serving-assessment-2026-12-06.md) contains
endpoint/schema details. Its provisional streaming/pipelining examples are
superseded by the measured settings here. No gateway/exposer code or installed
unit was changed in this capacity campaign.

## Reproduction and evidence

Prepared assets, configs, and raw measurements are under:

```text
$HOME/LLMs-tests/rtx5090-qwen4-bench/
  models/manifest.json
  configs/<profile>.json
  runs/<profile>-*/result.json
  runs/<profile>-*/samples.json
  runs/<profile>-*/server.log
```

Each result contains the complete run config, effective engine settings,
request token counts, cache reuse, engine timing data, and client timestamps.
Config paths are host-specific; keep the files and update asset paths when
moving to another host. Asset-preparation recipes and primary source links are
in the [source assessment](qwen4-rtx5090-source-assessment-2026-12-06.md).

**The benchmark never stops production itself.** Run it only in an approved,
drained GPU maintenance window. These measurements ran as transient systemd
units with `MemorySwapMax=0`, bounded `RuntimeMaxSec`, and privileged
`ExecStopPost` restoration of the original backend, gateway, and both monitors.
The unrelated RAG process was not stopped. The sampler stopped a run at GPU
80 °C, CPU 85 °C, less than 64 GiB MemAvailable, process swap, or failed GPU
telemetry. CPU affinity was bounded throughout.

Example focused command inside that window:

```bash
B="$HOME/LLMs-tests/rtx5090-qwen4-bench"
P="$B/.venv/bin/python"
taskset -c 0-7 "$P" tools/qwen4_strata_capacity_benchmark.py \
  --python "$P" --server "$B/strata/terminal/serve/server.py" \
  --config "$B/configs/split3-512k-gpukv.json" \
  --output "$B/runs/repeat-3x512k-$(date -u +%Y%m%dT%H%M%SZ)" \
  --sessions 3 --target-tokens 515000 --max-tokens 256 \
  --cached-followup --followup-tokens 8192 --require-full-experts
```

For four 512K sessions, select `split4-512k-gpukv`, `--sessions 4`, and
`--cold-concurrency 2`. For either 1M profile, select its config and session
count, `--target-tokens 1039000`, and `--cold-concurrency 2`. Every continuation
phase still starts all sessions together. Do not replace this with isolated
serial requests and assume completed solo prefixes stayed in independent slots.

Completed full-context evidence:

- `runs/split3-512k-gpukv-full515k/`
- `runs/split3-512k-nvfp4-full515k/`
- `runs/split4-512k-gpukv-full515k/`
- `runs/split3-1m-q4kv-full1039k/`
- `runs/split4-1m-q4kv-prefill256-r384-full1039k/`

The new harness passed Python compilation and seven CLI boundary checks:
slot overflow for single-engine and replica configs, 512K and 1M output-room
limits, follow-up room, and zero/excess cold concurrency. The successful live
runs additionally verified real SSE output, uncached input counts, retained
independent prefixes, effective slot/context/expert residency, and overlapping
continuations. No quality, retrieval, SWE-bench, or model-accuracy evaluation
was run. Representative varied-code throughput and sustained DIMM thermal
safety were not measured.

## Production state after testing

After the last full-context run, the original private vLLM backend returned
HTTP 200 on `/health` and advertised `qwen3.8-27b-q4-gpukv-native`. Its backend,
gateway, two monitors, and exporter were all **active and enabled**. The public
unauthenticated model-list probe still returned **401**. No Strata compute
process remained; the unrelated RAG process remained present, and both GPU
power caps remained 500 W.

The recorded recovery check is
`runs/production-restoration-complete.json` under the experiment directory.
The prepared Qwen4 profiles are benchmark artifacts, not an installed or
boot-enabled production replacement.
