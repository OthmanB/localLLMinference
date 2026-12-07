# Qwen4-35B-A3B on 2× RTX 5090: source-verified assessment of the Noir-Lime/Strata fork (2026-12-06)

> Source-only planning assessment. See the [measured capacity and speed report](qwen4-rtx5090-capacity-and-speed-2026-12-07.md)
> for actual 5090 limits; measured results supersede all footprint predictions and proposed matrix choices here.

*Revised 2026-12-07: per-stage KV carve source-verified (N+1 sessions on a layer split, §8);
P2P/DIMMs/power now measured, not inferred (§2, §10.8); all-GPU `--kv-resident 0` promoted to
the first test (§9).*

Scope: determine, from the pinned fork source/docs and Hugging Face model sources, whether
**Qwen4-35B-A3B UD-IQ4_XS + exact Strata + DFlash2** can serve **3 independent 524,288-token
sessions** (and optionally **4 sessions at 1,048,576**) on this host's **two RTX 5090 32 GiB
(sm_120)**; which exact flags make experts / Engram(PLE) / KV fully resident; and what the
bounded test matrix should be. No performance number in this document is a local 5090
measurement; every figure is labelled as (a) a local 3090 measurement from the
[2026-12-05 report](qwen4-35b-a3b-single-3090-512k-2026-12-05.md), (b) a fork-published
measurement on the fork author's hardware, or (c) a prediction.

All remote sources were read at fork revision
[`9595b031`](https://github.com/Noir-Lime/Strata/commit/9595b03181cfe61b9a12e88bf81e8e7fa7538711)
(2026-12-05, "Add n=3 RTX 3090 / RTX 5080 benchmark comparisons"), the same revision the
3090 campaign built. No clone, build, or asset download was performed; only read-only API
and raw-file fetches.

## 1. Primary sources

- Fork: <https://github.com/Noir-Lime/Strata>, branch `qwen4-fast`, based on upstream
  [Niko1221/Strata](https://github.com/Niko1221/Strata) 0.2.27 (`f73230dbd`).
- Pinned commit: <https://github.com/Noir-Lime/Strata/commit/9595b03181cfe61b9a12e88bf81e8e7fa7538711>
- Prebuilt release: [`v0.2.27-qwen4-fast`](https://github.com/Noir-Lime/Strata/releases/tag/v0.2.27-qwen4-fast)
  ("Strata 0.2.27 — Qwen4-35B-A3B Fast Fork (Linux x86_64 CUDA 13)", published 2026-12-05).
- Fork docs (all at the pinned revision):
  - [docs/QWEN4_FAST.md](https://github.com/Noir-Lime/Strata/blob/9595b03181cfe61b9a12e88bf81e8e7fa7538711/docs/QWEN4_FAST.md) — download, model prep, presets, 5090 benchmarks.
  - [docs/QWEN4_35B.md](https://github.com/Noir-Lime/Strata/blob/9595b03181cfe61b9a12e88bf81e8e7fa7538711/docs/QWEN4_35B.md) — the q4_lite recipe, KV byte counts, multi-GPU/parallel measurements, DFlash2 server keys (§13).
  - [docs/INKLING_SM120.md](https://github.com/Noir-Lime/Strata/blob/9595b03181cfe61b9a12e88bf81e8e7fa7538711/docs/INKLING_SM120.md) — cc 12.0 fast-mode switches (Inkling model, background only).
- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (model card; 33-shard BF16,
  `context_length: 1,048,576 natively`).
- Quant + tables: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  (UD-IQ4_XS, MTP sidecar, standalone engram tables; [engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md)).
- Drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  (395,158,784 BF16 params, 81 tensors, 790,326,352 B + config.json).
- Local: [3090 512K report](qwen4-35b-a3b-single-3090-512k-2026-12-05.md);
  [two-GPU Strata architecture note (2026-10-15)](strata-two-gpu-architecture-2026-10-15.md);
  [5090 serving digest (2026-09-20)](qwen3.8-27b-rtx5090-serving-digest-2026-09-20.md).

## 2. sm_120 / Linux feasibility (source-verified)

The release tarball is self-contained and built for our cards:

- `bin/strata` compiled `STRATA_PORTABLE=ON`, `STRATA_WINDOW_MAX_T=128`,
  `STRATA_NATIVE_EXPERTS=ON`, `STRATA_Q6K_EXPERTS=ON`, CUDA 13.4, **cubins for sm_80/86/89/120
  plus compute_120 PTX**; bundled `libcudart.so.13`/`libcublas`/`libcublasLt` with `$ORIGIN`
  RPATH — no system CUDA Toolkit needed.
- Requirements: Linux x86_64, **glibc ≥ 2.39**, NVIDIA driver **≥ 580.65**, Python 3.10+.

Host check (measured locally, read-only, 2026-12-06/07): 2× RTX 5090, 32,607 MiB each, **cc 12.0**,
driver 610.43.03 ✓; glibc 2.44 ✓; Threadripper PRO 7995WX 96c/192t; **4×96 GiB Micron DDR5-4600
(slots A,D,E,H, dmidecode 2026-12-07), MemTotal 377 GiB** — the 2026-09-20 digest's 672 GiB
figure is stale. **No NVLink; P2P measured unsupported: `nvidia-smi topo -p2p r/w` → GNS in both
pair directions (2026-12-07)**, corroborating the digest's "NVIDIA reports peer read/write
unsupported". PCIe: **GPU0 Gen5 x16, GPU1 Gen5 x8** (asymmetric — relevant to any layer split,
§6). Power caps: both 500 W (measured 2026-12-07).

The engine gates the qwen4-fast preset on the **lowest** visible-device capability
(`apply_qwen4_fast_defaults(min_major, …)` in `engine/src/core/nv_defaults.cpp` at the pinned
revision; `major < 8` disables it). Two cc 12.0 devices → Blackwell-specific default arms
engage only in the non-`exact` preset (see §5.4).

If a from-source build were ever preferred (it is not required), the documented command is:

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_PORTABLE=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=128 \
  '-DCMAKE_CUDA_ARCHITECTURES=80;86;89;120'
cmake --build build-q4lite --target strata -j
```

## 3. Exact assets and preparation commands

### 3.1 Engine

```sh
curl -fsSLO https://github.com/Noir-Lime/Strata/releases/download/v0.2.27-qwen4-fast/strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13.tar.gz
curl -fsSLO https://github.com/Noir-Lime/Strata/releases/download/v0.2.27-qwen4-fast/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt        # tarball sha256 (GitHub release digest): 09b3646b1d5002065eabc73152d8609438a6d7a02c21ceba8ae0b42ad886521d
tar -xzf strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13.tar.gz
cd strata-qwen4-fast-v0.2.27-linux-x86_64-cuda13
python3 -m venv .venv && .venv/bin/pip install -r terminal/requirements.txt
./bin/strata --help
```

The tarball bundles `examples/` configs (`qwen4-solo-1m-df2.json`, `qwen4-batch-b128.json`,
`qwen4-dp2-3gpu.json`) — edit in, don't guess; equivalents are in
[docs/QWEN4_FAST.md](https://github.com/Noir-Lime/Strata/blob/9595b03181cfe61b9a12e88bf81e8e7fa7538711/docs/QWEN4_FAST.md).

### 3.2 Model assets (UD-IQ4_XS target, exact files and sizes from the HF API)

| Asset | Path in repo | Size |
|---|---|---:|
| UD-IQ4_XS trunk shard 1 (40 trunk blocks incl. MTP `blk.40`, experts) | `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 B (19.10 GiB) |
| UD-IQ4_XS shard 2 = PLE/Engram table `per_layer_token_embd.weight` in **IQ4_NL** | `…/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 B (10.72 GiB) |
| DFlash2 drafter (BF16) | `RadixArk/Qwen4-35B-A3B-Dflash2:model.safetensors` | 790,326,352 B |
| DFlash2 config (taps carried here/in pack) | `RadixArk/Qwen4-35B-A3B-Dflash2:config.json` | 2,072 B |
| MTP sidecar, Q8_0 (optional, `--mtp` alternative drafter) | `unsloth/Qwen4-35B-A3B-GGUF:MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 B |

The PLE table is 128 × 160,003,584 = 20.5B values; standalone alternative precisions exist at
`unsloth/Qwen4-35B-A3B-GGUF:engram/` (BF16 40.96 GB, Q8_0 21.76 GB, Q5_1 15.36 GB, IQ4_NL
11.52 GB — [engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md)).
UD-IQ4_XS bundles the IQ4_NL table, matching the 3090 report's "about 10.73 GiB" table.

Download (parent to run in a scratch dir, e.g. `/home/michel/LLMs-tests/qwen4-rtx5090/`):

```sh
cd /home/michel/LLMs-tests/qwen4-rtx5090   # or equivalent scratch dir
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
hf download unsloth/Qwen4-35B-A3B-GGUF --include "MTP/*" --local-dir models   # optional MTP drafter
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2
```

(curl equivalents: `https://huggingface.co/<repo>/resolve/main/<path>`.)

### 3.3 Conversion / packing (inside the extracted tarball; all local, no network)

```sh
# 1. 40-block trunk view (cuts the in-file MTP block, splits the fused tensors; byte-exact slices)
.venv/bin/python terminal/tools/qwen4_split_gguf.py \
  --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out qwen4-iq4xs-trunk40.gguf

# 2. expert pack
.venv/bin/python terminal/tools/iq_pack.py --gguf qwen4-iq4xs-trunk40.gguf --out pack-iq4xs --compat-bf16

# 3. uniform 40x256 expert profile (ranks all 10,240 pairs; required for placement/auto sizing)
.venv/bin/python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 \
  --out expert-profile-40x256.bin

# 4. DFlash2 runtime pack (Q8_0 default; --q4_0 halves matrix bytes, the 3090 campaign's "Q4 drafter")
.venv/bin/python terminal/tools/dflash2_pack.py \
  models/dflash2/model.safetensors models/dflash2/config.json df2-qwen4-q8.pack
# .venv/bin/python terminal/tools/dflash2_pack.py ... --q4_0   # Q4 variant

# 5. optional MTP drafter runtime
.venv/bin/python terminal/tools/mtp_qwen4_rt.py --gguf models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt
```

Notes: `--ple-gguf` takes **shard 2** (the IQ4_NL table file); `--native` and
`--native-dense-gguf` both take the trunk view. The drafter pack "must match the target model
and use block-input taps" (docs/QWEN4_FAST.md); `pack_ready()` validates magic/index/size and
writes a `.ok` marker — nothing is fetched for the pack.

### 3.4 Model facts (Qwen model card, source-verified)

- 35B params / 3B active **+ 20B n-gram embedding + 2B MTP** (56.8B BF16 params total, 33 shards).
- 40 layers: `10 × (3×(Gated DeltaNet → MoE) → 1×(Qwen Sparse Attention → MoE))` — **only the
  10 QSA layers carry a K/V cache** (16 Q heads / 2 KV heads, head_dim 256); the 30 GDN layers
  hold fixed-size state. MoE: 256 experts, 8 routed + 1 shared active, expert intermediate 512.
- **Context: 1,048,576 natively.** Sampling guidance: thinking `temp 1.0, top_p 0.95, top_k 20,
  min_p 0.0`; non-thinking `temp 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`.
- DFlash2 drafter (RadixArk card): 5 causal GQA layers, 16Q/2KV, hidden 2048, sliding window
  2048, verify width 8 (anchor + 7), selector rank-256 top-16, aux taps `[19,23,27,31,35]`
  (block-input), draft K/V 5,120 B/token BF16, `max_position_embeddings 1,048,576`. Greedy AL
  4.3–5.8 on math/code datasets (SGLang, 40,960-token serving context, GB300) — acceptance
  evidence only, not Strata throughput.

## 4. Memory model (what fits where)

Source-verified byte counts and measured anchors:

- **K/V** (docs/QWEN4_35B.md §5, cross-checked against the CLI help): per token across the 10
  QSA layers — **int8 10,560 B** (1,056 B/QSA layer), fp16 20,480 B, k8v4 8,160 B, q4_0 5,760 B.
  - 512K context int8 = **5.16 GiB per session**; 1M int8 = **10.31 GiB per session**.
  - The 3090 512K run measured 5.16 GiB *pinned host* KV with `--kv-resident 65536` (4.51 GiB
    for the non-resident cells + GDN state/scales) — consistent.
- **Experts (UD-IQ4_XS)**: 10,240 expert blobs = **16.25 GiB** resident GPU expert cache,
  measured on the 3090 (single-session 512K run, `--expert-cache 10240`, all slots resident).
- **Dense trunk** (40 layers, non-expert, non-PLE, MTP block cut): ≈ 3 GiB class
  (inference from the 3090 peak of 23,348 MiB minus 16.25 + 0.65 + drafter/buffers; **estimate,
  verify on the 5090 log line**).
- **PLE/Engram**: never in VRAM. `--ple-io direct` (default) = unbuffered SSD reads, table never
  enters RAM; `--ple-io ram` = whole table **locked in host RAM at start** (10.72 GiB for
  IQ4_NL); `mmap` = A/B arm. Row reads are 16 × 90 B per token; `--ple-row-cache` (default
  1,048,576 rows ≈ 92 MiB) and `--ple-inflight` (default 256) bound the I/O.
- **Drafter**: DFlash2 ring is context-independent (~84 MB class) plus buffers; the engine's own
  comment prices per-slot MTP drafters at "about 0.9 GB" VRAM each; DFlash2 slot drafters are
  the same order or less (shared pack/head, own ring). **Estimate.**

### Residency flags (exact semantics, from `engine/src/program/generate.cpp` at the pinned revision)

| Component | Fully resident | Partial / streamed |
|---|---|---|
| Experts | `--expert-cache 10240` (or `--expert-cache auto` + `--expert-profile`), **without** `--mmap-experts`/`--ssd-experts` → whole arena in VRAM | `--ssd-experts` (GPU+SSD-only, 0 host arena) or `--mmap-experts` + `--resident-cpu-experts` (hot experts in RAM, rest file-backed); `--shared-expert-arena <file-on-/dev/shm>` |
| Engram/PLE | `--ple-io ram` (mlock in host RAM — the only "fully resident" option that exists; there is no GPU tier for PLE) | `--ple-io direct` (SSD, default) / `mmap` |
| K/V | `--kv-resident 0` (the default: "all of it in VRAM") per session/slot | `--kv-resident N` (min 20480): N cells of each QSA layer in VRAM, **whole K/V in pinned host RAM, per slot**; "a context of N cells or fewer is not streamed" |
| Context | `--max-context 1048576` | `--kv q4_0` / `k8v4` cut the KV footprint to 55% / 77% of int8 (5,760 / 8,160 B per token) |

Additional relevant flags: `--prefill 2048` (chunk; `auto` scans the largest lendable chunk),
`--no-prefill-borrow` (reserve prompt-buffer VRAM for the whole session instead of borrowing
expert-cache slots), `--vram-reserve-mib` (auto sizing default 700; explicit = no smaller
automatic reserve), `--vram-reserve-later-mib` (layer-split later cards), `--spec N`
(verify window), `--batch N` (concurrent slots), `--layer-split K[,K2]|auto` (**K is the first
layer of the later GPU**, not a count; requires `--serve`; `--split-device` to choose),
`--batch-groups G` (pipelined slot groups through a layer split; `1` = serial windows),
`--batch-mtp` (per-slot MTP drafts; refused with pipelined groups), `--draft dflash2
--draft-model PACK --draft-tap block-input --draft-fallback none`, `--draft-conf P`,
`--draft-cap N`, `--lookup-max-t N`, `--suffix-draft N`, `--gpu LIST`, `--peer-device N`
(second GPU as expert-cache tier, P2P rows — **not with `--layer-split`**),
`--expert-cache-device1/2/3 N|auto` (fill extra GPUs with experts),
`--conversation-cache-mib/slots` (+ `--conversation-spill-mib/dir`) for parked conversations.

## 5. DFlash2 and concurrency (source-verified behaviour)

1. **Qwen4 DFlash2 is implemented in this pinned fork.** The stock 0.2.27 drafter refused the
   Qwen4 geometry (16Q/2KV, N=2048; upstream check `NH_==32 || NKV_==8 || HD_==128 || …`);
   the fork added the `16Q:2KV / N=2048` path plus **causal block attention** (open upstream
   PR #7810). `dflash2_causal_attention()` defaults to causal on the `q4_lite` geometry, so the
   3090 campaign's `STRATA_DF2_ATTN_MODE=causal` is the default here (keep it for parity,
   harmless).
2. **Tap**: `--draft-tap block-input` is mandatory for the RadixArk pack (trained on the next
   layer's input after the HC mix + per-stream norm, shape [tokens, 2048]; server key
   `"dflash2": {"pack": …, "family": "qwen4", "tap": "block-input"}` per docs/QWEN4_35B.md §13).
   The tap "shifts the layer split's per-stage share and slot0 with it" — i.e. DFlash2 is
   supported across a layer split, with that bookkeeping.
3. **Verify window cap on our cards**: `--draft-cap` defaults to **6 on "other Blackwell"**
   (cc 12.0 with < 48 GB) — both 5090s. The 3090 campaign ran `--spec 6 --lookup-max-t 6
   --draft-conf 0.35 --suffix-draft 0` with DFlash2; the build's `T=128` window can hold more,
   but 6 is the tuned default here.
4. **Multiple concurrent sessions on one engine**: `STRATA_BATCH_DF2` per-slot drafters —
   "every batch slot gets its own drafter (the pack, embedding and draft head shared, its own
   K/V ring and buffers)". **On by default when `--draft dflash2` (not `auto`) + `--batch ≥ 2`
   + `--serve`** on one card; `STRATA_BATCH_DF2=0/1` overrides. Fork-published measurement
   (2× A6000, docs comment in generate.cpp): **+25% / +9% vs no drafts at 2 / 3 active slots,
   level at 4, within 1.5% at 8**. A round with no spare verify row does no drafter work — at
   4 active slots the 8-row window is exactly full (4 tokens + 4 drafts), so draft gain ~0 is
   expected there.
5. **Layer split + DFlash2 slot drafts require serial windows**: pipelined `--batch-groups > 1`
   "carry no drafts" (engine refuses/warns: "pipelined groups do not support DFlash2 slot
   drafts; use `--batch-groups 1`"). docs/QWEN4_35B.md §11–13: serial windows are the fallback;
   at high slot counts "every row is a slot's token, so nothing is left to draft". Pipelined
   (undrafted) groups measured **25–30% faster than serial MTP windows at 4 streams / 2 GPUs**
   (fork author's 2× V100 data) — so on a split, DFlash2 and pipelining are a trade, and the
   bounded matrix must A/B them.
6. **The preset interacts with DFlash2**: `apply_qwen4_fast_defaults` computes
   `turbo = !exact && batch ≥ 16 && !batch_mtp && !dflash2` — **DFlash2 and batch-MTP runs do
   not receive the wide-batch turbo set** (`STRATA_PLE_CUBLAS_BF16`, router/idx cuBLAS, wider
   HC tiles, GDN deferred F16 state). This is source-verified; expect the batch-128 fork
   numbers (2,710 tok/s e2e at 1K context) not to transfer to DFlash2 batch runs.

## 6. Multi-GPU topology options (source-verified mechanics)

- **Layer split** (`--layer-split auto` or explicit first-layer K, e.g. `--layer-split 20` for
  40 layers over two GPUs): pipeline parallelism, not TP. Stages hand off "a few hundred KB"
  of activations **through pinned host RAM once per verify window** (no NVLink/P2P needed, and
  none available here). Each card keeps only its own dense layers by default
  (`--no-trim-stage-weights` to opt out; freed VRAM goes to its expert cache). Per-card expert
  caches are sized independently (`--expert-cache auto` = "what is free after the weights, the
  session and the KV state, minus the reserve"); the fork's 3× V100 profile shows
  `auto` reaching **all 10,240 pairs across the stages** (3,072+3,584+3,584).
- **`--batch-groups`**: `1` = all slots in one window, stage after stage (serial); `>1` (or
  `auto` = one group per stage when it divides `--batch`) = pipelined groups. **Serial windows
  are the only ones that can carry per-slot DFlash2 drafts on a split.**
- **Replicas instead of a split**: the server runs independent engines per card
  (`--replicas 2` with `"gpu": [0, 1]`, or an explicit `replicas` list with per-replica
  `gpus`/`args`). Each replica is a full model copy: its own dense weights, its own 10,240-expert
  VRAM arena, its own pinned KV pool, its own PLE I/O. The router prefers replicas with free
  capacity and keeps prompt-prefix affinity (docs/QWEN4_FAST.md; `strata_control` in the tarball).
  Independent queues, zero cross-GPU dependencies — but hot experts and PLE traffic duplicate.
- **Peer/helper tiers**: `--peer-device N` (second GPU as an adaptive expert tier over P2P;
  rows over PCIe; not with `--layer-split`) and `--expert-cache-device1..3 N|auto` (fill extra
  cards with experts). With `STRATA_DISJOINT_ADAPT=1` the primary cache avoids promoting experts
  a helper already holds (docs/DISJOINT_EXPERT_CACHE.md; opt-in, default off).
- **Host asymmetry on this box**: GPU1 is a **Gen5 x8** link (half the bisection of GPU0's x16).
  For a layer split, the stage on GPU1 is the likely expert-stream/hand-off bottleneck; for
  replicas, the x8 card simply caps its own card's I/O. `--pcie-frac`/`STRATA_PCIE_*` exist for
  steering missed-expert traffic between the pinned arena's DMA share and CPU compute.
- **Mixed-arch guard** (informational): a split across an sm_120 and a non-sm_120 card forces
  `STRATA_SM120_PERF=0`; two 5090s are uniform cc 12.0, so the Blackwell arms are available on
  both in non-exact preset mode.

## 7. Native 1M context (source-verified)

- The checkpoint declares 1,048,576 (model card + GGUF `context_length`), and the fork runs it:
  solo 1M on one RTX 5090 with `--max-context 1048576 --kv int8 --kv-resident 20480` measured
  **582–643 tok/s decode** with DFlash2 Q8 (fork's NVFP4 trunk, n=3, 122K needle 3/3) —
  fork-published number on their host, not ours.
- **RoPE bookkeeping warning**: with rope type `none` (the trained rotation), the engine warns
  when `--max-context` exceeds the *trained* context it reads from the GGUF metadata
  (`rope.scaling.original_context_length`), defaulting to **262,144** when absent — the 3090
  campaign hit exactly this at 524,288 ("the warning uses a default RoPE bookkeeping value").
  It is a warning, not a capability limit; to align bookkeeping with the checkpoint, pass
  `--yarn-orig-ctx 1048576` (the flag feeds `rope_cfg.orig_ctx` used for the warning; no
  scaling is applied since the model is natively 1M — do **not** add `--rope-scaling` unless
  the benchmark shows degradation past 262,144, which would be a new finding).
  **Verify action for the parent**: after downloading, dump the GGUF metadata of shard 1 and
  record whether `rope.scaling.original_context_length` is present and its value.
- 1M KV math: 10.31 GiB int8 per session fully in VRAM; with `--kv-resident 20480` the VRAM
  window is ~0.21 GiB/session and ~10.1 GiB/session sits in pinned host RAM. Four 1M sessions ≈
  **~40.5 GiB pinned host KV** — the dominant host-RAM/heat item of the optional phase.
- The fork's 3× V100 doc also records a 1M-total 8-slot run at 200.2 tok/s aggregate
  (24–51/stream) and notes "Pinned K/V for the full context is 3.09 GiB" for that 1M/8-slot
  config — the 3.09 GiB figure is unexplained by the per-token math (~10 GiB expected) and may
  reflect per-stage pinning across the 3-way split; flagged as a **doc inconsistency to resolve
  empirically** by reading the engine's own pin report on the 5090, not to be propagated as a
  budget number.

## 8. Topology feasibility for 2× RTX 5090 32 GiB

All VRAM figures below are **predictions** built from §4 anchors (3090-measured expert arena,
doc byte counts); the parent's first run should confirm them against engine log lines
(`expert_slots`, `expert_cache_mib`, `vram_free_mib`, KV/pin reports).

Common single-engine footprint (UD-IQ4_XS, DFlash2, 1M-class buffers): trunk ≈3 GiB + experts
16.25 GiB + DFlash2 ≈0.5–1 GiB + prefill/verify buffers ≈1–2 GiB ≈ **21–22 GiB** on one card
(≈1.5 + 8.1 + 0.5–1 + 1–2 per card on a 20/20 split), leaving **~10 GiB** for KV on a single
card.

**Source-verified stage carve (layer split), rev 9595b031** — `generate.cpp` ~8103–8112, ~8165,
~8467–8497: every session (the main/solo session **and** each `--batch` slot session, per stage,
`bslot_ss`) is sized by `strata::core::session_bytes(g, o.max_context, K, lb, le)` **for that
stage's own layer range only** — "a stage that runs [lb, le) carves only those layers' GDN rows
and QSA pools" (before this carve every stage held all 48 layers' state). On a split, K/V is
**distributed by layer ownership, not replicated**: the carves across both cards sum to one
full-model session. Consequence: with `--batch N` the engine pre-carves **N+1 sessions**
(solo main + N slots), so aggregate KV = `(N+1) × (full-model per-session KV)` split across the
cards; `--kv-resident 0` keeps the whole context of every carved session in VRAM (no pinned
pool), and the spill walk (`split_walk::next_kv_window`, min `qsa_kv_resident_min()` = 20480
cells/layer) only shrinks the window when a card cannot start, streaming the rest from pinned
RAM. Pinned-KV pools: the engine reports "the slots' K/V takes X GiB of pinned RAM each" per
**slot** session (~8455); whether the solo main adds its own pool in batch mode is not settled
from source — pinned cells below count slot pools only; confirm from the first run's log.

| # | Topology | 3 × 512K | 4 × 1M | Host pinned (KV) | DFlash2 |
|---|---|---|---|---:|---|
| T1 | **Two single-GPU replicas** (GPU0: `--batch 2`, GPU1: `--batch 1`), `--kv int8 --kv-resident 65536` | fits: ~23–24 GiB/card; all-GPU KV not possible here (3 carved sessions on GPU0 alone = 15.5 GiB KV + 21–22) | 4×1M not on 1 card; 2×1M/card streaming: ~23–24 GiB VRAM + ~20 GiB slot pools; all-GPU not feasible (3 × 10.31 = 30.9 GiB KV alone) | ~5.2 GiB × 3 slot pools ≈ **~15.5 GiB** | per-slot drafters on the 2-slot replica; solo drafter on the 1-slot replica |
| T2 | **One engine, `--layer-split 20`/`auto` over [0,1], `--batch 3`, `--batch-groups 1`** + STRATA_BATCH_DF2 | **all-GPU (`--kv-resident 0`): 4 carved sessions × 2.58 ≈ 10.3 GiB KV/card + ~10.5 model/buffers ≈ 21–22 GiB/card — fits**; streaming (65536): ~13–14 GiB/card | **int8 all-GPU does not fit** (5 × 5.16 = 25.8 + ~11 ≈ 36–37/card); **q4_0 all-GPU fits: 5 × 2.81 = 14.1 + ~11 ≈ 25–26/card**; streaming (20480): ~12–13 GiB/card | all-GPU: **0 pinned**; streaming: 3 × 5.2 ≈ 15.5 GiB (3×512K), 4 × 10.1 ≈ **40.5 GiB** (4×1M) | per-slot drafters, **serial windows only** |
| T2′ | As T2 with `--batch-groups 2` (pipelined, 3 slots → 2 groups) | fits | fits (4 slots → 2 groups) | same | **no slot drafts** (lookup drafting only); 25–30% faster than serial at 4 streams per fork V100 data |
| T3 | **One engine on GPU0 alone, `--batch 3`** (GPU1 idle or later overflow) | fits (streaming): ~24–26 GiB; all-GPU not feasible (4 carved sessions = 20.6 GiB KV + 21–22) | 4×1M streaming: ~23–24 GiB VRAM fits on paper | streaming: 3 × 5.2 ≈ 15.5 GiB (3×512K), 4 × 10.1 ≈ 40.5 GiB (4×1M) | per-slot drafters, single card, single Gen5 x16 link for all expert I/O |
| T4 | **Solo 1M probe** on one card: `--max-context 1048576 --kv-resident 20480`, `--batch 1` | — | 1 session | ~10.1 GiB | solo drafter; mirrors the fork's documented 5090 1M config |

Feasibility verdict:

- **3 × 512K: feasible on every topology**, VRAM-wise. **All-GPU KV on the split
  (`--kv-resident 0`) is predicted to fit: 4 carved sessions × 2.58 ≈ 10.3 GiB KV/card +
  ~10.5 model/buffers ≈ 21–22 GiB of 32 per card** (≈38 GiB aggregate of 64), and it removes the
  pinned pool entirely — the heat-motivated first test. T1 and T3 are the simplest (streaming
  only); T2/T2′ pools both cards into one engine (single expert arena, one PLE I/O stream) at the
  cost of inter-stage hand-offs and the serial-vs-pipelined draft trade.
- **1M sessions: all-GPU int8 fits 3×1M only borderline** — 4 carved sessions × 10.31 = 41.25 GiB
  KV + ~22 GiB model ≈ 63 of 64 GiB aggregate (~31.5/card); the first run decides. **4×1M int8
  all-GPU does not fit** (5 × 10.31 = 51.5 + ~22 ≈ 74); **4×1M q4_0 all-GPU fits** (5 × 5.625 =
  28.1 + ~22 ≈ 50–52 aggregate). Streaming forms remain as fallbacks (T2/T2′, 20480 window;
  T3 single-card is VRAM-plausible but concentrates 4 × ~10 GiB slot pools plus all expert/Prefill
  I/O on one link — TTFT for four 1M prompts is the expected failure mode, not memory).
- **Fully-resident KV + fully-resident experts**: on one 32 GiB card this works for a single 512K
  session (21–22 + 5.16 ≈ 27 GiB, ~4 GiB headroom — tight) but not for 3 sessions; **on the split
  the per-stage carve changes the verdict** (N+1 carved sessions, KV by layer ownership, §8):
  3×512K all-GPU fits, 3×1M int8 is the borderline line, 4×1M needs q4_0 KV or streaming.
  Experts are fully resident in every topology above; PLE is fully resident only via
  `--ple-io ram` (10.72 GiB mlock — the heat-sensitive choice; `direct` keeps it off RAM at the
  cost of NVMe traffic on every token path).
- **Host RAM/heat** (user constraint): 377 GiB MemTotal leaves headroom even at 4×1M streaming
  (~40.5 GiB slot pools + 10.72 GiB PLE-ram + OS), but pinned KV plus mlocked PLE plus
  page-cache churn is the thermal/bandwidth cost; all-GPU split KV (T2 `--kv-resident 0`) removes
  the pinned pool for those sessions, which is why the matrix puts it first. The 3090 host
  showed the 512K streaming pool costs ~5.16 GiB pinned per session (measured) — plan on ~5.2
  GiB/session at 512K and ~10.1 GiB/session at 1M. Monitor `MemAvailable` and RAM temperature
  during the campaign.

## 9. Optimal bounded matrix (proposal for the parent's campaign)

Parity baseline environment (the 3090 campaign's, all still valid on this revision):
`STRATA_QWEN4_FAST=exact` plus `STRATA_SELECT_TWO_PASS=1 STRATA_KV_PREFETCH=1
STRATA_DEQUANT_WIDE=1 STRATA_DF2_ATTN_MODE=causal`. The `exact` preset engages the universal
switch set (HC Q8 tiling/up, GDN tiled, dense INT8 TC cp.async/stack, MMVF rows, router wide,
NVFP4 sub-warp, QSA batch 24/64, DF_PLE, batch fixed graph/PLE overlap/GDN groups/self-commit,
**STRATA_PIPED_CONCURRENT=1**) but skips HC-Q8 weight quant, dense split-K, FP16 selector,
Blackwell MXFP8 prefill, and the turbo set (see `apply_qwen4_fast_defaults`).

Shared flags for every arm: `arch qwen4exp_q4_lite`, `--pack pack-iq4xs`, `--native`/
`--native-dense-gguf qwen4-iq4xs-trunk40.gguf`, `--ple-gguf <shard2>`,
`--expert-profile expert-profile-40x256.bin`, `--prefill 2048`, `--no-prefill-borrow`,
`--kv int8`, `--spec 6`, `--draft dflash2`, `--draft-tap block-input`, `--draft-fallback none`,
`--lookup-max-t 6`, `--draft-conf 0.35`, `--suffix-draft 0`, `--vram-reserve-mib 700`.

| Arm | Purpose | Topology / key deltas | Sessions |
|---|---|---|---|
| P0 | asset/smoke + sm120 end-to-end; confirm expert residency count, RoPE warning state, KV/pin log lines | T4 solo on GPU0, `--max-context 1048576 --kv-resident 20480 --yarn-orig-ctx 1048576`, exact preset | 1×1M |
| A1 | 3×512K baseline | T1: two replicas (`--replicas 2`, `gpu [0,1]`, replica0 `--batch 2 --max-context 524288 --kv-resident 65536`, replica1 same with `--batch 1`) | 3×512K |
| A2 | 3×512K pooled, drafts on, **all-GPU KV (first test: no pinned pool)** | T2: `--layer-split 20` (A/B vs `auto`), `--gpu 0,1`, `--batch 3 --batch-groups 1`, `--kv-resident 0`; streaming `--kv-resident 65536` only if a card's carve does not fit (engine warns/starts the spill walk) | 3×512K |
| A3 | 3×512K pooled, pipelined | T2′: as A2 with `--batch-groups 2` (no slot drafts) | 3×512K |
| A4 | PLE residency A/B | repeat the best of A1–A3 with `--ple-io ram` vs `direct` (host temp + pinned RSS + rate) | 3×512K |
| B1 | 1M feasibility, pooled | T2/T2′: `--max-context 1048576 --yarn-orig-ctx 1048576 --batch 4`, groups 1 vs 2; start `--kv-resident 0` int8 (borderline: ~31.5 GiB/card predicted) → fall back to `--kv-resident 20480` streaming if the carve does not fit | 4×1M |
| B2 | 1M KV quant A/B (if int8 all-GPU does not fit / pinned heat binds) | as B1 with `--kv q4_0` (5,760 B/token; 4×1M all-GPU ≈ 28.1 GiB KV aggregate predicted; streaming variant pins 4 × ~5.5 ≈ 22 GiB) | 4×1M |
| C1 | preset A/B on the winner | best topology, `STRATA_QWEN4_FAST` default (non-exact) vs `exact` | 3×512K |

Per arm record: per-stream decode tok/s, TTFT at the full cold prompt, expert residency
(10,240/10,240?), pinned host KV GiB (engine report), per-card VRAM peak (nvidia-smi samples),
host `MemAvailable` delta + RAM temps, draft acceptance/drafter rounds (engine telemetry), and
whether DFlash2 slot drafts actually engaged (`STRATA_BATCH_DF2` warning lines are the failure
signal). Keep the 3090 numbers as the parity anchor for UD-IQ4_XS (2,505.6 prefill / 160.6
decode at 512K on the 3090, exact preset) only as a floor reference; no 5090 rate prediction is
made in this document — A1–A3 establish the 5090 baseline before any 1M arm.

## 10. Source-verified limitations and risks (do not propagate as capabilities)

1. **DFlash2 on a layer split is serial-only** (`--batch-groups 1`); pipelined groups run no
   slot drafts. With 4 slots the serial 8-row window has no spare rows, so draft gain → 0;
   A2 (3 slots, serial) is the sweet spot for drafts-on-a-split, T2′ for speed.
2. **No PLE/Engram GPU residency exists** — the best available is `--ple-io ram` (host mlock).
   Any "fully resident Engram" claim is a host-RAM claim, not a VRAM claim.
3. **No continuous batching / chunked prefill**: a fresh long prefill degrades concurrent
   decoders; the fork's mitigation is `STRATA_PIPED_CONCURRENT=1` (already in the preset
   universal set) — fork V100 data: 3 writers + 1×45K reader 9–33 → 29–47 tok/s.
4. **Turbo set is disabled for DFlash2 and batch-MTP runs** (source-verified §5.5), so the
   fork's headline 2,710 tok/s (b128, 1K context, no drafter) does not bound our batched
   DFlash2 runs from below.
5. **Draft cap defaults to 6** on 32 GB Blackwell (`--draft-cap`); don't assume 8/12.
6. **RoPE bookkeeping default 262,144** will warn at any `--max-context` above it until
   `--yarn-orig-ctx 1048576` (or the GGUF carries the metadata) — see §7.
7. **Doc inconsistency**: the 3.09 GiB "pinned K/V for the full context" line in
   docs/QWEN4_35B.md §4 does not reconcile with 10,560 B/token × 1M ≈ 10.3 GiB — treat the
   per-token figures (source-verified two ways: docs/QWEN4_35B.md §5 table "fp16 20,480 B /
   int8+fp8 10,560 / k8v4 8,160 / q4_0 5,760 B per token" and the CLI help per-cell bytes) as
   authoritative; confirm actual pin sizes from the engine log on the 5090.
8. **Asymmetric PCIe (x16/x8) and no P2P** — P2P measured unsupported: `nvidia-smi topo -p2p r/w`
   → GNS in both pair directions (2026-12-07), corroborating the 2026-09-20 digest's "NVIDIA
   reports peer read/write unsupported". Layer-split hand-offs and all expert streaming ride
   host RAM + per-card links; GPU1's x8 link is the likely throttle in T2 arms. No NVLink:
   "two 32 GiB cards" is not a 64 GiB pool.
9. **Per-slot drafters cost VRAM each** (~0.9 GB-class per the engine's MTP comment; DFlash2
   rings are smaller but buffers add up at 3–4 slots) — the VRAM predictions in §8 already
   include a drafter budget; verify on the first A1/A2 run.
10. **`--batch-mtp` is refused on pipelined groups and "needs VRAM per slot"**; MTP (the
    Q8_0 sidecar, 1.87 GiB, +15–27% decode in the fork's V100 data) is the alternative drafter
    if DFlash2 slot drafts underwhelm on the split — but the goal is DFlash2, so this is a
    fallback, not a matrix arm, unless B1 shows DFlash2 is unusable at 4×1M.
11. **Production vLLM TP2 currently occupies both GPUs (~28–29 GiB each)** — every arm requires
    the vLLM service to be down or moved; that is a parent decision, and this assessment makes
    no change to it.
12. **UD-IQ4_XS + this fork is a demonstrated combination** (the 3090 campaign, same revision),
    but only on sm_86; sm_120 has never run it. The sm120 risk is kernel/rounding behaviour,
    not asset compatibility — P0 exists to catch that first.

## 11. Alternative quant sources (only as warranted)

The target is UD-IQ4_XS; list the alternatives only where a measured constraint forces them:

- [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata):
  vendor packs (Compact 11.49 GB / Balanced 22.64 GB / Ultra 28.08 GB, `.strata` + PLE-Q4/Q8 +
  MTP + tokenizer, SHA256SUMS.txt). **Warranted only if** the Unsloth trunk proves slower or the
  pack format fits memory better; the 28.08 GB Ultra is the closest VRAM profile to our
  single-card 32 GiB budget and is what the fork's "made for 32 GiB cards" row describes. Not
  needed for the bounded matrix.
- [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) via
  `terminal/tools/nvfp4_convert.py` + `iq_pack.py` (fork doc Option A; 16.9 GiB expert pack,
  "recommended on RTX 50/40/30 cards"): the fork's 5090 benchmarks (including the 1M DFlash2
  numbers) are **NVFP4-based** — use it as the A/B trunk in C1 only if the parent wants to
  separate quant effects from topology effects. Requires torch/safetensors/transformers in the
  venv and ~2× the source checkpoint on disk during conversion.
- [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): vLLM/SGLang-format
  FP8 — not a Strata input; only relevant if the campaign abandons the fork. No action.

## 12. Open items for the parent (verification, not research)

1. Dump GGUF metadata (shard 1) after download: confirm `rope.scaling.original_context_length`,
   `context_length`, and that the PLE tensor lives in shard 2 as documented.
2. Confirm the 5090 log's expert residency (expect 10,240/10,240 in every arm) and the engine's
   own pinned-KV report vs the §4 predictions; resolve the 3.09 GiB doc line (§10.7).
3. Host facts resolved 2026-12-07: DIMMs 4×96 GiB (377 GiB total, dmidecode), power caps both
   500 W, P2P GNS both directions. Remaining before B1: RAM thermal/stop policy, and whether the
   solo main session adds a pinned pool on top of the slot pools (§8 note — read the engine log).
4. Decide vLLM TP2 disposition for each campaign window; nothing in this document touches it.
5. If A2 shows DFlash2 slot drafts off (warning line), fall back to A3 (pipelined, lookup-only)
   and record the reason verbatim — the engine prints it.
