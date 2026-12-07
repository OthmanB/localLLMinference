# Dual RTX 5090: Qwen4 Strata migration, four 512K sessions

**Active on Monstera.** The four-session public-ingress acceptance completed;
the prior vLLM units are disabled rollback targets. For client configuration,
use the [RTX 5090 OpenCode / OMP guide](clients-rtx5090-qwen4.md), not the separate
RTX 3090 host's port-8088 examples. The commands below remain the preparation,
activation, and recovery procedure for this workstation.

This is a **staged, opt-in replacement** for the existing Qwen3.8-27B vLLM TP2
stack. Staging neither stops nor restarts vLLM, changes its credentials, nor
changes boot enablement. Do not start the new model units by hand: use the
guarded transition below.

## Selected deployment

| Setting | Value |
|---|---|
| Public model ID | `qwen4-35b-a3b-q4-strata-native` |
| Public API | Existing host, port **8080**, `/v1`; existing API key unchanged |
| Private backend | `127.0.0.1:18081` only |
| Model/runtime | Qwen4-35B-A3B UD-IQ4_XS, pinned Noir-Lime/Strata `9595b031`, Q4 DFlash2 |
| GPU layout | GPUs 0/1, 20/20 layers, **4 independent 524288-token windows** |
| Residency | All 10240 experts and INT8 KV on GPUs; Engram/PLE direct SSD I/O |
| CPU/host memory policy | CPU IDs 0–7, eight expert workers, no expert arena or extra conversation-parking pool, no process swap |
| Ingress | Four active leases, four pending requests, scheduler running limit three, threshold zero gates **all** requests |
| Deadlines | Gateway queue/upstream 1800 s; Strata internal queue 4 / 600 s |
| Metrics | Existing exporter listen address and port **9108** preserved; new model labels and accounting state |

The [measured capacity report](../research/qwen4-rtx5090-capacity-and-speed-2026-12-07.md)
qualifies this model/profile. Four sessions had little margin over 160 tok/s
per stream in that single repeated-code workload. This is not a throughput
SLA or a model-quality evaluation. DIMM temperatures were unavailable, so RAM
thermal safety remains unqualified.

Active concurrent slots are not an arbitrary saved-session store. With zero
extra parking budget, idle/serially initialized histories can miss the cache
and require prefill again. Clients must send complete histories, as before.
No extra host-KV/parking RAM is enabled to conceal that tradeoff.

## Prepared files and dependencies

- `config/ai-qwen4-strata.json`: exact measured four-slot configuration, with
  the production model ID and strict model-name checking.
- `config/ai-qwen4-strata-{gateway,metrics}.env`: public setting overlays,
  **not** standalone replacements for private environments.
- `config/ai-qwen4-strata-requirements.lock`: hash-locked Strata HTTP runtime,
  gateway, and focused QA dependencies. No vLLM or Torch runtime dependency.
- `systemd/ai-qwen4-strata*.service`: backend, authenticated gateway, exporter,
  two GPU monitors, and interrupted-transition recovery.
- `promote_qwen4_512k.py`: stage, supervise, drain, validate, commit, recover.
- `../tools/qwen4_strata_live_validation.py`: credential-aware deployment and
  public-ingress acceptance probes. It never accepts API keys in CLI arguments.

Required assets remain under
`/home/michel/LLMs-tests/rtx5090-qwen4-bench/`: the pinned Strata checkout and
CUDA13/sm_120 release, IQ4_XS trunk/pack/tokenizer, IQ4_NL PLE shard, expert
profile, Q4 DFlash2 pack, qualification record, and `production-venv`.
**Do not delete this directory as disposable benchmark output.** No weight
copy or model download is needed for this host's migration. Model/drafter
revisions and preparation provenance are in the capacity report and
`models/manifest.json` there.

If the standalone environment must be recreated, first ensure it is absent,
then run as `michel` from the repository root:

```bash
VENV=/home/michel/LLMs-tests/rtx5090-qwen4-bench/production-venv
test ! -e "$VENV" || exit 1
uv venv --python /usr/bin/python3 "$VENV"
uv pip sync --python "$VENV/bin/python" --require-hashes operations/config/ai-qwen4-strata-requirements.lock
```

Do not regenerate the lock or update the measured runtime/model while preparing
an activation; such a change needs requalification.

## Stage only — safe while vLLM is running

From `/home/michel/LLMs-tests/localLLMinference`:

```bash
operations/deploy-qwen4-strata-cutover.sh --check
sudo operations/deploy-qwen4-strata-cutover.sh
```

The stage command requires the expected healthy, authenticated legacy stack
and an inactive/disabled candidate. It merges only the public setting overlays
onto private copies of the current gateway/exporter environments, preserves
host/listen settings, and privately copies the existing gateway key file.
Old files and old accounting state are untouched.

Installed private files stay root-only in `/etc/ai-server`. The backend reads
its run configuration through systemd `LoadCredential`; do **not** loosen that
directory's permissions for the service user. A credential-fed oneshot checks
the actual service-user configuration. The command verifies units, hashes the
prepared runtime/model inputs once, and records file identities and hashes in
root-only `/var/lib/ai-server/qwen4-strata-staged.json`. Activation rejects
changed inputs or a changed runtime inventory; stage again after deliberate
changes. Large immutable inputs use metadata/identity checks at activation;
small inputs are additionally rehashed.

## Activate — only in an explicit maintenance window

Pause inference clients first. Both stacks cannot coexist in these GPUs.
The public API will be unavailable during model replacement and validation;
keep clients paused until the command reports acceptance.

```bash
sudo operations/deploy-qwen4-strata-cutover.sh --activate
```

The operation runs in a supervised systemd transaction, not the caller's shell:

1. Require three idle scheduler observations; gracefully drain the old gateway
   with a bounded 1800 s stop budget, then stop the old owned units.
2. Require at least 30000 MiB free on **each** GPU without killing unrelated
   GPU users. GPU power policy and the GPU 0 RAG process are not modified.
3. Start Strata. Every startup, including subsequent boots/restarts, checks
   loaded model identity, four slots, full 10240-expert residency, all-GPU
   INT8 KV, zero expert arena, and serial DFlash2 windows. The gateway and
   monitors are ordered after that startup check.
4. Check authenticated readiness/model discovery, unauthenticated **401**,
   non-streaming output, and one tool-call protocol round trip (no tool is
   executed).
5. Submit four independent approximately 515K-token cold histories through the
   **real authenticated gateway**, then four cached continuations together.
   Require no truncation, retained prefixes, overlapping decode, GPU/CPU/memory
   safety telemetry, and correct normalized exporter/cache accounting. Record
   timings rather than enforcing a fragile single-run speed threshold.
6. Only after acceptance transfer boot enablement to Qwen4. The old vLLM
   weights, environments, units, and accounting state remain the rollback target.

This intentionally qualifies real ingress; it does not claim the static
scheduler gate distinguishes cold prompts from cached histories or reproduces
the benchmark client's separate two-cold/four-warm limits.

Failure invokes rollback. A protected root-owned control copy and
`ExecStopPost` recover after an interrupted transaction; a recovery oneshot,
armed at activation, handles an interrupted boot. The transaction journal and
acceptance results are root-only `/var/lib/ai-server/qwen4-strata-activation.json`.

## Client switch and service inspection

After acceptance, select **`qwen4-35b-a3b-q4-strata-native`** in clients. Keep the
existing API base URL and API key. The old model ID is not aliased to different
weights: it becomes a 404. This repository has no external-client configuration
to update automatically.

Complete provider definitions, context/output budgets and role assignments are
in the [OpenCode / OMP guide](clients-rtx5090-qwen4.md).

OpenAI chat, SSE, and tool-call compatibility are checked by activation.
Strata's JSON-schema output is **prompt-and-validate**, not constrained decoding;
clients requiring the latter must account for that semantic difference.

```bash
systemctl status ai-qwen4-strata{,-gateway,-metrics,-monitor@0,-monitor@1}.service
curl -H "Authorization: Bearer ${OPENAI_API_KEY}" http://127.0.0.1:8080/readyz
```

The two metric routes are deliberately different:

- Gateway scheduler: `/metrics?format=prometheus`, vLLM-named, model-labelled
  counters. The gateway also requests `Accept: text/plain`.
- Exporter: `/metrics/prometheus`, native `llamacpp:*`/`strata:*` counters,
  `metrics_format="strata"`, `runtime="strata"`. Uncached and cached prompt
  tokens are disjoint; cached tokens are not billed as uncached input again.

### Prometheus and Grafana on `rtx-4000-test`

Keep the existing Prometheus target **`100.114.27.79:9108`** and its 15 s scrape
interval. Its job label `ai-rtx5090-vllm-tp2` is historical: the target serves
the normalized metrics for whichever stack is active. Do not add a duplicate
Qwen4 scrape job or rename this job during cutover; neither is necessary, and
fixed `job` filters would otherwise need updating too.

After a successful activation, refresh Grafana and select **All** or the new
model/backend. For panels or alert rules with literal selectors, update:

| Label | Before | After |
|---|---|---|
| `backend` | `qwen3_8_vllm_tp2` | `qwen4_strata` |
| `model` | `qwen3.8-27b-q4-gpukv-native` | `qwen4-35b-a3b-q4-strata-native` |
| `profile` | `rtx5090-vllm-tp2` | `rtx5090-qwen4-strata-4x512k` |

The `host_id`, GPU UUIDs, instance address, and normalized GPU metric names
stay unchanged. Prefer current-series queries instead of fixed model IDs:

```promql
ai_backend_up{instance="100.114.27.79:9108"}
ai_model_up{host_id="monstera-rtx5090"}
ai_gpu_utilization_percent{host_id="monstera-rtx5090"}
```

The repository dashboard's Model selector already uses current
`ai_model_up == 1` series. A separately installed dashboard can still pin the
old selection or literal filters; its remote configuration must be checked
with Grafana access before claiming those panels or alerts were migrated.
Old model histories should remain in retention, not be relabelled as Qwen4.

`ai_model_up` deliberately has no `runtime` label; native Strata token counters
do have `runtime="strata"`. Readiness checks must select the model and both
GPU identities, not require a runtime label on the availability metric.

For verification on the monitoring host, query Prometheus at
`http://rtx-4000-test:9090` for the expressions above. The existing target
must remain `up=1`; model/backend availability follows the selected deployment.
Grafana's authenticated dashboard API/UI is separate from the public health
endpoint and is not updated by the local cutover command.

### Probe failures

The transaction surfaces a failing acceptance probe's actual stderr and saves
its full captured stdout/stderr in a root-only
`/var/lib/ai-server/qwen4-strata-<mode>-probe-failure-<timestamp>.json`.
Rollback still runs. Inspect that report before retrying; do not bypass the
acceptance gate merely because generation completed. Several minutes for four
near-full cold prefixes and long continuations is normal; a failure is not.

## Rollback

Pause clients and request the supervised restoration:

```bash
sudo operations/deploy-qwen4-strata-cutover.sh --rollback
```

Healthy candidate work is drained first. Failed/unreachable candidate work can
be cancelled during recovery. Only the owned Qwen4 units are stopped; the old
recorded unit states are restored and private health, original model identity,
and public authentication enforcement are checked. Select
`qwen3.8-27b-q4-gpukv-native` in clients again; URL and original key stay the same.
Do not remove legacy assets or rotate only one of the private credential copies
while retaining this rollback plan.
