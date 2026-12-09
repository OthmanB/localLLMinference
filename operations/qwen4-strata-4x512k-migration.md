# Dual RTX A5000: Qwen4 Strata, four 512K RAM-KV sessions

Monstera's RTX 5090s were replaced by two 24 GiB RTX A5000s after overheating.
The profile keeps four independent 524288-token contexts and the same model,
public API and credentials. INT8 KV now streams from host RAM; all 10240 experts
remain GPU-resident. The cards retain their native 230 W limits; the fan-only
`nvidia-a5000-fan-control.service` sets both fans to a constant 85% at boot
and is ordered before Strata. No software power-limit command is applied.

Use the [OpenCode / OMP guide](clients-rtx5090-qwen4.md), not the separate RTX
3090 host's port-8088 examples. The legacy vLLM migration/rollback procedures
below are retained for reference, not qualified recovery on the A5000s.

## Update the installed Qwen4 stack after hardware replacement

Pause clients and stop the Qwen4 backend and gateway before updating. The
installer refuses a running backend/gateway or active/enabled legacy vLLM units.
It backs up private files under root-only `/var/lib/ai-server/qwen4-a5000-backup-*`,
preserves the existing gateway key, merges public overlays into the current
private environments, installs the RAM-KV configuration, and disables the
obsolete power/fan policy and historical vLLM recovery oneshot. It enables and
starts the separate 85% fan service without changing power limits or starting
the backend.

From `/home/michel/LLMs-tests/localLLMinference`:

```bash
sudo systemctl stop ai-qwen4-strata-gateway.service ai-qwen4-strata.service
sudo operations/deploy-qwen4-strata-cutover.sh --update-stopped
sudo systemctl start ai-qwen4-strata.service
```

Every startup checks four slots, 524288-token context, all 10240 GPU experts,
INT8 KV with `kv_resident=262144`, no expert arena, and serial DFlash2 windows.
Verify authenticated readiness, streaming and tools, four retained independent
prefixes, overlapping cached decode, temperatures, available RAM and zero process
swap before resuming clients. A scaled acceptance probe may use
`--mode full --target-tokens 8192 --followup-tokens 256`; it still allocates 512K
per slot, but is not a full-context speed result. Defaults remain 515K input
and 8192 follow-up tokens. Supply private environments and the run-config
credential through systemd as the deployment validator does, never CLI keys.

If four streams decode too slowly, requalify a three-slot RAM-KV profile with
the same 524288-token allocation; change gateway admission and readiness
expectations together. Do not lower context or KV precision as a fallback.

## Selected deployment

| Setting | Value |
|---|---|
| Public model ID | `qwen4-35b-a3b-q4-strata-native` |
| Public API | Existing host, port **8080**, `/v1`; existing API key unchanged |
| Private backend | `127.0.0.1:18081` only |
| Model/runtime | Qwen4-35B-A3B UD-IQ4_XS, pinned Noir-Lime/Strata `9595b031`, Q4 DFlash2 |
| GPU layout | GPUs 0/1, 20/20 layers, **4 independent 524288-token windows** |
| Residency | All 10240 experts on GPUs; INT8 host KV with 262144 resident cells per layer; Engram/PLE direct SSD I/O |
| Cooling | Both fans fixed at 85% by the boot-enabled fan-only service; native 230 W/card limits unchanged |
| CPU/host memory policy | CPU IDs 0–7, eight expert workers, no expert arena or extra conversation-parking pool, no process swap |
| Workspace | Prefill chunks 1024; no prefill borrowing |
| Ingress | Four active leases, four pending requests, scheduler running limit three, threshold zero gates **all** requests |
| Deadlines | Gateway queue/upstream 1800 s; Strata internal queue 4 / 600 s |
| Metrics | Existing exporter listen address and port **9108** preserved; new model labels and accounting state |
| Acceptance thermal stops | GPU core 88°C (firmware target 84°C, operating maximum 90°C); CPU 85°C |

The [historical capacity report](../research/qwen4-rtx5090-capacity-and-speed-2026-12-07.md)
measured RTX 5090s with all-GPU KV. It does **not** qualify the A5000 RAM-KV
profile or promise its decode speed. DIMM temperatures were unavailable in
those runs; sustained RAM thermal safety still needs observation.

Active concurrent slots are not an arbitrary saved-session store. With zero
extra parking budget, idle/serially initialized histories can miss the cache
and require prefill again. Clients must send complete histories, as before.
The host-KV allocation is for active sessions, not an extra parking cache.

## Boot setup and lightweight validation

The serving configuration is `config/ai-qwen4-strata.json`, installed root-only
as `/etc/ai-server/ai-qwen4-strata.json` and supplied through `LoadCredential`.
The backend requests and starts after `nvidia-a5000-fan-control.service`; the
gateway and GPU monitors start after the backend's loaded-state check.

Enable the complete stack for subsequent boots without restarting running
inference:

```bash
sudo systemctl enable \
  nvidia-a5000-fan-control.service \
  ai-qwen4-strata.service \
  ai-qwen4-strata-gateway.service \
  ai-qwen4-strata-metrics.service \
  ai-qwen4-strata-monitor@0.service \
  ai-qwen4-strata-monitor@1.service
systemctl is-enabled \
  nvidia-a5000-fan-control.service \
  ai-qwen4-strata.service \
  ai-qwen4-strata-gateway.service \
  ai-qwen4-strata-metrics.service \
  ai-qwen4-strata-monitor@0.service \
  ai-qwen4-strata-monitor@1.service
systemctl show ai-qwen4-strata.service -p Wants -p After
nvidia-smi --query-gpu=index,fan.speed,power.limit --format=csv
```

Expected: all six units enabled, the fan service active/exited successfully,
both fans at 85%, and both power limits still 230 W. The fan service is a
oneshot: active/exited is its normal successful state. The obsolete
`nvidia-qwen3.8-gpu-policy.service`, legacy vLLM units, and
`ai-qwen4-strata-recovery.service` must remain disabled.
Enablement and ordering checks are not a real reboot test; reboot only in an
explicit maintenance window.

The following checks installed credentials/configuration, full expert residency,
four 512K slots, loopback-only binding, model discovery, authenticated readiness,
and unauthenticated 401 responses. It does not run generation or a long stress
test, and does not put API keys on the command line:

```bash
sudo /usr/bin/python3 - <<'PY'
import sys
sys.path.insert(0, '/home/michel/LLMs-tests/localLLMinference/operations')
import promote_qwen4_512k as deploy
print(deploy.validator('configuration'))
deploy.private_ready()
print('Private backend capacity and loopback checks passed')
print(deploy.validator('public'))
PY
```

## Measured speed and thermal qualification

The 2026-12-09 bounded test used the configuration above, four independent
8174-token uncached prompts, and 1024-token cached continuations on all four
streams. All decode intervals overlapped; independent prefixes were retained.
The 524288-token allocation stayed in place, but these are **8K-history results,
not near-512K performance or sustained-load guarantees**.

| Measurement | Result |
|---|---:|
| Uncached prefill, pooled rate | 2725 tokens/s |
| Uncached prefill, per-request range | 2291–5373 tokens/s |
| Cached decode, per stream | 66.9–70.5 tokens/s |
| Aggregate cached decode | 262.7 tokens/s |
| Peak VRAM, GPU 0 / GPU 1 | 21.0 / 21.9 GiB |
| Peak process-tree PSS | 31.5 GiB |
| Process-tree swap | 0 |
| Peak GPU core / CPU sensor reading | 57 / 73.5°C |

Pooled prefill is total uncached tokens divided by the sum of engine-reported
prefill durations, excluding gateway queue time. Prefill rates must not be added
across requests: prompt work is admitted serially. Aggregate decode uses total
generated tokens over the first-to-last generation interval across streams,
not the sum of individual rates. Authenticated non-streaming, SSE, tool calls,
and normalized exporter accounting passed in this bounded test. Raw results
remain root-only at
`/var/lib/ai-server/qwen4-a5000-kv262144-fan85-8k-decode.json`, outside the repository.

The current profile's four-session approximately 515K-input attempt stopped
when the CPU sensor reading reached 86.625°C, above the configured 85°C cutoff.
GPU cores were 58–60°C at the stop, with no process swap. This was a maximum
reading from the CPU's `k10temp` sensor group, **not a DIMM temperature**.
Other CPU-intensive workloads were present; the measurement does not isolate
their contribution from inference.

**RAM overheating has been reported on this system. DIMM temperatures are not
monitored by these probes, so RAM thermal safety is not qualified.** A larger
GPU KV cache still retains the full authoritative KV copy in host RAM.
Avoid further long stress tests until DIMM monitoring and cooling are addressed;
do not relax the CPU cutoff or treat the successful bounded test as proof that
long-context operation is thermally safe.


## Prepared files and dependencies

- `config/ai-qwen4-strata.json`: four-slot A5000 RAM-KV configuration, with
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
CUDA13 release (including native `sm_86`), IQ4_XS trunk/pack/tokenizer, IQ4_NL
PLE shard, expert profile, Q4 DFlash2 pack, and `production-venv`.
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

## Historical legacy-vLLM migration: stage only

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

## Historical legacy-vLLM migration: activate in a maintenance window

Pause inference clients first. Both stacks cannot coexist in these GPUs.
The public API will be unavailable during model replacement and validation;
keep clients paused until the command reports acceptance.

```bash
sudo operations/deploy-qwen4-strata-cutover.sh --activate
```

The operation runs in a supervised systemd transaction, not the caller's shell:

1. Require three idle scheduler observations; gracefully drain the old gateway
   with a bounded 1800 s stop budget, then stop the old owned units.
2. Require at least 22000 MiB free on **each** GPU without killing unrelated
   GPU users. GPU power limits and the GPU 0 RAG process are not modified.
3. Start Strata. Every startup checks loaded model identity, four slots,
   full 10240-expert residency, streamed INT8 KV with 262144 resident cells,
   zero expert arena, and serial DFlash2 windows. The gateway and monitors
   are ordered after that startup check.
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
| `profile` | `rtx5090-qwen4-strata-4x512k` | `a5000-qwen4-strata-4x512k-ramkv` |

Keep the existing `host_id` and instance address. GPU UUIDs change with the
replacement cards; the exporter discovers the current devices. Prefer
current-series queries instead of fixed GPU UUIDs or model IDs:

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

## Historical rollback — not qualified on the A5000s

Do not invoke this rollback on the replacement cards without separately
qualifying the old vLLM profile and replacing its obsolete GPU-policy dependency.
The A5000 update disables the old boot recovery unit for this reason.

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
