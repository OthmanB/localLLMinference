# Monitoring

Prometheus and Grafana run on the monitoring host. The AI server exporter listens
on port 9108 and combines llama.cpp, `nvidia-smi`, host-memory, energy,
electricity-cost, and API-equivalent-cost metrics.

## RTX A5000 workstation (Monstera)

Prometheus and Grafana run on `rtx-4000-test`. Monstera's boot-enabled
`ai-qwen4-strata-metrics.service` exports on `100.114.27.79:9108`; keep the
historical Prometheus job name `ai-rtx5090-vllm-tp2`. The active profile is
`a5000-qwen4-strata-4x512k-ramkv`, with model
`qwen4-35b-a3b-q4-strata-native` and host ID `monstera-rtx5090`.

The Monstera dashboard UID is `ai-serving-monstera`; its title still contains
the historical vLLM TP2 name. Its KV cache (panel 9), Latency (panel 11), and
Model context / VRAM (panel 13) queries use the normalized `ai_model_*` metrics
with `job="ai-rtx5090-vllm-tp2"`. These selectors remain valid for Strata.
Do not replace this dashboard with the separate RTX 3090 dashboard or rename
the scrape job to repair missing series.

Strata's `/metrics/prometheus` contains counters and throughput, but not the
context, KV occupancy, or request-latency gauges. The exporter therefore also
reads the configured `stats_url`, `/metrics?requests=all`, without sending
inference requests. It exposes:

| Metric | Meaning |
|---|---|
| `ai_model_context_tokens` | Per-request window: 524288 tokens |
| `ai_model_kv_capacity_tokens` | Four logical serving windows: 2097152 tokens total |
| `ai_model_kv_used_tokens` | Sum of idle-slot held tokens and active-slot assigned prompt/generated tokens |
| `ai_model_ttft_seconds` | Mean first-engine-token time over retained successful requests, including engine queue and prefill but not gateway waiting |
| `ai_model_request_p95_seconds` | Nearest-rank p95 duration of retained successful requests from the current engine generation |
| `ai_model_vram_bytes` | Actual GPU allocation of processes in the configured model service's cgroup, per GPU |

KV occupancy is logical token occupancy in the runtime's exposed serving slots,
not allocated GPU bytes, KV cache hit rate, or the size of the resident GPU KV
window. The solo/staging state is not an extra public serving slot.
Latency uses Strata's bounded retained history (up to 500 finished requests);
cancelled/error requests and older engine generations are excluded. Missing
observations are omitted rather than reported as zero.

The backend's `systemd_unit` is `ai-qwen4-strata.service`. CUDA process
allocations come from `nvidia-smi` and are matched against that unit's
`cgroup.procs`; unrelated GPU processes are not charged to the model.
`ai_gpu_memory_used_bytes` remains whole-device usage, which can be higher.
`ai_backend_stats_up` and `ai_backend_process_metrics_up` distinguish unavailable
JSON/process telemetry from a healthy counter scrape. A failed optional input
does not hide otherwise healthy token counters.

Useful panel queries, scoped to this host:

```promql
ai_model_context_tokens{host_id="monstera-rtx5090"}
ai_model_vram_bytes{host_id="monstera-rtx5090"} / 1024^3
100 * ai_model_kv_used_tokens{host_id="monstera-rtx5090"}
  / ai_model_kv_capacity_tokens{host_id="monstera-rtx5090"}
ai_model_ttft_seconds{host_id="monstera-rtx5090"}
ai_model_request_p95_seconds{host_id="monstera-rtx5090"}
```

After installing the reviewed exporter and merging the public metrics overlay
into the existing private environment, restart **only**
`ai-qwen4-strata-metrics.service`. Do not restart inference, alter fan settings,
run a long benchmark, or overwrite a remote custom dashboard to repair metric
delivery. Confirm local series first, then query Prometheus at
`http://rtx-4000-test:9090/api/v1/query`. `up=1` with absent individual metric
families indicates a telemetry/parser gap, not necessarily a network failure.
Grafana dashboard inspection/import requires authenticated access.

## RTX 3090 host profile

The active serving profile is `flash512-qwen-single`, reported by
`ai_serving_profile_info{profile="flash512-qwen-single"}`. Expected model
labels are:

- `model="qwen3.8-flash-next-iq3_s"`, on `gpu="0"` and `gpu="1"`
- `model="qwen3.8-27b-atx-iq4xs-m-262144-gpu2"`, `gpu="2"`

All exporter-owned GPU and accounting series also include immutable `host_id` and
`gpu_uuid` labels. Do not identify a GPU solely by the global GPU index.

The Flash and Qwen contexts (`524288` and `262144`) and their GPU placement were
verified live through the gateway at promotion time. Historical `atx-dual`
series (the GPU1 replica and `muse-glimmer-30b-kquant17`) remain in Prometheus
retention but stop growing.

The dashboard should show request processing, prefill tokens/s, decode tokens/s,
cumulative prompt/generated tokens, GPU utilization, measured power draw and limit,
temperature, VRAM, host memory, energy, electricity cost, API-equivalent costs,
exporter/service health, active profile, per-replica health, gateway pool
counters, and cache observation status.

The exporter has two backends: the Strata Flash engine scraped at
`127.0.0.1:8082/metrics/prometheus` (labeled across GPUs 0 and 1) and the
llamAmpere replica at `127.0.0.1:8081` on GPU2. Never configure a retired
backend (Muse, GPU1 llamAmpere, or stock Qwen) at the same time: the exporter
rejects duplicate physical GPU ownership.

Exporter health metrics include:

- `ai_replica_up{backend,replica,model,gpu,gpu_uuid}` for each configured model
  server.
- `ai_backend_cache_observation_info{backend,model,mode}` and
  `ai_model_cached_input_accounting_info{model,gpu,gpu_uuid,mode}` for cache
  status. `mode="unobserved"` is the expected llamAmpere value; the Strata
  Flash backend reports `mode="observed"`.
- `ai_gateway_pool_route_decisions_total{pool,replica,reason}`,
  `ai_gateway_pool_affinity_hits_total`, `ai_gateway_pool_affinity_misses_total`,
  `ai_gateway_pool_saturation_rejections_total`, and
  `ai_gateway_pool_cold_failover_total` for bounded gateway counters.

Gateway pool metrics contain only configured pool, replica, and reason labels;
session IDs are never labels or logs. The gateway `/metrics` input is
unauthenticated but bounded, while the exporter endpoint remains firewall-limited
to Prometheus.

The model selector is based on `ai_model_up == 1`, rather than all historical
Prometheus label values. This prevents retired model IDs retained in Prometheus
from leaving panels empty after a service migration.

Throughput plateau semantics: runtimes report zero decode/prefill throughput
whenever their scheduler is idle. The exporter therefore retains the last nonzero
decode and prefill sample per model and keeps exporting it until the next nonzero
measurement replaces it. Panels render both series with `stepAfter` so the graph
shows a plateau between measurements rather than a zero baseline with one-second
spikes. After an exporter restart, the retained value starts at zero again until
the model completes its first new batch.

Host memory metrics are exposed as:

- `ai_host_memory_total_bytes`
- `ai_host_memory_available_bytes`
- `ai_host_memory_used_bytes`

The Prometheus scrape job is in `config/prometheus-ai-server.yml`. Grafana
should use the existing Prometheus data source and import
`config/grafana-ai-server-dashboard.json` into dashboard UID
`ai-server-qwen-q4`. The authenticated API procedure is documented in
`deployment-record.local.md`; verify the resulting dashboard at
`/d/ai-server-qwen-q4`.

After changing the exporter or dashboard source files, restart the exporter and
re-import the dashboard with overwrite enabled:

```bash
sudo systemctl restart ai-metrics-exporter.service
```

Run `operations/install.sh` with `AI_SERVER_LAN_SUBNET` and
`AI_SERVER_PROMETHEUS_IP` set on the AI server to install the permanent services
and local gateway/exporter configuration. Then import the dashboard source on
the monitoring host with overwrite enabled.

## CPU Power Attribution

`tools/ai_cpu_power_profiler.py` runs as the always-on
`ai-cpu-power-profiler.service` and listens on port 9109. Every
`sampling_interval_seconds` (default 10 s) it reads the AMD/Intel RAPL
`package-0` energy counter delta and the `/proc/stat` utilization delta. Each
`(utilization, watts)` pair is stored in one of twenty 5-point utilization
buckets, and each bucket keeps a moving window of the last
`bucket_window_samples` (default 20) samples, dropping the oldest. Median,
standard deviation, maximum, and count per bucket are exposed as
`ai_cpu_power_bucket_*` metrics, which lets the power-versus-utilization curve
be learned passively during normal operation.

RAPL energy counters are root-only (sysfs mode `0440`) and the powercap domain
can boot disabled. udev cannot change sysfs attribute permissions, so the
profiler unit fixes both at start with root-privileged `ExecStartPre=+` lines:
it writes `1` to the domain `enabled` files and then `chmod o+r` the
`energy_uj` counters, while the service itself stays unprivileged. Run
`sudo operations/install-cpu-power-profiler.sh` once to install the unit and
the config from `config/cpu-power-profiler.json.example`.
`ai_cpu_profiler_rapl_available` is 1 when the RAPL `package-0` energy counter
is readable and exposes a nonzero `max_energy_range_uj`; it deliberately does
not require the powercap `enabled` flag to be nonzero. Some kernels report
`enabled=0` while the counter still accumulates (observed on this host), so
gating counter reads on the flag would silently disable working RAPL. The flag
is still exported for diagnostics as `ai_cpu_profiler_rapl_enabled` (1 when it
reads nonzero). If the counter is unreadable the metric is 0 and it re-arms on
the next sample once the counter becomes readable.

The main exporter resolves CPU package power per scrape in this order
(`ai_host_cpu_power_source_info` reports the selection):

1. `rapl`: live package power from the profiler endpoint.
2. `interpolated`: piecewise-linear interpolation across the learned bucket
   medians at the current utilization.
3. `linear`: `min(max_watts, max_watts x utilization / saturate_utilization_percent)`
   from the `cpu_power.linear` block of the cost config, a rough bootstrap model.
4. `unavailable`: the CPU term is treated as 0 W for that interval, so the
   whole-host estimate is a lower bound (only when RAPL is down, no learned
   bucket data exists, and no `cpu_power.linear` fallback is configured).

With the baseline mode `wall_idle_plus_cpu_w` (`base_idle_total_w` instead of
`wall_idle_total_w`), whole-host power becomes `base_idle_total_w +
cpu_power_w + sum(max(gpu_draw - idle_reference, 0))`, so idle periods are no
longer charged the old flat 300 W and GPU-resident models add no CPU term. The
selected split is exposed as `ai_host_power_attribution_watts{source=...}` and
CPU energy accumulates in `ai_host_cpu_energy_joules_total`. Older flat modes
keep their original semantics and ignore CPU power for host estimates while
still recording `ai_host_cpu_energy_joules_total`.

After switching modes, re-measure the base: with the host otherwise idle
(inference clients routed away from this machine), set `base_idle_total_w` to
`UPS_watts - cpu_package_watts - sum(max(gpu_draw - idle_reference, 0))` and record
`measured_at`. Because GPU power enters the estimate as *excess* above the idle
reference, the idle GPUs stay inside the base; at rest they sit at their
references, so the last term is ~0 and the base is just `UPS_watts -
cpu_package_watts` (e.g. 200 - 73 = 127 W). The validation load sequence runs
the load probes only, because the assistant's own model would otherwise pollute
the CPU measurement.

## Energy and Cost Accounting

The exporter samples actual `nvidia-smi` `power.draw` every five seconds and uses
timestamped trapezoidal integration. `power.limit` is exposed for operations but
is never treated as consumption. State is atomically retained at
`/var/lib/ai-metrics-exporter/cost-accounting-state.json`; runtime counter resets
are interpreted as a new counter value rather than a negative token delta.

`/etc/ai-server/ai-cost-accounting.json` is installed from
`config/ai-cost-accounting.json.example`. Its optional `timezone` key selects the
calendar used by the day/week/month cost views; the current value is
`Asia/Tokyo`. Its baseline mode is `wall_idle_plus_cpu_w` with `base_idle_total_w`
of 127 W (measured 2026-09-08): the 200 W rest wall draw minus the ~73 W CPU
package floor, so the base covers the platform (chassis fans, motherboard, RAM,
disks) plus the three idle GPUs. Whole-host power is therefore `127 +
cpu_power_w + sum(max(actual GPU draw - 20, 0))` W. This is a host-level
allocation and must not be presented as a per-model inference cost.

The electricity tariff and API prices are explicit, dated configuration inputs.
The installed files are readable by the exporter service account but writable only
by root. The current TEPCO scenario excludes the temporary subsidy and the fixed
monthly basic charge. The JPY API figures use the configurable planning FX rate,
not a billed exchange rate. Update the source JSON files, review the price source
and effective date, then explicitly install the reviewed file into `/etc/ai-server`.
The installer and promotion scripts create missing config files but preserve
existing local calibration and pricing inputs.

Key counters:

- `ai_gpu_energy_joules_total`: actual energy for each UUID with consecutive valid samples.
- `ai_model_active_gpu_energy_joules_total`: direct GPU energy only when the named model was active in both endpoint samples.
- `ai_host_estimated_energy_joules_total`: full host estimate, integrated only when the entire GPU set is available.
- `ai_energy_integration_gap_seconds_total`: elapsed time intentionally excluded from the whole-host estimate because samples were missing, late, or incomplete.
- `ai_host_reboot_downtime_seconds_total`: elapsed time between samples across a confirmed changed Linux boot ID; it is not charged to the host-energy estimate.
- `ai_host_boot_time_seconds`: Unix time of the current Linux host boot. Grafana's `dateTimeAsIso` unit expects milliseconds, so the dashboard multiplies this metric by 1000.
- `ai_host_electricity_cost_jpy_today`, `_week_to_date`, and `_month_to_date`: host electricity cost accumulated since the current calendar day, Monday, and month start in the configured timezone, each with a `period` label and a reset at the next boundary. Because the whole-host series contains the idle baseline, these curves ramp linearly while idle and steepen while GPUs are active. They exclude the fixed monthly basic charge.
- `ai_model_energy_covered_completion_tokens_total`: completion-token denominator paired with observed active-energy intervals. This includes terminal token deltas reported when a request finishes after validated active samples.
- `ai_host_electricity_cost_jpy_total` and `ai_model_active_gpu_electricity_cost_jpy_total`: host and direct-GPU electricity views respectively.
- `ai_model_api_workload_cost_{usd,jpy}_total`: token-priced remote API comparison including input, cached input, and output.
- `ai_model_api_output_only_cost_{usd,jpy}_total`: output-only remote API comparison.

The llama.cpp-family and Strata runtimes report disjoint prompt counters:
`llamacpp:prompt_tokens_total` counts processed prompt tokens excluding cached
ones, and `llamacpp:prompt_tokens_cached_total` counts tokens reused from the
prefix cache. The active Strata Flash backend reports the same disjoint split
with `cached_input_mode=observed`, so its cache-inclusive cost estimates are
published. Each class is priced at its own rate (regular input for processed
tokens, cached input for reused tokens) and completion tokens are priced at the
output rate. The `ai_model_prompt_tokens_total` and
`ai_model_cached_prompt_tokens_total` HELP texts state this split. Prices not
represented in `ai-api-pricing.json` are intentionally absent rather than
estimated.

llamAmpere does not expose the cumulative cached-prompt counter required for
cache-inclusive accounting. Its profile sets `cached_input_mode=unobserved`, so
the exporter omits the cached-token series and suppresses cache-inclusive cost
estimates instead of reporting false zero-cache data. The cache observation
panels must show this unavailable state explicitly.

After each exporter restart, successfully scraped configured models emit zero-valued
active-energy and API-comparison counters before their first request. This keeps
cost panels visible without claiming that direct inference energy was measured.
The direct-GPU JPY-per-1K panel intentionally remains unavailable until a
completion has matching active-energy coverage.

When the AI server is off, its exporter cannot emit a local zero sample. The
monitoring host therefore provides `up{job="ai-server"}`: `0` means the target
could not be scraped, whether from power-off, network loss, or exporter failure.
On its next successful sample, a changed Linux boot ID records the interval in
`ai_host_reboot_downtime_seconds_total` instead of
`ai_energy_integration_gap_seconds_total`; neither counter adds the 300 W host
baseline. A changed boot ID confirms a reboot, not whether it was deliberate or
caused by power loss.

The dashboard's selected-period counters use `last_over_time(...) -
first_over_time(...)` rather than `increase(...)`. This reports the exact observed
counter delta in the selected window and avoids Prometheus boundary extrapolation
when a new exporter series starts partway through that window.

Because that view depends on the selected dashboard time range, the
`Whole-Host Electricity Cost` stat is not a daily or billing total. At the idle
300 W baseline and the current TEPCO scenario (33.71 JPY/kWh), the host costs
roughly 10 JPY per hour. For calendar totals use the `Host Cost Today`,
`Host Cost This Week`, and `Host Cost This Month` panels and the `Host
Electricity Cost To Date` time series, which reset at their own JST boundaries.

Useful PromQL range queries:

```promql
# Measured active direct-GPU electricity cost for one model and tariff.
last_over_time(ai_model_active_gpu_electricity_cost_jpy_total{host_id="ai-server",model="qwen3.8-flash-next-iq3_s"}[$__range])
- first_over_time(ai_model_active_gpu_electricity_cost_jpy_total{host_id="ai-server",model="qwen3.8-flash-next-iq3_s"}[$__range])

# Full host electricity cost. Do not attribute this number to one model.
last_over_time(ai_host_electricity_cost_jpy_total{host_id="ai-server"}[$__range])
- first_over_time(ai_host_electricity_cost_jpy_total{host_id="ai-server"}[$__range])

# Equivalent remote API workload cost under each configured comparison and FX scenario.
last_over_time(ai_model_api_workload_cost_jpy_total{host_id="ai-server",model="qwen3.8-flash-next-iq3_s"}[$__range])
- first_over_time(ai_model_api_workload_cost_jpy_total{host_id="ai-server",model="qwen3.8-flash-next-iq3_s"}[$__range])

# Direct-GPU JPY per 1,000 completions with matching energy coverage.
1000 * sum by (model, tariff_id) (
  last_over_time(ai_model_active_gpu_electricity_cost_jpy_total{host_id="ai-server"}[$__range])
  - first_over_time(ai_model_active_gpu_electricity_cost_jpy_total{host_id="ai-server"}[$__range])
)
/ on (model) group_left sum by (model) (
  last_over_time(ai_model_energy_covered_completion_tokens_total{host_id="ai-server"}[$__range])
  - first_over_time(ai_model_energy_covered_completion_tokens_total{host_id="ai-server"}[$__range])
)
```
