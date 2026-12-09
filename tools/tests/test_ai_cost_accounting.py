from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_cost_accounting import (
    CostAccounting,
    api_cost_usd,
    counter_delta,
    host_power_watts,
    rate_from_components,
    trapezoid_energy_joules,
)
from ai_metrics_exporter import (
    backend_health_url,
    bucket_points,
    cached_input_mode,
    gateway_metrics_lines,
    json_subtree_match,
    MetricsState,
    nvidia_metrics,
    parse_gateway_metrics,
    parse_freetoken_stats,
    parse_llama_metrics,
    parse_strata_metrics,
    parse_strata_stats,
    read_nvidia_process_memory,
    read_systemd_unit_pids,
    parse_vllm_metrics,
    retain_nonzero_rate,
    validate_backend_gpu_ownership,
    validate_backend_metrics_format,
)
from ai_cpu_power_profiler import (
    CpuPowerProfiler,
    bucket_index,
    bucket_label,
    cpu_utilization_percent,
    interpolate_power,
    rapl_power_watts,
)


class CostAccountingTest(unittest.TestCase):
    def test_llama_parser_records_prometheus_string_values(self) -> None:
        _, observation = parse_llama_metrics(
            "\n".join(
                [
                    "llamacpp:prompt_tokens_total 131",
                    "llamacpp:prompt_tokens_cached_total 98",
                    "llamacpp:tokens_predicted_total 2739",
                    "llamacpp:requests_processing 1",
                ]
            ),
            {},
            set(),
        )
        self.assertEqual(
            observation,
            {
                "prompt_tokens": 131.0,
                "cached_prompt_tokens": 98.0,
                "completion_tokens": 2739.0,
                "requests_active": 1.0,
            },
        )

    def test_timestamped_trapezoid_energy(self) -> None:
        self.assertEqual(trapezoid_energy_joules(100, 200, 4), 600)
        self.assertEqual(trapezoid_energy_joules(100, 200, 0), 0)

    def test_counter_reset_uses_current_value(self) -> None:
        self.assertEqual(counter_delta(None, 10), 0)
        self.assertEqual(counter_delta(10, 16), 6)
        self.assertEqual(counter_delta(16, 3), 3)

    def test_idle_modes_do_not_double_count_gpu_idle_draw(self) -> None:
        powers = {"gpu-a": 20, "gpu-b": 50}
        self.assertEqual(
            host_power_watts(
                {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 240}, powers
            ),
            310,
        )
        self.assertEqual(
            host_power_watts(
                {
                    "mode": "wall_idle_total_w",
                    "wall_idle_total_w": 300,
                    "default_gpu_idle_reference_w": 20,
                },
                powers,
            ),
            330,
        )

    def test_api_pricing_treats_processed_and_cached_tokens_as_disjoint(self) -> None:
        workload, output_only = api_cost_usd(
            1_000_000,
            1_000_000,
            1_000_000,
            {
                "input_usd_per_million_tokens": 1.0,
                "cached_input_usd_per_million_tokens": 0.1,
                "output_usd_per_million_tokens": 2.0,
            },
        )
        self.assertAlmostEqual(workload, 3.1)
        self.assertAlmostEqual(output_only, 2.0)

    def test_tariff_components_are_versioned_inputs(self) -> None:
        self.assertAlmostEqual(
            rate_from_components(
                {
                    "energy": 40.49,
                    "renewable": 4.18,
                    "fuel_adjustment": -10.96,
                }
            ),
            33.71,
        )

    def test_active_energy_host_energy_and_api_cost_are_separate(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {
                "mode": "wall_idle_total_w",
                "wall_idle_total_w": 300,
                "default_gpu_idle_reference_w": 20,
            },
            "tariffs": [
                {
                    "id": "tariff",
                    "effective_from": "2026-09-01",
                    "components_jpy_per_kwh": {"rate": 36.0},
                }
            ],
        }
        pricing = {
            "fx_rates": [{"id": "fx", "effective_from": "2026-09-01", "jpy_per_usd": 100}],
            "prices": [
                {
                    "id": "price",
                    "provider": "example",
                    "model": "remote",
                    "effective_from": "2026-09-01",
                    "input_usd_per_million_tokens": 1.0,
                    "cached_input_usd_per_million_tokens": 0.1,
                    "output_usd_per_million_tokens": 2.0,
                }
            ],
            "comparisons": [
                {"id": "comparison", "local_model": "local", "price_id": "price", "comparison": "reference"}
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, pricing, Path(temporary) / "state.json")
            idle_gpu = {"gpu-a": {"power_watts": 20, "model": "local", "active": False}}
            active_gpu = {"gpu-a": {"power_watts": 120, "model": "local", "active": True}}
            no_tokens = {"gpu-a": {"model": "local", "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0, "cached_input_mode": "observed"}}
            tokens = {"gpu-a": {"model": "local", "prompt_tokens": 100, "cached_prompt_tokens": 10, "completion_tokens": 50, "cached_input_mode": "observed"}}
            later_tokens = {"gpu-a": {"model": "local", "prompt_tokens": 120, "cached_prompt_tokens": 12, "completion_tokens": 60, "cached_input_mode": "observed"}}
            accounting.observe(timestamp, idle_gpu, no_tokens)
            accounting.observe(timestamp + 10, active_gpu, tokens)
            accounting.observe(timestamp + 20, active_gpu, later_tokens)

            self.assertAlmostEqual(accounting.state["gpu_energy_joules"]["gpu-a"], 1_900)
            self.assertAlmostEqual(accounting.state["active_model_energy_joules"]["local\x1fgpu-a"], 1_200)
            self.assertAlmostEqual(accounting.state["host_energy_joules"], 7_500)
            self.assertAlmostEqual(accounting.state["energy_covered_completion_tokens"]["local\x1fgpu-a"], 10)
            self.assertAlmostEqual(accounting.state["api_workload_cost_usd"]["local\x1fgpu-a\x1fprice\x1fcomparison\x1fobserved"], 0.0002412)
            self.assertAlmostEqual(accounting.state["api_output_cost_usd"]["local\x1fgpu-a\x1fprice\x1fcomparison\x1fobserved"], 0.00012)

    def test_missing_power_samples_are_reported_not_integrated(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 5,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, {}, Path(temporary) / "state.json")
            gpu = {"gpu-a": {"power_watts": 100, "model": None, "active": False}}
            accounting.observe(timestamp, gpu, {})
            accounting.observe(timestamp + 10, {}, {})
            accounting.observe(timestamp + 20, {}, {})
            self.assertEqual(accounting.state["host_energy_joules"], 0)
            self.assertEqual(accounting.state["integration_gap_seconds_total"], 20)

    def test_missing_gpu_excludes_only_host_estimate(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, {}, Path(temporary) / "state.json")
            two_gpus = {
                "gpu-a": {"power_watts": 100, "model": None, "active": False},
                "gpu-b": {"power_watts": 200, "model": None, "active": False},
            }
            accounting.observe(timestamp, two_gpus, {})
            accounting.observe(timestamp + 10, {"gpu-a": two_gpus["gpu-a"]}, {})
            self.assertEqual(accounting.state["gpu_energy_joules"]["gpu-a"], 1_000)
            self.assertEqual(accounting.state["host_energy_joules"], 0)
            self.assertEqual(accounting.state["integration_gap_seconds_total"], 10)

    def test_state_persists_across_exporter_restart(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "state.json"
            gpu = {"gpu-a": {"power_watts": 100, "model": None, "active": False}}
            accounting = CostAccounting(config, {}, state_path)
            accounting.observe(timestamp, gpu, {})
            accounting.observe(timestamp + 10, gpu, {})
            restarted = CostAccounting(config, {}, state_path)
            self.assertEqual(restarted.state["gpu_energy_joules"]["gpu-a"], 1_000)
            self.assertEqual(restarted.state["host_energy_joules"], 2_000)

    def test_confirmed_reboot_is_not_a_sampling_gap(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "state.json"
            gpu = {"gpu-a": {"power_watts": 100, "model": None, "active": False}}
            before_reboot = CostAccounting(config, {}, state_path, boot_id="boot-a", boot_time_seconds=1)
            before_reboot.observe(timestamp, gpu, {})
            after_reboot = CostAccounting(config, {}, state_path, boot_id="boot-b", boot_time_seconds=2)
            after_reboot.observe(timestamp + 3_600, gpu, {})
            self.assertEqual(after_reboot.state["host_energy_joules"], 0)
            self.assertEqual(after_reboot.state["integration_gap_seconds_total"], 0)
            self.assertEqual(after_reboot.state["reboot_downtime_seconds_total"], 3_600)
            metrics = {name: value for name, _labels, value in after_reboot.metrics()}
            self.assertEqual(metrics["ai_host_reboot_downtime_seconds_total"], 3_600)
            self.assertEqual(metrics["ai_host_boot_time_seconds"], 2)

    def test_configured_model_counters_start_at_zero(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [
                {
                    "id": "tariff",
                    "effective_from": "2026-09-01",
                    "components_jpy_per_kwh": {"rate": 36},
                }
            ],
        }
        pricing = {
            "fx_rates": [{"id": "fx", "effective_from": "2026-09-01", "jpy_per_usd": 100}],
            "prices": [
                {
                    "id": "price",
                    "provider": "example",
                    "model": "remote",
                    "effective_from": "2026-09-01",
                    "input_usd_per_million_tokens": 1,
                    "output_usd_per_million_tokens": 2,
                }
            ],
            "comparisons": [{"id": "comparison", "local_model": "local", "price_id": "price"}],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, pricing, Path(temporary) / "state.json")
            accounting.observe(
                timestamp,
                {"gpu-a": {"power_watts": 100, "model": "local", "active": False}},
                {
                    "gpu-a": {
                        "model": "local",
                        "prompt_tokens": 0,
                        "cached_prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_input_mode": "observed",
                    }
                },
            )
            metrics = {name: value for name, _labels, value in accounting.metrics()}
            self.assertEqual(metrics["ai_model_active_gpu_energy_joules_total"], 0)
            self.assertEqual(metrics["ai_model_energy_covered_completion_tokens_total"], 0)
            self.assertEqual(metrics["ai_model_api_workload_cost_jpy_total"], 0)

    def test_terminal_completion_tokens_match_prior_active_energy(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, {}, Path(temporary) / "state.json")
            inactive = {"gpu-a": {"power_watts": 20, "model": "local", "active": False}}
            active = {"gpu-a": {"power_watts": 120, "model": "local", "active": True}}
            no_tokens = {"gpu-a": {"model": "local", "completion_tokens": 0}}
            completed = {"gpu-a": {"model": "local", "completion_tokens": 10}}
            accounting.observe(timestamp, inactive, no_tokens)
            accounting.observe(timestamp + 10, active, no_tokens)
            accounting.observe(timestamp + 20, active, no_tokens)
            accounting.observe(timestamp + 30, inactive, completed)
            self.assertEqual(
                accounting.state["energy_covered_completion_tokens"]["local\x1fgpu-a"], 10
            )

    def test_dual_gpu_model_energy_does_not_duplicate_token_costs(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "max_sample_gap_seconds": 20,
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        pricing = {
            "prices": [
                {
                    "id": "price",
                    "provider": "example",
                    "model": "remote",
                    "effective_from": "2026-09-01",
                    "input_usd_per_million_tokens": 1,
                    "output_usd_per_million_tokens": 2,
                }
            ],
            "comparisons": [{"id": "comparison", "local_model": "qwen", "price_id": "price"}],
            "fx_rates": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, pricing, Path(temporary) / "state.json")
            inactive = {
                "gpu-1": {"power_watts": 20, "model": "qwen", "active": False},
                "gpu-2": {"power_watts": 20, "model": "qwen", "active": False},
            }
            active = {
                "gpu-1": {"power_watts": 120, "model": "qwen", "active": True},
                "gpu-2": {"power_watts": 120, "model": "qwen", "active": True},
            }
            initial = {
                "gpu-1": {"model": "qwen", "completion_tokens": 0, "account_tokens": True},
                "gpu-2": {"model": "qwen", "completion_tokens": 0, "account_tokens": False},
            }
            completed = {
                "gpu-1": {
                    "model": "qwen",
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "account_tokens": True,
                },
                "gpu-2": {
                    "model": "qwen",
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "account_tokens": False,
                },
            }
            later = {
                "gpu-1": completed["gpu-1"] | {"prompt_tokens": 120, "completion_tokens": 60},
                "gpu-2": completed["gpu-2"] | {"prompt_tokens": 120, "completion_tokens": 60},
            }
            accounting.observe(timestamp, inactive, initial)
            accounting.observe(timestamp + 10, active, completed)
            accounting.observe(timestamp + 20, active, later)

            self.assertEqual(accounting.state["active_model_energy_joules"]["qwen\x1fgpu-1"], 1200)
            self.assertEqual(accounting.state["active_model_energy_joules"]["qwen\x1fgpu-2"], 1200)
            api_keys = set(accounting.state["api_workload_cost_usd"])
            self.assertEqual(api_keys, {"qwen\x1fgpu-1\x1fprice\x1fcomparison\x1funobserved_assumed_uncached"})

    def test_metrics_filter_retired_models_from_persisted_state(self) -> None:
        timestamp = datetime(2026, 9, 7, tzinfo=UTC).timestamp()
        config = {
            "host_id": "test-host",
            "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 100},
            "tariffs": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            accounting = CostAccounting(config, {}, Path(temporary) / "state.json")
            accounting.observe(
                timestamp,
                {"gpu-a": {"power_watts": 20, "model": "retired", "active": False}},
                {"gpu-a": {"model": "retired", "completion_tokens": 0}},
            )
            accounting.observe(
                timestamp + 10,
                {"gpu-a": {"power_watts": 20, "model": "current", "active": False}},
                {"gpu-a": {"model": "current", "completion_tokens": 0}},
            )

            metrics = accounting.metrics({"current"})
            model_labels = [labels["model"] for _name, labels, _value in metrics if "model" in labels]
            self.assertIn("current", model_labels)
            self.assertNotIn("retired", model_labels)

            accounting.state["active_model_energy_joules"]["current\x1fgpu-old"] = 1.0
            metrics = accounting.metrics({"current"}, {"current": {"gpu-a"}})
            current_uuids = {
                labels["gpu_uuid"]
                for _name, labels, _value in metrics
                if labels.get("model") == "current"
            }
            self.assertEqual(current_uuids, {"gpu-a"})


class MultiGpuExporterTest(unittest.TestCase):
    def test_vllm_parser_normalizes_counters_and_rates(self) -> None:
        labels = {"host_id": "test", "model": "qwen", "gpu": "0", "gpu_uuid": "gpu-a"}
        metrics = "\n".join(
            [
                'vllm:prompt_tokens_total{model_name="qwen"} 100',
                'vllm:prompt_tokens_cached_total{model_name="qwen"} 80',
                'vllm:generation_tokens_total{model_name="qwen"} 40',
                'vllm:num_requests_running{model_name="qwen"} 2',
                'vllm:request_success_total{model_name="qwen",finished_reason="stop"} 3',
                'vllm:request_success_total{model_name="qwen",finished_reason="length"} 1',
                'vllm:time_to_first_token_seconds_count{model_name="qwen"} 4',
                'vllm:time_to_first_token_seconds_sum{model_name="qwen"} 8',
            ]
        )
        counters: dict[str, tuple[float, float]] = {}
        rates: dict[str, float] = {}
        first, observation = parse_vllm_metrics(metrics, labels, set(), rates, counters, 10)
        second, _ = parse_vllm_metrics(
            metrics.replace(" 100", " 120", 1).replace(" 40", " 50", 1),
            labels,
            set(),
            rates,
            counters,
            20,
        )
        self.assertEqual(observation["requests_active"], 2)
        self.assertIn('ai_model_requests_completed_total{host_id="test",model="qwen",gpu="0",gpu_uuid="gpu-a"} 4.0', first)
        self.assertIn('ai_model_ttft_seconds{host_id="test",model="qwen",gpu="0",gpu_uuid="gpu-a"} 2.0', first)
        self.assertIn('ai_model_prefill_tokens_per_second{host_id="test",model="qwen",gpu="0",gpu_uuid="gpu-a"} 2.0', second)
        self.assertIn('ai_model_decode_tokens_per_second{host_id="test",model="qwen",gpu="0",gpu_uuid="gpu-a"} 1.0', second)
    def test_backend_gpu_ownership_is_unique_across_backends(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple metrics backends"):
            validate_backend_gpu_ownership(
                {
                    "qwen_gpu1": {"gpus": ["1"]},
                    "qwen_duplicate": {"gpus": ["1"]},
                }
            )

    def test_two_independent_qwen_backends_keep_replica_and_cache_status(self) -> None:
        backends = {
            "qwen_atx_gpu1": {
                "url": "http://127.0.0.1:8080/metrics",
                "model": "qwen3.8-27b-atx-iq4xs-m-262144-gpu1",
                "gpus": ["1"],
            },
            "qwen_atx_gpu2": {
                "url": "http://127.0.0.1:8081/metrics",
                "model": "qwen3.8-27b-atx-iq4xs-m-262144-gpu2",
                "gpus": ["2"],
            },
            "muse": {
                "url": "http://127.0.0.1:8082/metrics",
                "model": "muse",
                "gpus": ["0"],
            },
        }
        gpu_fields = {
            "name": "3090",
            "power_limit_watts": 300,
            "power_watts": 20,
            "utilization_percent": 0,
            "temperature_celsius": 40,
            "memory_used_bytes": 1,
            "memory_total_bytes": 2,
        }
        gpus = [
            {**gpu_fields, "gpu": str(index), "gpu_uuid": f"gpu-{index}"}
            for index in range(3)
        ]
        llama_metrics = "\n".join(
            [
                "llamacpp:requests_processing 0",
                "llamacpp:prompt_tokens_total 10",
                "llamacpp:prompt_tokens_cached_total 7",
                "llamacpp:tokens_predicted_total 20",
            ]
        )
        with patch.dict("os.environ", {"AI_SERVING_PROFILE": "atx-dual"}), patch(
            "ai_metrics_exporter.read_nvidia_gpus", return_value=gpus
        ), patch(
            "ai_metrics_exporter.fetch_metrics",
            side_effect=[llama_metrics, llama_metrics, llama_metrics],
        ), patch("ai_metrics_exporter.read_cpu_profiler", return_value=None), patch(
            "ai_metrics_exporter.read_proc_stat_cpu", return_value=None
        ):
            state = MetricsState(backends, CostAccounting.disabled())

        body = state.get()
        self.assertIn('ai_serving_profile_info{profile="atx-dual"} 1', body)
        self.assertIn('ai_backend_up{backend="qwen_atx_gpu1",model="qwen3.8-27b-atx-iq4xs-m-262144-gpu1"} 1', body)
        self.assertIn('ai_backend_up{backend="qwen_atx_gpu2",model="qwen3.8-27b-atx-iq4xs-m-262144-gpu2"} 1', body)
        self.assertIn('replica="qwen_atx_gpu1"', body)
        self.assertIn('replica="qwen_atx_gpu2"', body)
        self.assertIn('model="qwen3.8-27b-atx-iq4xs-m-262144-gpu1",gpu="1",gpu_uuid="gpu-1",mode="unobserved"', body)
        self.assertIn('model="qwen3.8-27b-atx-iq4xs-m-262144-gpu2",gpu="2",gpu_uuid="gpu-2",mode="unobserved"', body)
        self.assertIn('model="muse",gpu="0",gpu_uuid="gpu-0",mode="observed"', body)
        self.assertNotIn(
            'ai_model_cached_prompt_tokens_total{host_id="unconfigured",model="qwen3.8-27b-atx',
            body,
        )

    def test_gateway_observation_is_bounded_and_safe_when_unavailable(self) -> None:
        samples = parse_gateway_metrics(
            "\n".join(
                [
                    'ai_gateway_pool_route_decisions_total{pool="qwen",replica="gpu1",reason="affinity",session_id="secret"} 3',
                    'ai_gateway_pool_affinity_hits_total{pool="qwen",replica="gpu1"} 2',
                    'ai_gateway_pool_affinity_misses_total{pool="qwen",replica="gpu2"} 1',
                    'ai_gateway_pool_saturation_rejections_total{pool="qwen",replica="gpu1"} 4',
                    'ai_gateway_pool_cold_failover_total{pool="qwen",replica="gpu2"} 1',
                ]
            )
        )
        self.assertEqual(samples["route"][("qwen", "gpu1", "affinity")], 3)
        self.assertNotIn("secret", repr(samples))
        lines = gateway_metrics_lines(set(), None)
        self.assertIn("ai_gateway_metrics_up 0.0", lines)
        self.assertIn('ai_gateway_metrics_observation_info{status="unknown"} 1', lines)
        self.assertIn(
            'ai_gateway_pool_saturation_rejections_total{pool="unknown",replica="unknown"} 0.0',
            lines,
        )

    def test_llamampere_cache_mode_does_not_normalize_cached_tokens(self) -> None:
        output, observation = parse_llama_metrics(
            "llamacpp:prompt_tokens_total 10\nllamacpp:prompt_tokens_cached_total 7",
            {"model": "qwen", "gpu_uuid": "gpu-1"},
            set(),
            cached_input_mode="unobserved",
        )
        self.assertEqual(observation["cached_prompt_tokens"], 0.0)
        self.assertFalse(any(line.startswith("ai_model_cached_prompt_tokens_total") for line in output))
        self.assertEqual(cached_input_mode({"runtime": "llamAmpere"}), "unobserved")

    def test_nvidia_metrics_labels_all_physical_gpus(self) -> None:
        comments: set[str] = set()
        lines = nvidia_metrics(
            comments,
            [
                {"gpu": "0", "gpu_uuid": "gpu-0", "name": "3090", "power_limit_watts": 300, "power_watts": 20, "utilization_percent": 0, "temperature_celsius": 40, "memory_used_bytes": 1, "memory_total_bytes": 2},
                {"gpu": "1", "gpu_uuid": "gpu-1", "name": "3090", "power_limit_watts": 300, "power_watts": 20, "utilization_percent": 0, "temperature_celsius": 40, "memory_used_bytes": 1, "memory_total_bytes": 2},
                {"gpu": "2", "gpu_uuid": "gpu-2", "name": "3090", "power_limit_watts": 300, "power_watts": 20, "utilization_percent": 0, "temperature_celsius": 40, "memory_used_bytes": 1, "memory_total_bytes": 2},
            ],
            {"0": "muse", "1": "qwen", "2": "qwen"},
            "test-host",
        )
        model_lines = [line for line in lines if line.startswith("ai_gpu_power_draw_watts{")]
        self.assertEqual(len(model_lines), 3)
        self.assertTrue(any('gpu="0"' in line and 'model="muse"' in line for line in model_lines))
        self.assertEqual(sum('model="qwen"' in line for line in model_lines), 2)

    def test_metrics_state_scrapes_dual_gpu_backend_once(self) -> None:
        backends = {
            "qwen": {
                "url": "http://127.0.0.1:8080/metrics",
                "model": "qwen",
                "gpus": ["1", "2"],
            },
            "muse": {
                "url": "http://127.0.0.1:8082/metrics",
                "model": "muse",
                "gpus": ["0"],
            },
        }
        gpu_fields = {
            "gpu": "0",
            "gpu_uuid": "gpu-0",
            "name": "3090",
            "power_limit_watts": 300,
            "power_watts": 20,
            "utilization_percent": 0,
            "temperature_celsius": 40,
            "memory_used_bytes": 1,
            "memory_total_bytes": 2,
        }
        gpus = [{**gpu_fields, "gpu": str(index), "gpu_uuid": f"gpu-{index}"} for index in range(3)]
        llama_metrics = "\n".join(
            [
                "llamacpp:requests_processing 0",
                "llamacpp:prompt_tokens_total 10",
                "llamacpp:prompt_tokens_cached_total 0",
                "llamacpp:tokens_predicted_total 20",
            ]
        )
        with patch.dict("os.environ", {"AI_SERVING_PROFILE": ""}), patch(
            "ai_metrics_exporter.read_nvidia_gpus", return_value=gpus
        ), patch(
            "ai_metrics_exporter.fetch_metrics", side_effect=[llama_metrics, llama_metrics]
        ), patch("ai_metrics_exporter.read_cpu_profiler", return_value=None), patch(
            "ai_metrics_exporter.read_proc_stat_cpu", return_value=None
        ):
            state = MetricsState(backends, CostAccounting.disabled())

        body = state.get()
        self.assertEqual(body.count('ai_model_up{host_id="unconfigured",model="qwen",gpu="1"'), 1)
        self.assertEqual(body.count('ai_model_up{host_id="unconfigured",model="qwen",gpu="2"'), 1)
        self.assertEqual(body.count('ai_model_up{host_id="unconfigured",model="muse",gpu="0"'), 1)
        self.assertIn('ai_serving_profile_info{profile="unknown"} 1', body)
        self.assertNotIn("flash_next_262k", body)
        self.assertNotIn("qwen3.8-27b-q4-gpukv192", body)


class StrataMetricsTest(unittest.TestCase):
    MODEL = "qwen4-35b-a3b-q4-strata-native"

    def strata_metrics(self, prefill_rate=512.4, decode_rate=40.6) -> str:
        return "\n".join(
            [
                "# HELP llamacpp:prompt_tokens_total Prompt tokens read",
                "# TYPE llamacpp:prompt_tokens_total counter",
                "llamacpp:prompt_tokens_total 48213",
                "# HELP llamacpp:prompt_tokens_cached_total Prompt tokens the conversation cache already held",
                "# TYPE llamacpp:prompt_tokens_cached_total counter",
                "llamacpp:prompt_tokens_cached_total 12000",
                "# HELP llamacpp:prompt_seconds_total Prompt read time",
                "# TYPE llamacpp:prompt_seconds_total counter",
                "llamacpp:prompt_seconds_total 30.5",
                "# HELP llamacpp:tokens_predicted_total Tokens generated",
                "# TYPE llamacpp:tokens_predicted_total counter",
                "llamacpp:tokens_predicted_total 812",
                "# HELP llamacpp:tokens_predicted_seconds_total Generation time",
                "# TYPE llamacpp:tokens_predicted_seconds_total counter",
                "llamacpp:tokens_predicted_seconds_total 41.2",
                "# HELP llamacpp:prompt_tokens_seconds Average prompt read throughput in tokens/s, since the last scrape",
                "# TYPE llamacpp:prompt_tokens_seconds gauge",
                f"llamacpp:prompt_tokens_seconds {prefill_rate}",
                "# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s, since the last scrape",
                "# TYPE llamacpp:predicted_tokens_seconds gauge",
                f"llamacpp:predicted_tokens_seconds {decode_rate}",
                "# HELP llamacpp:requests_processing Requests running",
                "# TYPE llamacpp:requests_processing gauge",
                "llamacpp:requests_processing 2",
                "# HELP llamacpp:requests_deferred Requests waiting their turn",
                "# TYPE llamacpp:requests_deferred gauge",
                "llamacpp:requests_deferred 1",
                "# HELP strata:requests_total Requests finished",
                "# TYPE strata:requests_total counter",
                "strata:requests_total 9",
                "# HELP strata:drafts_offered_total Speculative draft tokens offered",
                "# TYPE strata:drafts_offered_total counter",
                "strata:drafts_offered_total 500",
                "# HELP strata:drafts_accepted_total Speculative draft tokens accepted",
                "# TYPE strata:drafts_accepted_total counter",
                "strata:drafts_accepted_total 430",
                "# HELP strata:model_loaded 1 while the model is loaded",
                "# TYPE strata:model_loaded gauge",
                "strata:model_loaded 1",
            ]
        )

    def labels(self) -> dict[str, str]:
        return {"host_id": "test", "model": self.MODEL, "gpu": "0", "gpu_uuid": "gpu-0"}

    def backend(self, **overrides: object) -> dict[str, object]:
        backend: dict[str, object] = {
            "url": "http://127.0.0.1:18081/metrics/prometheus",
            "model": self.MODEL,
            "gpus": ["0", "1"],
            "runtime": "strata",
            "metrics_format": "strata",
            "cached_input_mode": "observed",
        }
        backend.update(overrides)
        return backend

    def scrape_body(
        self,
        health: str | None = None,
        *,
        health_error: bool = False,
        backends: dict[str, dict[str, object]] | None = None,
        stats: dict | None = None,
        stats_error: bool = False,
        process_error: bool = False,
    ) -> str:
        llama_metrics = "\n".join(
            [
                "llamacpp:requests_processing 0",
                "llamacpp:prompt_tokens_total 10",
                "llamacpp:prompt_tokens_cached_total 7",
                "llamacpp:tokens_predicted_total 20",
            ]
        )
        if backends is None:
            backends = {
                "qwen4_strata": self.backend(
                    health_json={
                        "loaded": True,
                        "model": self.MODEL,
                        "context": {"native": 524288},
                        "concurrency": {"serving": 4},
                    }
                ),
                "qwen_atx_gpu2": {
                    "url": "http://127.0.0.1:8081/metrics",
                    "model": "qwen3.8-27b-atx-iq4xs-m-262144-gpu2",
                    "gpus": ["2"],
                    "runtime": "llamAmpere",
                    "cached_input_mode": "unobserved",
                },
            }

        def fetch(url: str) -> str:
            if url == "http://127.0.0.1:18081/metrics/prometheus":
                return self.strata_metrics()
            if url == "http://127.0.0.1:18081/metrics?requests=all":
                if stats_error:
                    raise OSError("statistics endpoint unreachable")
                return json.dumps(self.stats_document() if stats is None else stats)
            if url == "http://127.0.0.1:18081/v1/status":
                if health_error:
                    raise OSError("health endpoint unreachable")
                return health
            if url == "http://127.0.0.1:8081/metrics":
                return llama_metrics
            raise AssertionError(f"unexpected fetch of {url}")

        gpus = [
            {
                "gpu": str(index),
                "gpu_uuid": f"gpu-{index}",
                "name": "3090",
                "power_limit_watts": 300,
                "power_watts": 20,
                "utilization_percent": 0,
                "temperature_celsius": 40,
                "memory_used_bytes": 1,
                "memory_total_bytes": 2,
            }
            for index in range(3)
        ]
        with patch.dict("os.environ", {"AI_SERVING_PROFILE": "qwen4-strata-512k"}), patch(
            "ai_metrics_exporter.read_nvidia_gpus", return_value=gpus
        ), patch("ai_metrics_exporter.fetch_metrics", side_effect=fetch), patch(
            "ai_metrics_exporter.read_cpu_profiler", return_value=None
        ), patch("ai_metrics_exporter.read_proc_stat_cpu", return_value=None), patch(
            "ai_metrics_exporter.read_nvidia_process_memory",
            return_value={("gpu-0", 111): 2 * 2**30, ("gpu-1", 112): 3 * 2**30,
                          ("gpu-0", 999): 100 * 2**30},
        ), patch(
            "ai_metrics_exporter.read_systemd_unit_pids", return_value={111, 112},
            side_effect=OSError("service cgroup unavailable") if process_error else None,
        ):
            state = MetricsState(backends, CostAccounting.disabled())
        return state.get()

    def test_strata_parser_normalizes_disjoint_prompt_and_cache_counters(self) -> None:
        output, observation = parse_strata_metrics(self.strata_metrics(), self.labels(), set())
        self.assertEqual(
            observation,
            {
                "prompt_tokens": 48213.0,
                "cached_prompt_tokens": 12000.0,
                "completion_tokens": 812.0,
                "requests_active": 2.0,
            },
        )
        suffix = '{host_id="test",model="qwen4-35b-a3b-q4-strata-native",gpu="0",gpu_uuid="gpu-0",runtime="strata"}'
        # The runtime's read counter already excludes the cached prefix, so it
        # maps through verbatim instead of being summed with the cache.
        self.assertIn(f"ai_model_prompt_tokens_total{suffix} 48213.0", output)
        self.assertIn(f"ai_model_cached_prompt_tokens_total{suffix} 12000.0", output)
        self.assertIn(f"ai_model_completion_tokens_total{suffix} 812.0", output)
        self.assertIn(f"ai_model_requests_active{suffix} 2.0", output)
        self.assertIn(f"ai_model_requests_completed_total{suffix} 9.0", output)
        self.assertIn(f"ai_model_prefill_tokens_per_second{suffix} 512.4", output)
        self.assertIn(f"ai_model_decode_tokens_per_second{suffix} 40.6", output)
        # The runtime's own counters stay available under their original names.
        self.assertIn(f"llamacpp:prompt_tokens_total{suffix} 48213", output)
        self.assertIn(f"strata:requests_total{suffix} 9", output)

    def test_strata_rate_gauges_hold_plateau_while_idle(self) -> None:
        state: dict[str, float] = {}
        labels = self.labels()
        parse_strata_metrics(self.strata_metrics(), labels, set(), state)
        idle, _ = parse_strata_metrics(
            self.strata_metrics(prefill_rate=0, decode_rate=0), labels, set(), state
        )
        self.assertTrue(
            all(
                line.endswith(" 512.4")
                for line in idle
                if line.startswith("ai_model_prefill_tokens_per_second{")
            )
        )
        self.assertTrue(
            all(
                line.endswith(" 40.6")
                for line in idle
                if line.startswith("ai_model_decode_tokens_per_second{")
            )
        )
        raw = [line for line in idle if line.startswith("llamacpp:predicted_tokens_seconds{")]
        self.assertTrue(all(line.endswith(" 0") for line in raw))

    def test_strata_unobserved_cache_mode_suppresses_cached_counter(self) -> None:
        output, observation = parse_strata_metrics(
            "llamacpp:prompt_tokens_total 10\nllamacpp:prompt_tokens_cached_total 7",
            {"model": "qwen", "gpu_uuid": "gpu-1"},
            set(),
            cached_input_mode="unobserved",
        )
        self.assertEqual(observation["prompt_tokens"], 10.0)
        self.assertEqual(observation["cached_prompt_tokens"], 0.0)
        self.assertFalse(any(line.startswith("ai_model_cached_prompt_tokens_total") for line in output))

    def test_loaded_health_gives_backend_up_and_normalized_counters(self) -> None:
        health = json.dumps(
            {
                "loaded": True,
                "model": self.MODEL,
                "context": {"native": 524288, "max_positions": 524288},
                "concurrency": {"serving": 4, "requested": 4},
            }
        )
        body = self.scrape_body(health)
        self.assertIn(f'ai_backend_up{{backend="qwen4_strata",model="{self.MODEL}"}} 1', body)
        self.assertIn(
            'ai_backend_up{backend="qwen_atx_gpu2",model="qwen3.8-27b-atx-iq4xs-m-262144-gpu2"} 1',
            body,
        )
        labels = f'host_id="unconfigured",model="{self.MODEL}",gpu="0",gpu_uuid="gpu-0"'
        strata_labels = f'{labels},runtime="strata"'
        self.assertIn(f"ai_model_up{{{labels}}} 1", body)
        self.assertIn(f"ai_model_prompt_tokens_total{{{strata_labels}}} 48213.0", body)
        self.assertIn(f"ai_model_cached_prompt_tokens_total{{{strata_labels}}} 12000.0", body)
        self.assertIn(f"ai_model_completion_tokens_total{{{strata_labels}}} 812.0", body)
        self.assertIn(f"ai_model_requests_completed_total{{{strata_labels}}} 9.0", body)
        self.assertIn(f"ai_model_decode_tokens_per_second{{{strata_labels}}} 40.6", body)
        # The legacy backend without health_json keeps status-code readiness.
        atx_labels = (
            'host_id="unconfigured",model="qwen3.8-27b-atx-iq4xs-m-262144-gpu2",gpu="2",gpu_uuid="gpu-2"'
        )
        self.assertIn(f"ai_model_prompt_tokens_total{{{atx_labels}}} 10.0", body)
        self.assertNotIn('ai_model_cached_prompt_tokens_total{host_id="unconfigured",model="qwen3.8-27b-atx', body)

    def test_mismatched_or_unloaded_health_gives_backend_down_without_scrape_error(self) -> None:
        scenarios = [
            (
                "loaded=1 instead of true",
                json.dumps(
                    {
                        "loaded": 1,
                        "model": self.MODEL,
                        "context": {"native": 524288},
                        "concurrency": {"serving": 4},
                    }
                ),
                False,
            ),
            (
                "wrong model",
                json.dumps(
                    {
                        "loaded": True,
                        "model": "other-model",
                        "context": {"native": 524288},
                        "concurrency": {"serving": 4},
                    }
                ),
                False,
            ),
            (
                "string instead of int",
                json.dumps(
                    {
                        "loaded": True,
                        "model": self.MODEL,
                        "context": {"native": 524288},
                        "concurrency": {"serving": "4"},
                    }
                ),
                False,
            ),
            (
                "wrong nested context",
                json.dumps(
                    {
                        "loaded": True,
                        "model": self.MODEL,
                        "context": {"native": 262144},
                        "concurrency": {"serving": 4},
                    }
                ),
                False,
            ),
            ("malformed JSON", "{not json", False),
            ("health endpoint unreachable", None, True),
        ]
        for name, health, health_error in scenarios:
            with self.subTest(scenario=name):
                body = self.scrape_body(health, health_error=health_error)
                self.assertIn(f'ai_backend_up{{backend="qwen4_strata",model="{self.MODEL}"}} 0', body)
                labels = f'host_id="unconfigured",model="{self.MODEL}",gpu="0",gpu_uuid="gpu-0"'
                self.assertIn(f"ai_model_up{{{labels}}} 1", body)
                self.assertIn(f"ai_model_scrape_error{{{labels}}} 0", body)

    def test_metrics_format_strata_ignores_runtime_label(self) -> None:
        body = self.scrape_body(None, backends={"qwen4_strata": self.backend(runtime="vllm")})
        # The configured runtime field says "vllm", but the exported label is
        # the honest runtime: the Strata parser emits runtime="strata".
        labels = f'host_id="unconfigured",model="{self.MODEL}",gpu="0",gpu_uuid="gpu-0",runtime="strata"'
        self.assertIn(f"ai_model_prompt_tokens_total{{{labels}}} 48213.0", body)
        self.assertIn(f"ai_model_requests_completed_total{{{labels}}} 9.0", body)

    def test_strata_runtime_without_metrics_format_keeps_llama_parser(self) -> None:
        body = self.scrape_body(
            None, backends={"flash_iq3s_512k": self.backend(runtime="Strata", metrics_format=None)}
        )
        labels = f'host_id="unconfigured",model="{self.MODEL}",gpu="0",gpu_uuid="gpu-0"'
        # Raw passthrough and llama-style normalization, but no Strata-only
        # completed-request counter: the llama parser still owns this backend.
        self.assertIn(f"llamacpp:prompt_tokens_total{{{labels}}} 48213", body)
        self.assertIn(f"ai_model_prompt_tokens_total{{{labels}}} 48213.0", body)
        self.assertIn(f"ai_model_cached_prompt_tokens_total{{{labels}}} 12000.0", body)
        self.assertNotIn("ai_model_requests_completed_total", body)

    def test_unsupported_metrics_format_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported metrics_format"):
            validate_backend_metrics_format({"backend": {"gpus": ["0"], "metrics_format": "vllm"}})

    def test_backend_health_url_resolution(self) -> None:
        backend = {"url": "http://127.0.0.1:18081/metrics/prometheus", "gpus": ["0"]}
        self.assertEqual(backend_health_url(backend), "http://127.0.0.1:18081/v1/status")
        self.assertEqual(
            backend_health_url({**backend, "health_path": "/readyz"}),
            "http://127.0.0.1:18081/readyz",
        )
        self.assertEqual(
            backend_health_url({**backend, "health_url": "http://127.0.0.1:9999/v1/status"}),
            "http://127.0.0.1:9999/v1/status",
        )

    def test_health_json_subtree_is_strictly_typed(self) -> None:
        document = {
            "loaded": True,
            "model": "m",
            "context": {"native": 524288, "max_positions": 524288},
            "concurrency": {"serving": 4},
            "dialects": ["/v1/chat/completions"],
        }
        expected = {
            "loaded": True,
            "model": "m",
            "context": {"native": 524288},
            "concurrency": {"serving": 4},
        }
        self.assertTrue(json_subtree_match(document, expected))
        self.assertTrue(json_subtree_match(document, {}))
        self.assertFalse(json_subtree_match({"loaded": 1}, {"loaded": True}))
        self.assertFalse(json_subtree_match({"loaded": True}, {"loaded": 1}))
        self.assertFalse(json_subtree_match({"model": 4}, {"model": "4"}))
        self.assertFalse(json_subtree_match({"slots": 4.0}, {"slots": 4}))
        self.assertFalse(json_subtree_match({"slots": 4}, {"slots": 4.0}))
        self.assertFalse(json_subtree_match({"context": "524288"}, {"context": {"native": 524288}}))
        self.assertFalse(json_subtree_match({"model": "m"}, {"model": "m", "loaded": True}))
        self.assertFalse(json_subtree_match({"a": [1, 2]}, {"a": [1]}))
        self.assertTrue(json_subtree_match({"a": [True, 1]}, {"a": [True, 1]}))
        self.assertFalse(json_subtree_match({"a": [1, True]}, {"a": [True, 1]}))

    def stats_document(self) -> dict:
        return {
            "engine": {"model": self.MODEL, "context": 524288, "batch_slots": 4, "gen": 2},
            "live": {"slots": [
                {"state": "idle", "held_tokens": 131072},
                {"state": "reading", "prompt_tokens": 65536, "generated": 0},
                {"state": "decoding", "prompt_tokens": 8192, "generated": 128},
                {"state": "idle", "held_tokens": 0},
            ]},
            "requests": [
                {"gen": 2, "finish": "stop", "duration_s": 10, "first_engine_token_s": 1},
                {"gen": 2, "finish": "length", "duration_s": 20, "first_engine_token_s": 3},
                {"gen": 1, "finish": "stop", "duration_s": 500, "first_engine_token_s": 100},
                {"gen": 2, "finish": "cancel", "duration_s": 999, "first_engine_token_s": 999},
            ],
            "hardware": {"gpu_mem_used": 100 * 2**30},
        }

    def telemetry_backend(self) -> dict:
        return self.backend(stats_url="http://127.0.0.1:18081/metrics?requests=all",
                            systemd_unit="ai-qwen4-strata.service")

    def test_strata_stats_publish_context_occupancy_and_current_successful_latency(self) -> None:
        output = parse_strata_stats(self.stats_document(), self.labels(), set())
        labels = f'{{host_id="test",model="{self.MODEL}",gpu="0",gpu_uuid="gpu-0",runtime="strata"}}'
        for metric, value in {
            "ai_model_context_tokens": 524288.0,
            "ai_model_kv_capacity_tokens": 2097152.0,
            "ai_model_kv_used_tokens": 204928.0,
            "ai_model_request_p95_seconds": 20.0,
            "ai_model_ttft_seconds": 2.0,
        }.items():
            self.assertIn(f"{metric}{labels} {value}", output)
        self.assertFalse(any(line.startswith("ai_model_vram_bytes{") for line in output))

    def test_strata_unknown_latency_and_incomplete_slots_are_not_reported_as_zero(self) -> None:
        stats = self.stats_document()
        stats["live"]["slots"] = []
        stats["requests"] = [{"gen": 2, "finish": "stop", "duration_s": None,
                              "first_engine_token_s": float("nan")}]
        output = parse_strata_stats(stats, self.labels(), set())
        for name in ("ai_model_ttft_seconds{", "ai_model_request_p95_seconds{", "ai_model_kv_used_tokens{"):
            self.assertFalse(any(line.startswith(name) for line in output))
        self.assertTrue(any(line.startswith("ai_model_context_tokens{") for line in output))

    def test_strata_telemetry_scrape_excludes_other_gpu_processes_and_exports_both_cards(self) -> None:
        body = self.scrape_body(backends={"qwen4_strata": self.telemetry_backend()})
        for gpu, value in ((0, 2 * 2**30), (1, 3 * 2**30)):
            labels = f'{{host_id="unconfigured",model="{self.MODEL}",gpu="{gpu}",gpu_uuid="gpu-{gpu}",runtime="strata"}}'
            self.assertIn(f"ai_model_vram_bytes{labels} {float(value)}", body)
        self.assertIn(f'ai_backend_stats_up{{backend="qwen4_strata",model="{self.MODEL}"}} 1', body)
        self.assertIn(f'ai_backend_process_metrics_up{{backend="qwen4_strata",model="{self.MODEL}"}} 1', body)
        self.assertIn("ai_model_kv_used_tokens{", body)
        self.assertIn("ai_model_request_p95_seconds{", body)

    def test_strata_unavailable_stats_do_not_hide_healthy_counters_or_invent_gauges(self) -> None:
        for stats, unavailable in ((None, True), ({"engine": {"model": "different-model"}}, False)):
            with self.subTest(stats=stats, unavailable=unavailable):
                body = self.scrape_body(backends={"qwen4_strata": self.telemetry_backend()},
                                        stats=stats, stats_error=unavailable)
                self.assertIn(f'ai_backend_up{{backend="qwen4_strata",model="{self.MODEL}"}} 1', body)
                self.assertIn(f'ai_backend_stats_up{{backend="qwen4_strata",model="{self.MODEL}"}} 0', body)
                self.assertIn("ai_model_completion_tokens_total{", body)
                self.assertNotIn("ai_model_context_tokens{", body)
                self.assertNotIn("ai_model_ttft_seconds{", body)

    def test_strata_unavailable_process_data_does_not_substitute_whole_device_vram(self) -> None:
        body = self.scrape_body(backends={"qwen4_strata": self.telemetry_backend()}, process_error=True)
        self.assertIn(f'ai_backend_process_metrics_up{{backend="qwen4_strata",model="{self.MODEL}"}} 0', body)
        self.assertNotIn("ai_model_vram_bytes{", body)
        self.assertIn("ai_model_context_tokens{", body)

    def test_nvidia_process_allocation_is_parsed_per_uuid_and_pid(self) -> None:
        with patch("ai_metrics_exporter.subprocess.check_output",
                   return_value="111, gpu-a, 2048\n111, gpu-b, 3072\n999, gpu-a, 100\n"):
            self.assertEqual(read_nvidia_process_memory(),
                             {("gpu-a", 111): 2 * 2**30, ("gpu-b", 111): 3 * 2**30,
                              ("gpu-a", 999): 100 * 2**20})
        with patch("ai_metrics_exporter.subprocess.check_output", return_value="111, gpu-a, N/A\n"):
            with self.assertRaises(ValueError):
                read_nvidia_process_memory()

    def test_model_process_membership_comes_from_its_dedicated_cgroup(self) -> None:
        with patch("ai_metrics_exporter.subprocess.check_output",
                   return_value="/system.slice/model.service\n"), patch.object(Path, "read_text",
                                                                              return_value="111\n112\n"):
            self.assertEqual(read_systemd_unit_pids("model.service"), {111, 112})
        with patch("ai_metrics_exporter.subprocess.check_output", return_value="\n"):
            with self.assertRaisesRegex(ValueError, "dedicated cgroup"):
                read_systemd_unit_pids("model.service")

    def test_telemetry_inputs_require_strata_and_nonempty_values(self) -> None:
        for field in ("stats_url", "systemd_unit"):
            for value in ("", None, 1):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        validate_backend_metrics_format({"backend": self.backend(**{field: value})})
            with self.assertRaises(ValueError):
                validate_backend_metrics_format({"backend": self.backend(metrics_format=None,
                                                                         **{field: "configured"})})


class ThroughputRetentionTest(unittest.TestCase):
    def labels(self) -> dict[str, str]:
        return {"host_id": "ai-server", "model": "flash", "gpu": "0", "gpu_uuid": "gpu-a"}

    def values_for(self, lines: list[str], metric: str) -> list[str]:
        return [line for line in lines if line.startswith(metric + "{")]

    def test_freetoken_zero_decode_holds_plateau(self) -> None:
        state: dict[str, float] = {}
        labels = self.labels()
        first, _ = parse_freetoken_stats(
            {"throughput": {"decode_tps": 30.5, "prefill_tps": 400.0}, "requests": {}},
            labels,
            set(),
            state,
        )
        self.assertTrue(all(line.endswith(" 30.5") for line in self.values_for(first, "ai_model_decode_tokens_per_second")))
        second, _ = parse_freetoken_stats(
            {"throughput": {"decode_tps": 0.0, "prefill_tps": 0.0}, "requests": {}},
            labels,
            set(),
            state,
        )
        self.assertTrue(all(line.endswith(" 30.5") for line in self.values_for(second, "ai_model_decode_tokens_per_second")))
        self.assertTrue(all(line.endswith(" 400.0") for line in self.values_for(second, "ai_model_prefill_tokens_per_second")))
        third, _ = parse_freetoken_stats(
            {"throughput": {"decode_tps": 12.0, "prefill_tps": 0.0}, "requests": {}},
            labels,
            set(),
            state,
        )
        self.assertTrue(all(line.endswith(" 12.0") for line in self.values_for(third, "ai_model_decode_tokens_per_second")))
        self.assertTrue(all(line.endswith(" 400.0") for line in self.values_for(third, "ai_model_prefill_tokens_per_second")))

    def test_llama_zero_decode_holds_plateau(self) -> None:
        state: dict[str, float] = {}
        labels = self.labels()
        _, _ = parse_llama_metrics("llamacpp:predicted_tokens_seconds 25", labels, set(), state)
        output, _ = parse_llama_metrics("llamacpp:predicted_tokens_seconds 0", labels, set(), state)
        decode_lines = self.values_for(output, "ai_model_decode_tokens_per_second")
        self.assertTrue(all(line.endswith(" 25.0") for line in decode_lines))
        raw_lines = [line for line in output if line.startswith("llamacpp:predicted_tokens_seconds")]
        self.assertTrue(all(line.endswith(" 0") for line in raw_lines))

    def test_retention_is_scoped_per_model(self) -> None:
        state: dict[str, float] = {}
        retain_nonzero_rate(state, "a", "ai_model_decode_tokens_per_second", 20)
        value = retain_nonzero_rate(state, "b", "ai_model_decode_tokens_per_second", 0)
        self.assertEqual(value, 0)


class HostCostPeriodTest(unittest.TestCase):
    config = {
        "host_id": "test-host",
        "timezone": "Asia/Tokyo",
        "max_sample_gap_seconds": 20_000,
        "baseline": {"mode": "baseline_non_gpu_w", "baseline_non_gpu_w": 120},
        "tariffs": [
            {"id": "tariff", "effective_from": "2026-01-01", "components_jpy_per_kwh": {"rate": 36.0}}
        ],
    }

    def samples_with_labels(self) -> list[tuple[str, dict[str, str], float]]:
        return self.accounting.metrics()

    def test_day_period_resets_at_jst_midnight(self) -> None:
        tz = ZoneInfo("Asia/Tokyo")
        first_jst_day = datetime(2026, 9, 7, 23, 0, tzinfo=tz)
        second_jst_day = first_jst_day + timedelta(hours=3)
        gpu = {"gpu-a": {"power_watts": 20, "model": None, "active": False}}
        with tempfile.TemporaryDirectory() as temporary:
            self.accounting = CostAccounting(self.config, {}, Path(temporary) / "state.json")
            self.accounting.observe(first_jst_day.timestamp(), gpu, {})
            self.accounting.observe(second_jst_day.timestamp(), gpu, {})
            self.accounting.observe(second_jst_day.timestamp() + 3600, gpu, {})

            periods = {
                name: (labels, value)
                for name, labels, value in self.samples_with_labels()
                if name.startswith("ai_host_electricity_cost_jpy_") and name != "ai_host_electricity_cost_jpy_total"
            }
            today_labels, today_value = periods["ai_host_electricity_cost_jpy_today"]
            # 140 W wall power for one hour: 504000 J = 0.14 kWh at 36 JPY/kWh.
            self.assertAlmostEqual(today_value, 0.14 * 36, places=6)
            self.assertEqual(today_labels["period"], second_jst_day.date().isoformat())

            week_labels, week_value = periods["ai_host_electricity_cost_jpy_week_to_date"]
            self.assertEqual(
                week_labels["period"],
                (
                    second_jst_day.date()
                    - timedelta(days=second_jst_day.weekday())
                ).isoformat(),
            )
            self.assertGreater(week_value, today_value)

            month_labels, _month_value = periods["ai_host_electricity_cost_jpy_month_to_date"]
            self.assertEqual(month_labels["period"], first_jst_day.strftime("%Y-%m"))

    def test_period_rebases_after_counter_decrease(self) -> None:
        timestamp = datetime(2026, 9, 7, 12, 0, tzinfo=UTC).timestamp()
        gpu = {"gpu-a": {"power_watts": 20, "model": None, "active": False}}
        with tempfile.TemporaryDirectory() as temporary:
            self.accounting = CostAccounting(self.config, {}, Path(temporary) / "state.json")
            self.accounting.observe(timestamp, gpu, {})
            self.accounting.observe(timestamp + 600, gpu, {})
            self.accounting.state["host_cost_periods"]["tariff\x1fday"]["baseline"] = 5.0
            self.accounting.observe(timestamp + 1200, gpu, {})
            today = [
                value
                for name, _labels, value in self.samples_with_labels()
                if name == "ai_host_electricity_cost_jpy_today"
            ]
            self.assertEqual(today, [0.0])


class CpuProfilerTest(unittest.TestCase):
    def test_rapl_power_delta_and_wrap(self) -> None:
        watts = rapl_power_watts(1_000_000.0, 6_000_000.0, 10_000_000.0, 5.0)
        self.assertIsNotNone(watts)
        self.assertAlmostEqual(watts if watts is not None else -1.0, 1.0, places=9)
        wrapped = rapl_power_watts(9_000_000.0, 2_000_000.0, 10_000_000.0, 2.0)
        self.assertIsNotNone(wrapped)
        self.assertAlmostEqual(wrapped if wrapped is not None else -1.0, 1.5, places=9)
        self.assertIsNone(rapl_power_watts(None, 2_000_000.0, 10_000_000.0, 2.0))

    def test_bucket_index_and_label(self) -> None:
        self.assertEqual(bucket_index(24.99, 5.0), 4)
        self.assertEqual(bucket_label(4, 5.0), "20-25")
        self.assertEqual(bucket_label(bucket_index(100.0, 5.0), 5.0), "95-100")
        self.assertEqual(bucket_index(-1.0, 5.0), 0)

    def test_bucket_window_drops_oldest(self) -> None:
        profiler = CpuPowerProfiler(
            {"host_id": "test", "bucket_width_percent": 5.0, "bucket_window_samples": 3},
            None,
        )
        for watts in (10.0, 20.0, 30.0, 40.0, 50.0):
            profiler.update_bucket(2.5, watts)
        self.assertEqual(profiler.state["buckets"]["00-05"], [30.0, 40.0, 50.0])

    def test_cpu_utilization_percent(self) -> None:
        util = cpu_utilization_percent((100.0, 10.0), (200.0, 60.0))
        self.assertAlmostEqual(util if util is not None else -1.0, 50.0)
        self.assertIsNone(cpu_utilization_percent(None, (200.0, 60.0)))

    def test_interpolate_power(self) -> None:
        points = [(2.5, 10.0), (7.5, 50.0), (12.5, 90.0)]
        at_mid = interpolate_power(points, 5.0)
        self.assertAlmostEqual(at_mid if at_mid is not None else -1.0, 30.0)
        self.assertEqual(interpolate_power(points, 0.0), 10.0)
        self.assertEqual(interpolate_power(points, 20.0), 90.0)
        self.assertEqual(interpolate_power([(7.5, 50.0)], 1.0), 50.0)
        self.assertIsNone(interpolate_power([], 1.0))

    def test_bucket_points_from_labels(self) -> None:
        self.assertEqual(bucket_points({'bucket="20-25"': 40.0}), [(22.5, 40.0)])


class WallIdlePlusCpuTest(unittest.TestCase):
    baseline = {
        "mode": "wall_idle_plus_cpu_w",
        "base_idle_total_w": 120.0,
        "default_gpu_idle_reference_w": 20.0,
    }
    pricing = {"prices": [], "comparisons": [], "fx_rates": []}
    tariff = [
        {"id": "t", "effective_from": "2026-01-01", "components_jpy_per_kwh": {"rate": 36.0}}
    ]

    def make(self, baseline: dict) -> CostAccounting:
        return CostAccounting(
            {"host_id": "test", "tariffs": self.tariff, "baseline": baseline},
            self.pricing,
            None,
        )

    def values(self, accounting: CostAccounting) -> dict[str, float]:
        output: dict[str, float] = {}
        for name, _labels, value in accounting.metrics():
            output.setdefault(name, value)
        return output

    def test_host_power_includes_cpu_only_when_measured(self) -> None:
        gpus = {"gpu-a": 40.0, "gpu-b": 20.0}
        self.assertAlmostEqual(host_power_watts(self.baseline, gpus), 140.0)
        self.assertAlmostEqual(host_power_watts(self.baseline, gpus, 80.0), 220.0)

    def test_observe_integrates_cpu_and_host_energy(self) -> None:
        accounting = self.make(self.baseline)
        gpus = {"gpu-a": {"power_watts": 20.0, "model": None, "active": False}}
        accounting.observe(100.0, gpus, {}, cpu_power_watts=100.0)
        accounting.observe(110.0, gpus, {}, cpu_power_watts=200.0)
        values = self.values(accounting)
        self.assertAlmostEqual(values["ai_host_cpu_energy_joules_total"], 1500.0, places=6)
        # Host: trapezoid of (120+100) and (120+200) over 10 s = 2700 J.
        self.assertAlmostEqual(values["ai_host_estimated_energy_joules_total"], 2700.0, places=6)

    def test_flat_baseline_mode_still_records_cpu_energy(self) -> None:
        accounting = self.make(
            {
                "mode": "wall_idle_total_w",
                "wall_idle_total_w": 300.0,
                "default_gpu_idle_reference_w": 20.0,
            }
        )
        gpus = {"gpu-a": {"power_watts": 20.0, "model": None, "active": False}}
        accounting.observe(100.0, gpus, {}, cpu_power_watts=100.0)
        accounting.observe(110.0, gpus, {}, cpu_power_watts=200.0)
        values = self.values(accounting)
        self.assertAlmostEqual(values["ai_host_cpu_energy_joules_total"], 1500.0, places=6)
        # Flat 300 W baseline must ignore CPU power.
        self.assertAlmostEqual(values["ai_host_estimated_energy_joules_total"], 3000.0, places=6)


if __name__ == "__main__":
    unittest.main()
