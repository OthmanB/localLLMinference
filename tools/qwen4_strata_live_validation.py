#!/usr/bin/env python3
"""Internal migration probes; systemd supplies private environment/credentials, never CLI tokens."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'qwen4-35b-a3b-q4-strata-native'
OLD_MODEL = 'qwen3.8-27b-q4-gpukv-native'
PRIVATE = 'http://127.0.0.1:18081'
PUBLIC = 'http://127.0.0.1:8080'
HEALTH = dict(loaded=True, model=MODEL, context=dict(native=524288), concurrency=dict(serving=4))


class BackendNotLoaded(RuntimeError):
    """A startup state, unlike a loaded engine with the wrong capacity."""


def backend_checks() -> dict:
    state = http_json(PRIVATE, '/v1/status')
    if state.get('loaded') is not True:
        raise BackendNotLoaded('Strata is not loaded')
    if (state.get('model') != MODEL or state.get('context', {}).get('native') != 524288
            or state.get('concurrency', {}).get('serving') != 4):
        raise RuntimeError('Loaded Strata model/context/four-slot capacity differs')
    engine = http_json(PRIVATE, '/metrics')['engine']
    expected = dict(expert_slots=10240, experts=10240, kv='int8', kv_resident=262144,
                    arena_mib=0, batch_slots=4, batch_groups=1, drafting='dflash2')
    if any(engine.get(key) != value for key, value in expected.items()):
        raise RuntimeError('Effective Strata residency/KV/DFlash2 configuration differs')
    return dict(status='passed', model=MODEL, slots=4, context_tokens=524288, effective_engine=engine)


def wait_backend() -> dict:
    until = time.monotonic() + 240
    while True:
        try:
            return backend_checks()
        except (OSError, BackendNotLoaded):
            if time.monotonic() >= until:
                raise RuntimeError('Strata did not finish loading within 240 seconds')
            time.sleep(1)


def metrics_checks(expected_cached_tokens: int, *, url: str | None = None) -> dict:
    import ai_metrics_exporter as exporter
    required = ('ai_backend_up', 'ai_model_up', 'ai_model_prompt_tokens_total',
                'ai_model_cached_prompt_tokens_total', 'ai_model_completion_tokens_total',
                'ai_model_requests_completed_total')
    if url is None:
        url = 'http://' + os.environ['AI_METRICS_LISTEN_HOST'] + ':9108/metrics'
    until = time.monotonic() + 15
    while True:
        observed = {}
        gpu_up = {}
        with urllib.request.urlopen(url, timeout=5) as response:
            for line in response.read().decode().splitlines():
                match = exporter.METRIC_LINE.match(line)
                if not match:
                    continue
                name, _, labels, value = match.groups()
                if name not in required:
                    continue
                labels = exporter.parse_prometheus_labels(labels)
                if labels.get('model') != MODEL:
                    continue
                if name == 'ai_backend_up':
                    if labels.get('backend') == 'qwen4_strata':
                        observed[name] = float(value)
                    continue
                if name == 'ai_model_up':
                    if labels.get('gpu') in ('0', '1'):
                        gpu_up[labels['gpu']] = float(value)
                    continue
                if labels.get('runtime') != 'strata' or labels.get('gpu') != '0':
                    continue
                observed[name] = float(value)
        observed['ai_model_up'] = min(gpu_up.values()) if set(gpu_up) == {'0', '1'} else 0
        if (all(name in observed for name in required)
                and observed['ai_backend_up'] == 1 and observed['ai_model_up'] == 1
                and observed['ai_model_cached_prompt_tokens_total'] >= expected_cached_tokens
                and observed['ai_model_prompt_tokens_total'] > 0
                and observed['ai_model_completion_tokens_total'] > 0
                and observed['ai_model_requests_completed_total'] >= 8):
            return observed
        if time.monotonic() >= until:
            missing = sorted(set(required) - observed.keys())
            raise RuntimeError(f'Strata exporter readiness/cache accounting failed: missing={missing}, observed={observed}')
        time.sleep(0.25)


def settings():
    from lan_inference_gateway.config import GatewaySettings
    return GatewaySettings.from_env()


def auth_headers() -> dict[str, str]:
    key = settings().client_api_key()
    if not key:
        raise RuntimeError('Public authentication must remain configured')
    return {'Authorization': 'Bearer ' + key}


def http_json(base: str, path: str, payload: dict | None = None, *, auth: bool = False) -> dict:
    headers = {'Content-Type': 'application/json'}
    if auth:
        headers.update(auth_headers())
    request = urllib.request.Request(base + path, headers=headers,
        data=None if payload is None else json.dumps(payload).encode())
    with urllib.request.urlopen(request, timeout=1800 if payload else 5) as response:
        return json.load(response)


def configuration() -> dict:
    import ai_metrics_exporter as exporter
    cfg = settings()
    if not cfg.client_api_key() or len(cfg.backends) != 1 or cfg.pools:
        raise RuntimeError('Expected one authenticated backend without replica pools')
    backend = cfg.backends[0]
    admission = backend.cold_admission
    if (backend.models != (MODEL,) or backend.base_url != PRIVATE
            or backend.health_path != '/v1/status' or backend.health_json != HEALTH
            or admission is None or admission.max_active_leases != 4
            or admission.dispatch_running_limit != 3 or admission.queue_depth != 4
            or admission.cold_min_input_tokens != 0
            or admission.metrics_url != PRIVATE + '/metrics?format=prometheus'
            or admission.queue_timeout_seconds != 1800 or admission.upstream_timeout_seconds != 1800):
        raise RuntimeError('Gateway is not configured for the bounded four-slot profile')
    backends = exporter.load_backends()
    exporter.validate_backend_gpu_ownership(backends)
    exporter.validate_backend_metrics_format(backends)
    exporter.validate_backend_health(backends)
    if len(backends) != 1:
        raise RuntimeError('Expected a single Strata exporter backend')
    metrics = next(iter(backends.values()))
    if (metrics.get('runtime') != 'strata' or metrics.get('metrics_format') != 'strata'
            or metrics.get('model') != MODEL or metrics.get('health_json') != HEALTH
            or metrics.get('url') != PRIVATE + '/metrics/prometheus'
            or metrics.get('health_url') != PRIVATE + '/v1/status'
            or exporter.backend_gpus(metrics) != ('0', '1')):
        raise RuntimeError('Exporter configuration differs from the Strata contract')
    profile = Path(os.environ['CREDENTIALS_DIRECTORY']) / 'run-config'
    production = json.loads(profile.read_text())
    qualified = json.loads((ROOT / 'operations/config/ai-qwen4-strata.json').read_text())
    if production != qualified:
        raise RuntimeError('Service credential does not contain the qualified run configuration')
    return dict(status='passed', authenticated=True, model=MODEL, slots=4, context_tokens=524288)


def public_checks(model: str) -> dict:
    for path in ('/v1/models', '/readyz'):
        try:
            with urllib.request.urlopen(PUBLIC + path, timeout=5) as response:
                code = response.status
        except urllib.error.HTTPError as error:
            code = error.code
        if code != 401:
            raise RuntimeError('Public authentication was not preserved')
    models = http_json(PUBLIC, '/v1/models', auth=True)
    if [row['id'] for row in models['data']] != [model]:
        raise RuntimeError('Authenticated public model listing differs')
    ready = http_json(PUBLIC, '/readyz', auth=True)
    if ready.get('status') != 'ready':
        raise RuntimeError('Authenticated gateway readiness failed')
    return dict(status='passed', model=model, authenticated=True)


def scheduler(model: str) -> dict:
    from lan_inference_gateway.admission import parse_scheduler_metrics
    path = '/metrics' if model == OLD_MODEL else '/metrics?format=prometheus'
    request = urllib.request.Request(PRIVATE + path, headers={'Accept': 'text/plain'})
    with urllib.request.urlopen(request, timeout=5) as response:
        observed = parse_scheduler_metrics(response.read().decode(), model)
    return dict(running=observed.running, waiting=observed.waiting)


def protocol_checks() -> dict:
    reply = http_json(PUBLIC, '/v1/chat/completions', {
        'model': MODEL, 'messages': [{'role': 'user', 'content': 'Reply with one short sentence.'}],
        'max_tokens': 32, 'temperature': 0, 'reasoning_effort': 'none'}, auth=True)
    if reply.get('model') != MODEL or not reply['choices'][0]['message'].get('content'):
        raise RuntimeError('Public non-streaming completion did not contain generated content')
    tool = {'type': 'function', 'function': {'name': 'migration_probe',
        'description': 'Report the integer nonce supplied in the user request.',
        'parameters': {'type': 'object', 'properties': {'nonce': {'type': 'integer'}},
                       'required': ['nonce'], 'additionalProperties': False}}}
    reply = http_json(PUBLIC, '/v1/chat/completions', {
        'model': MODEL, 'messages': [{'role': 'user', 'content': 'Call migration_probe with nonce 17. Do not answer in text.'}],
        'tools': [tool], 'tool_choice': {'type': 'function', 'function': {'name': 'migration_probe'}},
        'max_tokens': 256, 'temperature': 0, 'reasoning_effort': 'none'}, auth=True)
    calls = reply['choices'][0]['message'].get('tool_calls', [])
    if (reply.get('model') != MODEL or len(calls) != 1
            or calls[0]['function']['name'] != 'migration_probe'
            or json.loads(calls[0]['function']['arguments']) != {'nonce': 17}):
        raise RuntimeError('Public tool-call protocol check failed; no external tool was executed')
    return dict(nonstream=True, tool_call=True)


def unsafe_sample(row: dict) -> bool:
    # A5000 firmware targets 84 C and reports a 90 C maximum operating temperature.
    return (len(row['gpus']) != 2 or any(g['temperature_c'] >= 88 for g in row['gpus'])
            or row['cpu_temperature_c'] >= 85 or row['mem_available'] < 64 * 2**30
            or row['process_tree_swap'] > 0 or row['process_tree_pss'] <= 0)


def full_acceptance(*, target_tokens: int = 515000, followup_tokens: int = 8192) -> dict:
    from qwen4_strata_capacity_benchmark import prompt_for, sample, stream_request
    if (target_tokens < 512 or followup_tokens < 2
            or target_tokens + 256 + followup_tokens + 512 > 524288):
        raise ValueError('Acceptance prompt and continuations must fit the 524288-token window')
    configuration()
    public_checks(MODEL)
    protocols = protocol_checks()
    pid = int(subprocess.check_output(['systemctl', 'show', '--property=MainPID', '--value',
                                      'ai-qwen4-strata.service'], text=True, timeout=5))
    if pid <= 0:
        raise RuntimeError('Candidate backend has no main process')
    done, samples = threading.Event(), []

    def monitor() -> None:
        while not done.wait(1):
            try:
                row = sample(SimpleNamespace(pid=pid), PRIVATE)
                row['engine_metrics'] = {'engine': row.get('engine_metrics', {}).get('engine', {})}
                samples.append(row)
                if unsafe_sample(row):
                    readings = dict(gpus=row['gpus'], cpu_temperature_c=row['cpu_temperature_c'],
                                    mem_available_gib=row['mem_available'] / 2**30,
                                    process_tree_swap=row['process_tree_swap'],
                                    process_tree_pss=row['process_tree_pss'])
                    raise RuntimeError('Safety threshold reached: ' + json.dumps(readings))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print('Acceptance safety stop: ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
                # Exit this probe immediately. The supervising root transaction restores vLLM;
                # it stops only owned units, never an unrelated GPU PID.
                os._exit(2)

    sampler = threading.Thread(target=monitor, daemon=True)
    sampler.start()
    try:
        nonce = str(time.time_ns())
        prompts = [prompt_for(PRIVATE, target_tokens, slot, nonce)[0] for slot in range(4)]
        barrier = threading.Barrier(4)
        headers = auth_headers()
        with ThreadPoolExecutor(max_workers=4) as workers:
            futures = [workers.submit(stream_request, PUBLIC, MODEL, prompt, 256, barrier,
                                      slot, 1800, headers=headers) for slot, prompt in enumerate(prompts)]
            cold = [future.result() for future in futures]
        if any(row['status'] != 'passed' for row in cold):
            raise RuntimeError('A public near-full cold request failed')
        for row in cold:
            if (abs(row['usage']['prompt_tokens'] - target_tokens) > 256
                    or row['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0)):
                raise RuntimeError('Cold input was truncated or unexpectedly cached')
        barrier = threading.Barrier(4)
        with ThreadPoolExecutor(max_workers=4) as workers:
            futures = []
            for slot, (prompt, previous) in enumerate(zip(prompts, cold)):
                history = [{'role': 'user', 'content': prompt},
                           {'role': 'assistant', 'content': previous['response_text']},
                           {'role': 'user', 'content': 'Continue with much more Python code. Do not summarize; elaborate the implementation.'}]
                futures.append(workers.submit(stream_request, PUBLIC, MODEL, history, followup_tokens,
                                              barrier, slot, 1800, headers=headers))
            warm = [future.result() for future in futures]
        for row in warm:
            if (row['status'] != 'passed'
                    or row['usage'].get('prompt_tokens_details', {}).get('cached_tokens', 0) < target_tokens - 256
                    or row['usage']['total_tokens'] > 524288):
                raise RuntimeError('An independent near-full prefix was lost, truncated, or over context')
        overlap = max(row['first_token'] for row in warm) < min(row['last_token'] for row in warm)
        if not overlap:
            raise RuntimeError('Four public decode intervals did not overlap')
        if not samples:
            raise RuntimeError('No hardware safety samples were recorded')
        count = sum(row['usage']['completion_tokens'] for row in warm)
        interval = max(row['last_token'] for row in warm) - min(row['first_token'] for row in warm)
        exported = metrics_checks(sum(row['usage']['prompt_tokens_details']['cached_tokens'] for row in warm))
        for row in cold + warm:
            row.pop('response_text', None)
        return dict(status='passed', model=MODEL, sessions=4, context_tokens=524288,
                    target_tokens=target_tokens, followup_tokens=followup_tokens,
                    cold_requests=cold, followup_requests=warm, all_decode_intervals_overlap=overlap,
                    aggregate_generation_window_tok_s=count / interval,
                    protocol_checks=protocols, exporter_checks=exported, samples=samples)
    finally:
        done.set()
        sampler.join(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('configuration', 'backend', 'public', 'idle', 'full'), required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--target-tokens', type=int, default=515000,
                        help='acceptance prompt size; allocation remains 524288 tokens per slot')
    parser.add_argument('--followup-tokens', type=int, default=8192)
    args = parser.parse_args()
    if args.mode == 'configuration':
        result = configuration()
    elif args.mode == 'backend':
        result = wait_backend()
    elif args.mode == 'public':
        result = public_checks(args.model)
    elif args.mode == 'idle':
        result = scheduler(args.model)
    else:
        if args.model != MODEL:
            parser.error('Full acceptance is restricted to the prepared Qwen4 model')
        result = full_acceptance(target_tokens=args.target_tokens, followup_tokens=args.followup_tokens)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
