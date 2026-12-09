from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'operations'))
import promote_qwen4_512k as deploy
import qwen4_strata_capacity_benchmark as benchmark
import qwen4_strata_live_validation as live
import qwen_gpu_monitor as monitor
import ai_metrics_exporter as exporter
from ai_cost_accounting import CostAccounting


@pytest.fixture
def endpoint():
    state = {'body': b'{"loaded":true}', 'received': []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(state.get('responses', {}).get(self.path, state['body']))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state['received'].append((self.headers.get('Authorization'), body))
            if self.headers.get('Authorization') != 'Bearer fixture-key':
                self.send_error(401)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            chunks = [dict(choices=[dict(delta=dict(content='ready '))]),
                      dict(choices=[dict(delta=dict(content='now'), finish_reason='stop')]),
                      dict(choices=[], usage=dict(prompt_tokens=12, completion_tokens=2, total_tokens=14))]
            for chunk in chunks:
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize('payload', [b'{"loaded":false}', b'{"loaded":1}', b'{}', b'[]', b'bad json'])
def test_monitor_does_not_report_unloaded_or_invalid_http_200_as_ready(endpoint, payload):
    base, state = endpoint
    state['body'] = payload
    result = monitor.health_snapshot(base, require_loaded=True)
    assert result['status'] == 200
    assert result['ready'] is False


def test_monitor_reports_loaded_and_preserves_legacy_status_only_health(endpoint):
    base, state = endpoint
    assert monitor.health_snapshot(base, require_loaded=True) == {'status': 200, 'ready': True}
    state['body'] = b'{"loaded":false}'
    assert monitor.health_snapshot(base) == {'status': 200}


def test_stream_helper_authenticates_and_retains_content_usage_and_finish(endpoint):
    base, state = endpoint
    result = benchmark.stream_request(base, 'new-model', 'request', 32, threading.Barrier(1),
                                      0, 5, headers={'Authorization': 'Bearer fixture-key'})
    assert result['status'] == 'passed'
    assert result['response_text'] == 'ready now'
    assert result['usage'] == {'prompt_tokens': 12, 'completion_tokens': 2, 'total_tokens': 14}
    assert result['finish_reason'] == 'stop'
    assert state['received'][0][0] == 'Bearer fixture-key'
    assert state['received'][0][1]['model'] == 'new-model'


def test_stream_helper_without_auth_reports_protected_endpoint_failure(endpoint):
    base, state = endpoint
    result = benchmark.stream_request(base, 'new-model', 'request', 32, threading.Barrier(1), 0, 5)
    assert result['status'] == 'error'
    assert result['error'].startswith('HTTP 401:')
    assert state['received'][0][0] is None


def test_environment_merge_preserves_credentials_unknown_options_and_final_newline():
    private = '# preserved\nGATEWAY_KEY="not $ shell # expanded"\nLAN_INFERENCE_BACKENDS=old\nOTHER=keep'
    merged = deploy.merge_env(private, 'LAN_INFERENCE_BACKENDS=new\nLAN_INFERENCE_POOLS=[]\n')
    assert merged == '# preserved\nGATEWAY_KEY="not $ shell # expanded"\nOTHER=keep\nLAN_INFERENCE_BACKENDS=new\nLAN_INFERENCE_POOLS=[]\n'


def test_environment_merge_removes_stale_duplicate_public_settings():
    merged = deploy.merge_env('A=first\nSECRET=keep\nA=last\n', 'A=current\n')
    assert merged == 'SECRET=keep\nA=current\n'


def test_asset_seal_rejects_changed_inputs(tmp_path):
    asset = tmp_path / 'weights'
    asset.write_bytes(b'qualified model')
    records = deploy.seal([asset])
    deploy.verify_seal(records)
    asset.write_bytes(b'changed model weights')
    with pytest.raises(RuntimeError, match='Staged input changed'):
        deploy.verify_seal(records)


@pytest.fixture
def system(tmp_path, monkeypatch):
    units = {unit: dict(active=unit in deploy.OLD, enabled=unit in deploy.OLD)
             for unit in (*deploy.OLD, *deploy.NEW)}
    units['unrelated-rag.service'] = dict(active=True, enabled=True)
    monkeypatch.setattr(deploy, 'CURRENT', tmp_path / 'activation.json')
    monkeypatch.setattr(deploy, 'STAGED', tmp_path / 'staged.json')
    monkeypatch.setattr(deploy, 'DRAIN_ROOT', tmp_path / 'run')
    deploy.save(deploy.STAGED, {'files': {}, 'inputs': []})

    def run(*args, check=True, timeout=60):
        if args[0] == 'nvidia-smi':
            return subprocess.CompletedProcess(args, 0, '32000\n32000\n', '')
        assert args[0] == 'systemctl'
        action = args[1]
        names = [arg for arg in args[2:] if arg.endswith('.service')]
        if action in ('is-active', 'is-enabled'):
            field = 'active' if action == 'is-active' else 'enabled'
            return subprocess.CompletedProcess(args, 0 if units[names[0]][field] else 3, '', '')
        for unit in names:
            if unit == deploy.ACCEPTANCE_UNIT:
                continue
            state = units.setdefault(unit, dict(active=False, enabled=False))
            if action in ('stop', 'start'):
                state['active'] = action == 'start'
            elif action in ('enable', 'disable'):
                state['enabled'] = action == 'enable'
        return subprocess.CompletedProcess(args, 0, '', '')

    def http(url):
        if url.endswith('/v1/status'):
            return {'loaded': False, 'model': deploy.MODEL}
        assert url.endswith('/v1/models')
        return {'data': [{'id': deploy.OLD_MODEL}] if units[deploy.OLD[0]]['active'] else []}

    def code(url):
        if ':18081/' in url:
            return 200 if units[deploy.OLD[0]]['active'] else 503
        return 401 if units[deploy.OLD[1]]['active'] else 503

    monkeypatch.setattr(deploy, 'run', run)
    monkeypatch.setattr(deploy, 'json_http', http)
    monkeypatch.setattr(deploy, 'status_code', code)
    monkeypatch.setattr(live, 'http_json', lambda base, path: http(base + path))
    monkeypatch.setattr(deploy, 'validator', lambda *args, **kwargs: live.backend_checks())
    monkeypatch.setattr(deploy, 'wait_idle', lambda *args, **kwargs: None)
    monkeypatch.setattr(deploy, 'wait_for', lambda check, *args: check())
    monkeypatch.setattr(deploy, 'input_paths', lambda: [])
    return units


def assert_original_restored(units):
    assert all(units[unit] == {'active': True, 'enabled': True} for unit in deploy.OLD)
    assert all(units[unit] == {'active': False, 'enabled': False} for unit in deploy.NEW)
    assert units['unrelated-rag.service'] == {'active': True, 'enabled': True}


def test_failed_loaded_state_restores_original_services_and_does_not_touch_rag(system):
    with pytest.raises(RuntimeError, match='not loaded'):
        deploy.activate()
    assert_original_restored(system)
    saved = json.loads(deploy.CURRENT.read_text())
    assert saved['rolled_back'] is True
    assert saved['needs_recovery'] is False
    assert saved['rollback_validation']['private_model'] == deploy.OLD_MODEL


def test_interrupted_transaction_recovery_restores_original_enablement(system):
    old = {unit: dict(active=True, enabled=True) for unit in deploy.OLD}
    for unit in deploy.OLD:
        system[unit].update(active=False, enabled=False)
    for unit in deploy.NEW:
        system[unit].update(active=True, enabled=True)
    deploy.save(deploy.CURRENT, dict(old=old, needs_recovery=True, rolled_back=False, completed=False))
    deploy.recover()
    assert_original_restored(system)
    assert json.loads(deploy.CURRENT.read_text())['needs_recovery'] is False


def test_recovery_does_not_undo_a_completed_migration(system):
    for unit in deploy.OLD:
        system[unit].update(active=False, enabled=False)
    for unit in deploy.NEW:
        system[unit].update(active=True, enabled=True)
    before = json.loads(json.dumps(system))
    deploy.save(deploy.CURRENT, dict(needs_recovery=False, completed=True, rolled_back=False))
    deploy.recover()
    assert system == before


def test_changed_runtime_inventory_refuses_activation_before_stopping_services(system, monkeypatch, tmp_path):
    before = json.loads(json.dumps(system))
    monkeypatch.setattr(deploy, 'input_paths', lambda: [tmp_path / 'unqualified-module.py'])
    with pytest.raises(RuntimeError, match='Runtime inventory changed'):
        deploy.activate()
    assert system == before


def test_startup_requires_full_expert_residency_even_when_loaded(endpoint, monkeypatch):
    base, state = endpoint
    monkeypatch.setattr(live, 'PRIVATE', base)
    engine = dict(expert_slots=10240, experts=10240, kv='int8', kv_resident=262144,
                  arena_mib=0, batch_slots=4, batch_groups=1, drafting='dflash2')
    state['responses'] = {'/v1/status': json.dumps(live.HEALTH).encode(),
                          '/metrics': json.dumps({'engine': engine}).encode()}
    result = live.backend_checks()
    assert result['slots'] == 4
    assert result['effective_engine']['expert_slots'] == 10240
    engine['expert_slots'] = 9979
    state['responses']['/metrics'] = json.dumps({'engine': engine}).encode()
    with pytest.raises(RuntimeError, match='residency'):
        live.backend_checks()


@pytest.mark.parametrize('resident', [0, 32768, 65536])
def test_startup_rejects_wrong_kv_residency_even_when_loaded(endpoint, monkeypatch, resident):
    base, state = endpoint
    monkeypatch.setattr(live, 'PRIVATE', base)
    engine = dict(expert_slots=10240, experts=10240, kv='int8', kv_resident=resident,
                  arena_mib=0, batch_slots=4, batch_groups=1, drafting='dflash2')
    state['responses'] = {'/v1/status': json.dumps(live.HEALTH).encode(),
                          '/metrics': json.dumps({'engine': engine}).encode()}
    with pytest.raises(RuntimeError, match='residency'):
        live.backend_checks()


@pytest.mark.parametrize(('target', 'followup'), [(128, 256), (515000, 0), (524000, 512)])
def test_acceptance_rejects_invalid_or_overfull_context_before_dispatch(target, followup):
    with pytest.raises(ValueError, match='524288'):
        live.full_acceptance(target_tokens=target, followup_tokens=followup)


@pytest.mark.parametrize('state', ['backend', 'gateway', 'legacy_active', 'legacy_enabled'])
def test_hardware_update_refuses_live_or_boot_conflicting_stack(monkeypatch, state):
    running = {'backend': deploy.NEW[0], 'gateway': deploy.NEW[1], 'legacy_active': deploy.OLD[0]}
    monkeypatch.setattr(deploy, 'active', lambda unit: unit == running.get(state))
    monkeypatch.setattr(deploy, 'enabled', lambda unit: state == 'legacy_enabled' and unit == deploy.OLD[0])
    monkeypatch.setattr(deploy, 'run', lambda *args, **kwargs: pytest.fail('Refusal must not alter services'))
    with pytest.raises(RuntimeError, match='requires stopped'):
        deploy.update_stopped()


@pytest.mark.parametrize(('temperature', 'unsafe'), [(80, False), (84, False), (87, False), (88, True)])
def test_acceptance_respects_a5000_target_and_stops_below_operating_maximum(temperature, unsafe):
    row = dict(gpus=[dict(temperature_c=temperature), dict(temperature_c=40)],
               cpu_temperature_c=70, mem_available=128 * 2**30,
               process_tree_swap=0, process_tree_pss=32 * 2**30)
    assert live.unsafe_sample(row) is unsafe


@pytest.mark.parametrize(('field', 'value'), [('cpu_temperature_c', 85),
                                           ('mem_available', 63 * 2**30),
                                           ('process_tree_swap', 1)])
def test_acceptance_retains_cpu_memory_and_swap_safety_limits(field, value):
    row = dict(gpus=[dict(temperature_c=40), dict(temperature_c=40)],
               cpu_temperature_c=70, mem_available=128 * 2**30,
               process_tree_swap=0, process_tree_pss=32 * 2**30)
    row[field] = value
    assert live.unsafe_sample(row) is True


@pytest.fixture
def actual_exporter_body(monkeypatch):
    native = '\n'.join((
        'llamacpp:prompt_tokens_total 2060000',
        'llamacpp:prompt_tokens_cached_total 2061000',
        'llamacpp:tokens_predicted_total 33792',
        'llamacpp:requests_processing 0',
        'strata:requests_total 10',
    ))
    backend = dict(url='http://fixture/metrics/prometheus', model=live.MODEL,
                   gpus=['0', '1'], runtime='strata', metrics_format='strata',
                   cached_input_mode='observed')
    monkeypatch.setattr(exporter, 'read_nvidia_gpus', lambda: [])
    monkeypatch.setattr(exporter, 'fetch_metrics', lambda url: native)
    monkeypatch.setattr(exporter, 'read_cpu_profiler', lambda url: None)
    monkeypatch.setattr(exporter, 'read_proc_stat_cpu', lambda: None)
    state = exporter.MetricsState({'qwen4_strata': backend}, CostAccounting.disabled(),
                                 gateway_metrics_url='')
    return state.get()


def test_public_acceptance_accepts_actual_exporter_readiness_without_runtime_label(
        endpoint, actual_exporter_body):
    base, state = endpoint
    state['body'] = actual_exporter_body.encode()
    observed = live.metrics_checks(2060000, url=base)
    assert observed['ai_backend_up'] == observed['ai_model_up'] == 1
    assert observed['ai_model_cached_prompt_tokens_total'] == 2061000
    assert observed['ai_model_prompt_tokens_total'] == 2060000


@pytest.mark.parametrize('failure', ['wrong_model', 'wrong_backend', 'missing_gpu',
                                    'gpu_down', 'wrong_runtime', 'insufficient_cache'])
def test_public_acceptance_does_not_accept_unrelated_or_incomplete_exporter_health(
        endpoint, actual_exporter_body, monkeypatch, failure):
    base, state = endpoint
    lines = actual_exporter_body.splitlines()
    if failure == 'wrong_model':
        lines = [line.replace(live.MODEL, 'another-model') for line in lines]
    elif failure == 'wrong_backend':
        lines = [line.replace('backend=\"qwen4_strata\"', 'backend=\"legacy\"') for line in lines]
    elif failure == 'missing_gpu':
        lines = [line for line in lines if not (line.startswith('ai_model_up{') and 'gpu=\"1\"' in line)]
    elif failure == 'gpu_down':
        lines = [line.rsplit(' ', 1)[0] + ' 0' if line.startswith('ai_model_up{') and 'gpu=\"1\"' in line
                 else line for line in lines]
    elif failure == 'wrong_runtime':
        lines = [line.replace('runtime=\"strata\"', 'runtime=\"vllm\"') for line in lines]
    state['body'] = '\n'.join(lines).encode()
    clock = iter((0, 16))
    monkeypatch.setattr(live, 'time', SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(RuntimeError, match='exporter readiness/cache accounting failed'):
        live.metrics_checks(3000000 if failure == 'insufficient_cache' else 2060000, url=base)


def test_failed_acceptance_surfaces_child_error_and_saves_private_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, 'STATE', tmp_path)
    monkeypatch.setattr(deploy, 'run', lambda *args, **kwargs: subprocess.CompletedProcess(
        args, 1, 'probe progress', 'RuntimeError: retained prefix was lost'))
    with pytest.raises(RuntimeError, match='retained prefix was lost'):
        deploy.validator('full')
    reports = list(tmp_path.glob('qwen4-strata-full-probe-failure-*.json'))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report['returncode'] == 1 and report['stdout'] == 'probe progress'
    assert report['stderr'] == 'RuntimeError: retained prefix was lost'
    assert reports[0].stat().st_mode & 0o077 == 0
