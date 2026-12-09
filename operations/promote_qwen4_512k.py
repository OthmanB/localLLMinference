#!/usr/bin/env python3
"""Install the dual-A5000 Qwen4 RAM-KV profile; retain the historical vLLM cutover."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

APPROVED_ROOT = Path('/home/michel/LLMs-tests/localLLMinference')
ROOT = APPROVED_ROOT
BENCH = Path('/home/michel/LLMs-tests/rtx5090-qwen4-bench')
PYTHON = BENCH / 'production-venv/bin/python'
ENV = Path('/etc/ai-server')
UNITS = Path('/etc/systemd/system')
STATE = Path('/var/lib/ai-server')
STAGED = STATE / 'qwen4-strata-staged.json'
CURRENT = STATE / 'qwen4-strata-activation.json'
CONTROL = STATE / 'qwen4-strata-control.py'
RECOVERY_UNIT = 'ai-qwen4-strata-recovery.service'
FAN_UNIT = 'nvidia-a5000-fan-control.service'
LOCK = Path('/run/lock/ai-qwen4-strata-cutover.lock')
MODEL = 'qwen4-35b-a3b-q4-strata-native'
OLD_MODEL = 'qwen3.8-27b-q4-gpukv-native'
OLD = tuple('ai-qwen3.8-vllm-tp2' + s + '.service' for s in ('', '-gateway', '-metrics', '-monitor@0', '-monitor@1'))
NEW = tuple('ai-qwen4-strata' + s + '.service' for s in ('', '-gateway', '-metrics', '-monitor@0', '-monitor@1'))
TEMPLATES = ('ai-qwen4-strata.service', 'ai-qwen4-strata-gateway.service',
             'ai-qwen4-strata-metrics.service', 'ai-qwen4-strata-monitor@.service',
             RECOVERY_UNIT, FAN_UNIT)
VALIDATOR = ROOT / 'tools/qwen4_strata_live_validation.py'
ACCEPTANCE_UNIT = 'ai-qwen4-strata-acceptance.service'
TRANSACTION_UNIT = 'ai-qwen4-strata-migration'
DRAIN_ROOT = Path('/run/systemd/system')


def run(*args: str, check: bool = True, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(list(map(str, args)), check=check, capture_output=True,
                          text=True, timeout=timeout)


def log(message: str) -> None:
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), message, flush=True)


def atomic_write(path: Path, content: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save(path: Path, data: dict) -> None:
    atomic_write(path, json.dumps(data, indent=2) + '\n')


def merge_env(original: str, template: str) -> str:
    """Replace public keys only; preserve credentials and unrelated lines verbatim."""
    updates = dict(line.split('=', 1) for line in template.splitlines()
                   if '=' in line and not line.lstrip().startswith('#'))
    retained = ''.join(line for line in original.splitlines(keepends=True)
                       if line.split('=', 1)[0] not in updates)
    if retained and not retained.endswith('\n'):
        retained += '\n'
    return retained + ''.join(key + '=' + value + '\n' for key, value in updates.items())


def active(unit: str) -> bool:
    return run('systemctl', 'is-active', '--quiet', unit, check=False).returncode == 0


def enabled(unit: str) -> bool:
    return run('systemctl', 'is-enabled', '--quiet', unit, check=False).returncode == 0


def json_http(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def status_code(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def verify_old() -> None:
    if not active(OLD[0]) or not active(OLD[1]):
        raise RuntimeError('Original backend/gateway is not active')
    if status_code('http://127.0.0.1:18081/health') != 200:
        raise RuntimeError('Original backend health failed')
    models = json_http('http://127.0.0.1:18081/v1/models')['data']
    if not any(row['id'] == OLD_MODEL for row in models):
        raise RuntimeError('Original backend model identity differs')
    if status_code('http://127.0.0.1:8080/v1/models') != 401:
        raise RuntimeError('Original public authentication policy differs; refusing migration')


def wait_for(check, seconds: float, description: str) -> None:
    until = time.monotonic() + seconds
    last_error = None
    while True:
        try:
            check()
            return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            last_error = type(error).__name__
        if time.monotonic() >= until:
            raise RuntimeError(f'Timed out waiting for {description} ({last_error})')
        time.sleep(1)


def input_paths() -> list[Path]:
    cfg = json.loads((ROOT / 'operations/config/ai-qwen4-strata.json').read_text())
    expected = {'--max-context': '524288', '--prefill': '1024', '--kv': 'int8',
                '--kv-resident': '262144', '--expert-cache': '10240', '--batch-groups': '1'}
    if (cfg.get('gpu') != [0, 1] or cfg.get('layer_split') != '20'
            or cfg.get('parallel') != 4 or cfg.get('fit_max_tokens') is not False
            or cfg.get('model_name') != MODEL or cfg.get('strict_model') is not True
            or any(flag not in cfg['args'] or cfg['args'][cfg['args'].index(flag) + 1] != value
                   for flag, value in expected.items())):
        raise RuntimeError('Production config differs from the four-slot 512K INT8 RAM-KV profile')
    # The old 5090 all-GPU benchmark does not qualify this hardware/profile.
    # Actual public full-context acceptance is required after activation.
    paths = [ROOT / 'operations/promote_qwen4_512k.py', VALIDATOR, BENCH / 'models/manifest.json',
             ROOT / 'tools/qwen4_strata_capacity_benchmark.py',
             ROOT / 'tools/qwen_gpu_monitor.py', ROOT / 'tools/ai_metrics_exporter.py',
             ROOT / 'tools/nvidia_fan_control.py',
             ROOT / 'tools/ai_cost_accounting.py', ROOT / 'tools/ai_cpu_power_profiler.py',
             ROOT / 'operations/deploy-qwen4-strata-cutover.sh']
    for flag in ('--native', '--native-dense-gguf', '--ple-gguf', '--expert-profile', '--draft-model'):
        asset = Path(cfg['args'][cfg['args'].index(flag) + 1])
        if not asset.is_file() or asset.stat().st_size == 0:
            raise RuntimeError(f'Required nonempty model asset is missing: {asset}')
        paths.append(asset)
    for directory in (Path(cfg['args'][cfg['args'].index('--pack') + 1]),
                      Path(cfg['tokenizer']), Path(cfg['exe']).parent.parent,
                      PYTHON.parent.parent, ROOT / 'lan-inference-gateway/src'):
        if not directory.is_dir():
            raise RuntimeError(f'Required runtime directory is missing: {directory}')
        paths.extend(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                     and p.suffix != '.pyc' and '.pytest_cache' not in p.parts)
    paths.extend(p for p in (Path(cfg['cwd']) / 'terminal').rglob('*')
                 if p.is_file() and p.suffix in ('.py', '.json', '.jinja', '.txt'))
    paths.extend(ROOT / 'operations/systemd' / name for name in TEMPLATES)
    paths.extend(ROOT / 'operations/config' / name for name in
                 ('ai-qwen4-strata.json', 'ai-qwen4-strata-gateway.env',
                  'ai-qwen4-strata-metrics.env', 'ai-qwen4-strata-requirements.lock'))
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f'Required input is missing: {path}')
    if not os.access(PYTHON, os.X_OK) or not os.access(cfg['exe'], os.X_OK):
        raise RuntimeError('Qualified Python or Strata executable is not executable')
    return sorted({p.resolve() for p in paths})


def identity(path: Path) -> dict:
    info = path.stat()
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def seal(paths: list[Path]) -> dict:
    records = {}
    for path in paths:
        before = identity(path)
        with path.open('rb') as handle:
            checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
        if identity(path) != before:
            raise RuntimeError(f'Input changed while sealing: {path}')
        records[str(path)] = dict(before, sha256=checksum)
    return records


def verify_seal(records: dict) -> None:
    for name, record in records.items():
        path = Path(name)
        if identity(path) != {key: value for key, value in record.items() if key != 'sha256'}:
            raise RuntimeError(f'Staged input changed; stage again before activation: {path}')
        if record['size'] <= 32 * 2**20:
            with path.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != record['sha256']:
                    raise RuntimeError(f'Staged input hash changed: {path}')


def validator(mode: str, *, model: str = MODEL, timeout: int = 60) -> dict:
    unit = ACCEPTANCE_UNIT if mode == 'full' else f'ai-qwen4-strata-check-{os.getpid()}'
    result = run('systemd-run', '--quiet', '--wait', '--pipe', '--collect', f'--unit={unit}',
                 '--property=User=michel', '--property=Group=michel',
                 '--property=UMask=0077', f'--property=RuntimeMaxSec={timeout}',
                 f'--property=WorkingDirectory={ROOT}',
                 f'--property=Environment=PYTHONPATH={ROOT}/lan-inference-gateway/src',
                 f'--property=EnvironmentFile={ENV}/ai-qwen4-strata-gateway.env',
                 f'--property=EnvironmentFile={ENV}/ai-qwen4-strata-gateway-key.env',
                 f'--property=LoadCredential=run-config:{ENV}/ai-qwen4-strata.json',
                 f'--property=EnvironmentFile={ENV}/ai-qwen4-strata-metrics.env',
                 str(PYTHON), str(VALIDATOR), '--mode', mode, '--model', model,
                 timeout=timeout + 30, check=False)
    if result.returncode:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        report = STATE / f'qwen4-strata-{mode}-probe-failure-{stamp}.json'
        save(report, dict(mode=mode, returncode=result.returncode,
                          stdout=result.stdout, stderr=result.stderr))
        detail = result.stderr.strip() or result.stdout.strip() or 'No probe output'
        raise RuntimeError(f'{mode} probe failed (exit {result.returncode}); details: {report}\n{detail}')
    return json.loads(result.stdout)


def stage() -> None:
    if any(active(unit) or enabled(unit) for unit in NEW):
        raise RuntimeError('Refusing to overwrite an active/enabled candidate')
    verify_old()
    paths = input_paths()
    inputs = [str(path) for path in paths]
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    ENV.mkdir(mode=0o750, parents=True, exist_ok=True)
    for name in TEMPLATES:
        atomic_write(UNITS / name, (ROOT / 'operations/systemd' / name).read_text(), 0o644)
    atomic_write(ENV / 'ai-qwen4-strata.json', (ROOT / 'operations/config/ai-qwen4-strata.json').read_text())
    for suffix in ('gateway', 'metrics'):
        original = ENV / f'ai-qwen3.8-vllm-tp2-{suffix}.env'
        target = ENV / f'ai-qwen4-strata-{suffix}.env'
        template = ROOT / f'operations/config/ai-qwen4-strata-{suffix}.env'
        atomic_write(target, merge_env(original.read_text(), template.read_text()))
        paths.extend((original, target))
    source_key = ENV / 'ai-qwen3.8-vllm-tp2-gateway-key.env'
    target_key = ENV / 'ai-qwen4-strata-gateway-key.env'
    atomic_write(target_key, source_key.read_text())
    paths.extend((source_key, target_key, ENV / 'ai-qwen4-strata.json'))
    paths.extend(UNITS / name for name in TEMPLATES)
    atomic_write(CONTROL, (ROOT / 'operations/promote_qwen4_512k.py').read_text())
    paths.append(CONTROL)
    run('systemctl', 'daemon-reload')
    run('systemd-analyze', 'verify', *NEW, RECOVERY_UNIT, FAN_UNIT)
    validation = validator('configuration')
    log('Sealing the prepared runtime and model files once; no model copy or service restart.')
    records = seal(sorted(set(paths)))
    save(STAGED, dict(model=MODEL, prepared_at=datetime.now(timezone.utc).isoformat(),
                      files=records, inputs=inputs, configuration=validation))
    verify_old()
    log(f'Staged {MODEL}: four 524288-token slots; original vLLM remains running. Nothing enabled.')


def update_stopped() -> None:
    """Replace an installed, stopped Qwen4 profile without reviving the old stack."""
    if (any(active(unit) for unit in NEW[:2])
            or any(active(unit) or enabled(unit) for unit in OLD)):
        raise RuntimeError('Hardware update requires stopped Qwen4 backend/gateway and disabled, stopped legacy units')
    private = [ENV / name for name in ('ai-qwen4-strata.json', 'ai-qwen4-strata-gateway.env',
               'ai-qwen4-strata-gateway-key.env', 'ai-qwen4-strata-metrics.env')]
    if not all(path.is_file() for path in private):
        raise RuntimeError('Existing private Qwen4 configuration and credentials are required')
    input_paths()
    backup = STATE / ('qwen4-a5000-backup-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(mode=0o700, parents=True)
    for path in [*private, *(UNITS / name for name in TEMPLATES), CONTROL, STAGED, CURRENT]:
        if path.is_file():
            shutil.copy2(path, backup / path.name)
    save(backup / 'unit-states.json', {unit: dict(active=active(unit), enabled=enabled(unit))
                                      for unit in (*NEW, RECOVERY_UNIT, FAN_UNIT, 'nvidia-qwen3.8-gpu-policy.service')})
    run('systemctl', 'stop', NEW[2], NEW[3], NEW[4], timeout=120)
    for name in TEMPLATES:
        atomic_write(UNITS / name, (ROOT / 'operations/systemd' / name).read_text(), 0o644)
    atomic_write(ENV / 'ai-qwen4-strata.json', (ROOT / 'operations/config/ai-qwen4-strata.json').read_text())
    for suffix in ('gateway', 'metrics'):
        target = ENV / f'ai-qwen4-strata-{suffix}.env'
        template = ROOT / f'operations/config/ai-qwen4-strata-{suffix}.env'
        atomic_write(target, merge_env(target.read_text(), template.read_text()))
    atomic_write(CONTROL, (ROOT / 'operations/promote_qwen4_512k.py').read_text())
    run('systemctl', 'disable', '--now', 'nvidia-qwen3.8-gpu-policy.service', RECOVERY_UNIT)
    run('systemctl', 'stop', 'nvidia-qwen3.8-gpu0-policy.service')
    run('systemctl', 'reset-failed', 'nvidia-qwen3.8-gpu-policy.service', NEW[0], check=False)
    run('systemctl', 'daemon-reload')
    run('systemd-analyze', 'verify', *NEW, RECOVERY_UNIT, FAN_UNIT)
    validation = validator('configuration')
    run('systemctl', 'enable', '--now', FAN_UNIT)
    save(STATE / 'qwen4-strata-hardware-update.json',
         dict(profile='a5000-qwen4-strata-4x512k-ramkv', backup=str(backup),
              prepared_at=datetime.now(timezone.utc).isoformat(), configuration=validation))
    log(f'Installed four 524288-token RAM-KV slots; backend remains stopped. Private backup: {backup}')


def private_ready() -> None:
    validator('backend')
    listeners = run('ss', '-H', '-ltn', 'sport = :18081').stdout.splitlines()
    if not listeners or any(row.split()[3] != '127.0.0.1:18081' for row in listeners):
        raise RuntimeError('Private backend listener is not loopback-only')


def wait_idle(model: str) -> None:
    until, idle = time.monotonic() + 1800, 0
    while time.monotonic() < until:
        observation = validator('idle', model=model, timeout=15)
        idle = idle + 1 if observation['running'] == 0 and observation['waiting'] == 0 else 0
        if idle == 3:
            return
        time.sleep(1)
    raise RuntimeError('Backend did not become idle within the maintenance budget')


def drain_gateway(unit: str) -> None:
    # Bound the small arrival race after idle detection without the old 15s kill deadline.
    override = DRAIN_ROOT / (unit + '.d') / '90-qwen4-migration-drain.conf'
    atomic_write(override, '[Service]\nTimeoutStopSec=1800\n', 0o644)
    run('systemctl', 'daemon-reload')
    try:
        run('systemctl', 'stop', unit, timeout=1810)
    finally:
        override.unlink(missing_ok=True)
        run('systemctl', 'daemon-reload')


def remove_drain_overrides() -> None:
    changed = False
    for unit in (OLD[1], NEW[1]):
        path = DRAIN_ROOT / (unit + '.d') / '90-qwen4-migration-drain.conf'
        if path.exists():
            path.unlink()
            changed = True
    if changed:
        run('systemctl', 'daemon-reload')


def restore(snapshot: dict) -> None:
    """Restore owned unit states only; never kill foreign GPU processes or alter power caps."""
    snapshot['needs_recovery'] = True
    save(CURRENT, snapshot)
    run('systemctl', 'stop', ACCEPTANCE_UNIT, check=False)
    for unit in (NEW[1], NEW[3], NEW[4], NEW[2], NEW[0]):
        run('systemctl', 'stop', unit, timeout=120)
        run('systemctl', 'disable', unit)
    remove_drain_overrides()
    for unit in OLD:
        state = snapshot['old'][unit]
        run('systemctl', 'enable' if state['enabled'] else 'disable', unit)
        if state['active']:
            run('systemctl', 'start', unit, timeout=180)
    wait_for(verify_old, 900, 'restored vLLM and public authentication')
    snapshot.update(needs_recovery=False, rolled_back=True,
                    rollback_validation=dict(private_model=OLD_MODEL, private_health_http=200,
                                             public_unauthenticated_http=401))
    save(CURRENT, snapshot)
    log('Original vLLM services, public authentication enforcement, and boot enablement restored.')


def activate() -> None:
    staged = json.loads(STAGED.read_text())
    verify_seal(staged['files'])
    if sorted(staged['inputs']) != sorted(str(path) for path in input_paths()):
        raise RuntimeError('Runtime inventory changed; stage again before activation')
    if any(active(unit) or enabled(unit) for unit in NEW):
        raise RuntimeError('Candidate already active/enabled; refusing a second activation')
    verify_old()
    snapshot = dict(old={unit:dict(active=active(unit), enabled=enabled(unit)) for unit in OLD},
                    started_at=datetime.now(timezone.utc).isoformat(), needs_recovery=True,
                    completed=False, rolled_back=False)
    if not all(value['active'] and value['enabled'] for value in snapshot['old'].values()):
        raise RuntimeError('Expected five enabled, active legacy units; refusing to change an unexpected deployment')
    save(CURRENT, snapshot)
    run('systemctl', 'enable', RECOVERY_UNIT)
    try:
        log('Waiting for three idle scheduler samples; the public gateway is still serving.')
        wait_idle(OLD_MODEL)
        drain_gateway(OLD[1])
        wait_idle(OLD_MODEL)
        run('systemctl', 'stop', OLD[3], OLD[4], OLD[2], OLD[0], timeout=180)
        memory = run('nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits').stdout
        if len(memory.splitlines()) != 2 or min(map(float, memory.splitlines())) < 22000:
            raise RuntimeError('Less than 22000 MiB free on either GPU after draining vLLM; refusing to disturb other GPU users')
        run('systemctl', 'start', NEW[0], timeout=360)
        wait_for(private_ready, 300, 'loaded Strata, full GPU experts, streamed INT8 KV and loopback listener')
        run('systemctl', 'start', NEW[1], NEW[2], NEW[3], NEW[4], timeout=180)
        wait_for(lambda: validator('public'), 60, 'authenticated public readiness/model listing')
        log('Validating four near-full contexts through the authenticated gateway, including retained-prefix continuations.')
        snapshot['acceptance'] = validator('full', timeout=2400)
        for unit in OLD:
            run('systemctl', 'disable', unit)
        for unit in NEW:
            run('systemctl', 'enable', unit)
        run('systemctl', 'enable', FAN_UNIT)
        snapshot.update(needs_recovery=False, completed=True)
        save(CURRENT, snapshot)
        log(f'Migration accepted: {MODEL}, four independent 524288-token slots. Old assets retained for rollback.')
    finally:
        if snapshot['needs_recovery']:
            restore(snapshot)


def recover(*, explicit: bool = False) -> None:
    if not CURRENT.exists():
        if explicit:
            raise RuntimeError('No migration snapshot exists')
        return
    snapshot = json.loads(CURRENT.read_text())
    if snapshot['needs_recovery']:
        restore(snapshot)
    elif explicit and not snapshot['rolled_back']:
        snapshot['needs_recovery'] = True
        save(CURRENT, snapshot)
        wait_idle(MODEL)
        drain_gateway(NEW[1])
        restore(snapshot)


def supervised(mode: str) -> None:
    # Protected recovery code also runs after a killed process or an interrupted boot.
    result = subprocess.run(['systemd-run', '--wait', '--pipe', '--collect',
        f'--unit={TRANSACTION_UNIT}', '--property=RuntimeMaxSec=3600',
        '--property=TimeoutStopSec=1800', '--property=KillMode=control-group',
        f'--property=ExecStopPost=/usr/bin/python3 {CONTROL} --recover',
        '/usr/bin/python3', str(CONTROL), mode], timeout=5500)
    if result.returncode:
        raise SystemExit(result.returncode)


def main() -> None:
    os.environ['PATH'] = '/usr/sbin:/usr/bin:/sbin:/bin'
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='inspect prepared inputs without installation')
    modes.add_argument('--activate', action='store_true', help='supervised, drained cutover with full public acceptance and automatic rollback')
    modes.add_argument('--update-stopped', action='store_true',
                       help='install the RAM-KV profile on the stopped, already-migrated Qwen4 stack')
    modes.add_argument('--rollback', action='store_true', help='supervised restoration of the original vLLM stack')
    modes.add_argument('--activate-supervised', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--rollback-supervised', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--recover', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if Path(__file__).resolve() not in (ROOT / 'operations/promote_qwen4_512k.py', CONTROL):
        parser.error(f'This host-specific migration must run from {APPROVED_ROOT}')
    if args.check:
        paths = input_paths()
        log(f'Prepared inputs present: {len(paths)} files. No installation or service change.')
        return
    if os.geteuid() != 0:
        parser.error('Use sudo for staging, activation, or rollback')
    if args.activate or args.rollback:
        if not CONTROL.is_file() or (args.activate and not STAGED.is_file()):
            parser.error('Stage the prepared deployment before requesting a supervised transition')
        supervised('--activate-supervised' if args.activate else '--rollback-supervised')
        return
    with os.fdopen(os.open(LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        if args.activate_supervised:
            activate()
        elif args.rollback_supervised or args.recover:
            recover(explicit=args.rollback_supervised)
        elif args.update_stopped:
            update_stopped()
        else:
            stage()


if __name__ == '__main__':
    main()
