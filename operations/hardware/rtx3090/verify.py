#!/usr/bin/env python3
"""Smoke-test the unchanged Qwen4 IDs and exactly three concurrent 524K slots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
from threading import Barrier
import time
from urllib.request import Request, urlopen

POOL = 'qwen4-35b-a3b-iq4xs-524288'
LEGACY = POOL + '-gpu2'
SLOTS = 3
CONTEXT = 524288


def request(url, *, token=None, body=None, timeout=5, session=None):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    if session:
        headers['X-Inference-Session'] = session
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


def wait_loaded(base, seconds):
    deadline = time.monotonic() + seconds
    while True:
        try:
            status = request(base + '/v1/status')
            if status['loaded']:
                break
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise SystemExit('Qwen4 backend readiness timed out')
        time.sleep(1)
    if (status['model'] != LEGACY or status['engine'] != '0.1.79'
            or status['concurrency']['serving'] != SLOTS):
        raise SystemExit('Wrong Qwen4 identity, engine version, or slot count')
    slots = request(base + '/slots')
    if len(slots) != SLOTS or any(slot['n_ctx'] != CONTEXT for slot in slots):
        raise SystemExit('Expected exactly three 524288-token slots')
    models = request(base + '/v1/models')['data']
    if {row['id']: row.get('max_model_len') for row in models} != {LEGACY: CONTEXT, POOL: CONTEXT}:
        raise SystemExit('Direct endpoint lost a legacy model ID or context limit')
    print(f'Direct Qwen4 endpoint ready: {SLOTS} × {CONTEXT} tokens', flush=True)


def gateway_token(path):
    values = {key.strip(): value for line in path.read_text().splitlines()
              if '=' in line and not line.lstrip().startswith('#')
              for key, value in [line.split('=', 1)]}
    name = shlex.split(values.get('LAN_INFERENCE_CLIENT_API_KEY_ENV', '')) or ['LAN_GATEWAY_CLIENT_TOKEN']
    words = shlex.split(values.get(name[0], ''))
    if len(words) != 1:
        raise SystemExit('Gateway bearer token unavailable in environment file')
    return words[0]


def verify_gateway(base, gateway, token):
    def chat(model, prompt, max_tokens, session=None):
        return request(gateway + '/v1/chat/completions', token=token, timeout=30, session=session, body={
            'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens, 'temperature': 0,
            'chat_template_kwargs': {'enable_thinking': False},
        })

    deadline = time.monotonic() + 20
    while True:
        try:
            listing = request(gateway + '/v1/models', token=token)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    if {row['id'] for row in listing['data']} != {LEGACY, POOL}:
        raise SystemExit('Gateway did not preserve both Qwen4 model IDs')
    if request(gateway + '/readyz', token=token)['status'] != 'ready':
        raise SystemExit('Gateway readiness failed')
    reply = chat(LEGACY, 'Reply with exactly READY.', 16)
    if 'READY' not in (reply['choices'][0]['message'].get('content') or ''):
        raise SystemExit('Completion through the legacy explicit model ID failed')

    barrier = Barrier(SLOTS)

    def pooled(index):
        barrier.wait(timeout=5)
        return chat(POOL, f'Set {index}: print every integer from 1 to 1000 in order, separated by commas. '
                    'Do not skip or summarize. Begin with 1.', 384, f'rtx3090-b-acceptance-{index}')

    peak = 0
    with ThreadPoolExecutor(SLOTS) as clients:
        requests = [clients.submit(pooled, index) for index in range(SLOTS)]
        while not all(job.done() for job in requests):
            peak = max(peak, sum(slot['is_processing'] for slot in request(base + '/slots')))
            time.sleep(0.05)
        replies = [job.result() for job in requests]
    if peak != SLOTS or any(result['usage']['completion_tokens'] < 32 for result in replies):
        raise SystemExit(f'Pooled gateway acceptance failed: {peak} simultaneous slots observed')
    print('Authenticated gateway: legacy explicit ID and three simultaneous pooled requests passed', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', default='http://127.0.0.1:8081')
    parser.add_argument('--wait', type=int, default=240)
    parser.add_argument('--gateway', default='http://127.0.0.1:8088')
    parser.add_argument('--gateway-env', type=Path)
    args = parser.parse_args()
    wait_loaded(args.backend, args.wait)
    if args.gateway_env:
        verify_gateway(args.backend, args.gateway, gateway_token(args.gateway_env))


if __name__ == '__main__':
    main()
