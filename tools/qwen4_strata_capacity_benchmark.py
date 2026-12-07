#!/usr/bin/env python3
"""Measure an isolated Strata config; never stop or reconfigure production services.

Run with the Strata environment's Python (psutil required). Configs and generated
telemetry belong outside the repository. Context is per slot, not divided by N.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

import psutil


def http_json(base: str, path: str, payload: dict | None = None, timeout: float = 10) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def prompt_for(base: str, target: int, slot: int, nonce: str) -> tuple[str, int]:
    prefix = f"Independent capacity probe {nonce} session {slot}.\n"
    line = "def accumulate(values):\n    total = 0\n    for value in values:\n        total += value\n    return total\n\n"
    suffix = "\nWrite a detailed implementation of a concurrent job scheduler, with extensive Python code and explanations. Continue until the output limit."
    repeats = max(1, target // 30)
    for _ in range(6):
        prompt = prefix + line * repeats + suffix
        n = http_json(base, "/v1/messages/count_tokens", {
            "messages": [{"role": "user", "content": prompt}], "max_tokens": 512,
            "thinking": {"type": "disabled"},
        }, timeout=120)["input_tokens"]
        if abs(n - target) <= 64:
            return prompt, n
        repeats = max(1, round(repeats * target / n))
    raise RuntimeError(f"cannot size prompt: target={target}, counted={n}")


def stream_request(base: str, model: str, prompt: str | list[dict], cap: int, barrier: threading.Barrier,
                   slot: int, timeout: float, *, headers: dict[str, str] | None = None) -> dict:
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    payload = {"model": model, "messages": messages,
               "max_tokens": cap, "temperature": 0, "reasoning_effort": "none",
               "stream": True, "stream_options": {"include_usage": True},
               "cache_prompt": True}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    barrier.wait(timeout=10)
    started = time.monotonic()
    item = {"slot": slot, "started": started, "first_token": None, "last_token": None,
            "content_chunks": 0, "usage": None, "timings": None, "finish_reason": None}
    content = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            for raw in response:
                if time.monotonic() - started > timeout:
                    raise TimeoutError("request wall-time limit exceeded")
                if not raw.startswith(b"data: "):
                    continue
                data = raw[6:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                for choice in obj.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        stamp = time.monotonic()
                        if item["first_token"] is None:
                            item["first_token"] = stamp
                        item["last_token"] = stamp
                        item["content_chunks"] += 1
                        content.append(delta.get("content", ""))
                    if choice.get("finish_reason"):
                        item["finish_reason"] = choice["finish_reason"]
                if obj.get("usage"):
                    item["usage"] = obj["usage"]
                if obj.get("timings"):
                    item["timings"] = obj["timings"]
        if not item["usage"] or item["first_token"] is None or not item["finish_reason"]:
            raise RuntimeError("incomplete response: missing usage, generated content or finish reason")
        item["status"] = "passed"
    except urllib.error.HTTPError as exc:
        item.update(status="error", error=f"HTTP {exc.code}: {exc.read().decode(errors='replace')}")
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        item.update(status="error", error=f"{type(exc).__name__}: {exc}")
    item["finished"] = time.monotonic()
    item["response_text"] = "".join(content)
    if item["first_token"] is not None:
        item["ttft_seconds"] = item["first_token"] - started
    return item


def sample(process: subprocess.Popen, base: str) -> dict:
    row = {"monotonic": time.monotonic(), "mem_available": psutil.virtual_memory().available,
           "swap_used": psutil.swap_memory().used}
    pss = rss = locked = swap = 0
    try:
        parent = psutil.Process(process.pid)
        for p in [parent, *parent.children(recursive=True)]:
            try:
                mem = p.memory_full_info()
                pss += mem.pss
                rss += mem.rss
                swap += mem.swap
                for line in Path(f"/proc/{p.pid}/status").read_text().splitlines():
                    if line.startswith("VmLck:"):
                        locked += int(line.split()[1]) * 1024
            except (psutil.NoSuchProcess, psutil.AccessDenied, FileNotFoundError):
                continue
    except psutil.NoSuchProcess:
        pass
    row.update(process_tree_pss=pss, process_tree_rss=rss, process_tree_swap=swap, process_tree_locked=locked)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    row["gpus"] = [dict(zip(("index", "used_mib", "total_mib", "temperature_c", "power_w", "util_pct"),
                            map(float, line.split(",")))) for line in out.splitlines()]
    row["cpu_temperature_c"] = max((t.current for t in psutil.sensors_temperatures().get("k10temp", [])), default=0)
    try:
        row["engine_metrics"] = http_json(base, "/metrics", timeout=2)
    except (OSError, ValueError):
        pass
    return row


def stop_group(process: subprocess.Popen) -> None:
    # The Python HTTP frontend and its engine must both release their GPU state.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", type=Path, required=True)
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sessions", type=int, required=True)
    ap.add_argument("--target-tokens", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--cold-concurrency", type=int,
                    help="bound in-flight cold requests; cached follow-ups still run all sessions together")
    ap.add_argument("--require-full-experts", action="store_true",
                    help="fail if the runtime silently reduces the requested GPU expert cache")
    ap.add_argument("--cached-followup", action="store_true",
                    help="after cold ingest, decode together from all retained full contexts")
    ap.add_argument("--followup-tokens", type=int, default=2048)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    flags = cfg["args"]
    context = int(flags[flags.index("--max-context") + 1])
    slots = cfg.get("parallel", 1)
    if isinstance(cfg.get("replicas"), list):
        slots = 0
        for replica in cfg["replicas"]:
            options = replica.get("args", [])
            slots += int(options[options.index("--batch") + 1]) if "--batch" in options else cfg.get("parallel", 1)
    cold_concurrency = args.sessions if args.cold_concurrency is None else args.cold_concurrency
    if not 1 <= cold_concurrency <= args.sessions:
        ap.error("--cold-concurrency must be between 1 and --sessions")
    if not 1 <= args.sessions <= slots:
        ap.error("sessions must fit configured parallel slots")
    followup_margin = args.followup_tokens + 128 if args.cached_followup else 0
    if (args.target_tokens < 128 or args.max_tokens < 2 or args.followup_tokens < 2
            or args.target_tokens + args.max_tokens + followup_margin + 512 > context):
        ap.error("prompt, output and optional follow-up need a 512-token context margin")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"config": cfg, "sessions": args.sessions, "target_tokens": args.target_tokens,
              "max_tokens": args.max_tokens, "status": "error",
              "cold_concurrency": cold_concurrency,
              "cached_followup": args.cached_followup, "followup_tokens": args.followup_tokens}
    base = f"http://127.0.0.1:{args.port}"
    process = None
    done = threading.Event()
    samples = []
    safety_errors = []
    sampler = None

    def monitor() -> None:
        while not done.wait(1):
            try:
                row = sample(process, base)
                samples.append(row)
                if (any(g["temperature_c"] >= 80 for g in row["gpus"])
                        or row["cpu_temperature_c"] >= 85 or row["mem_available"] < 64 * 2**30
                        or row["process_tree_swap"] > 0):
                    safety_errors.append("temperature, available-memory or process-swap stop threshold reached")
                    os.killpg(process.pid, signal.SIGTERM)
                    return
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                safety_errors.append(str(exc))
                os.killpg(process.pid, signal.SIGTERM)
                return

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (args.output / "server.log").open("w") as log:
            process = subprocess.Popen([str(args.python), str(args.server), "--engine", "strata", "--config",
                                        str(args.config), "--host", "127.0.0.1", "--port", str(args.port),
                                        "--no-fit-max-tokens", "--max-queue", "4", "--queue-timeout", "600"],
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            sampler = threading.Thread(target=monitor, daemon=True)
            sampler.start()
            deadline = time.monotonic() + 180
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited: {process.returncode}; see server.log")
                try:
                    state = http_json(base, "/v1/status")
                    if state.get("loaded"):
                        break
                except (OSError, ValueError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("startup timeout")
                time.sleep(1)
            result["startup_status"] = state
            serving = state.get("concurrency", {}).get("serving", 1)
            if serving < args.sessions or state.get("context", {}).get("native") != context:
                raise RuntimeError(f"engine reduced slots or context: {state}")
            engine = http_json(base, "/metrics")["engine"]
            result["effective_engine"] = engine
            if args.require_full_experts and engine.get("expert_slots") != engine.get("experts"):
                raise RuntimeError("not all experts are GPU-resident; see effective_engine")
            nonce = str(time.time_ns())
            prompts = [prompt_for(base, args.target_tokens, i, nonce) for i in range(args.sessions)]
            result["counted_prompt_tokens"] = [n for _, n in prompts]
            barrier = threading.Barrier(args.sessions if cold_concurrency == args.sessions else 1)
            with ThreadPoolExecutor(max_workers=cold_concurrency) as workers:
                futures = [workers.submit(stream_request, base, cfg["model_name"], prompt, args.max_tokens,
                                          barrier, i, args.timeout) for i, (prompt, _) in enumerate(prompts)]
                requests = [future.result() for future in futures]
            result["requests"] = requests
            if any(r["status"] != "passed" for r in requests):
                raise RuntimeError("one or more requests failed")
            if safety_errors:
                raise RuntimeError("; ".join(safety_errors))
            for r in requests:
                if abs(r["usage"]["prompt_tokens"] - args.target_tokens) > 256:
                    raise RuntimeError("prompt usage differs from target (template mismatch or truncation)")
                if r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0):
                    raise RuntimeError("cold request reused a cached prefix")
            if args.cached_followup:
                barrier = threading.Barrier(args.sessions)
                with ThreadPoolExecutor(max_workers=args.sessions) as workers:
                    futures = []
                    for i, ((prompt, _), cold) in enumerate(zip(prompts, requests)):
                        messages = [{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": cold["response_text"]},
                                    {"role": "user", "content": "Continue with much more Python code. Do not summarize; elaborate the implementation."}]
                        futures.append(workers.submit(stream_request, base, cfg["model_name"], messages,
                                                      args.followup_tokens, barrier, i, args.timeout))
                    requests = [future.result() for future in futures]
                result["followup_requests"] = requests
                if any(r["status"] != "passed" for r in requests):
                    raise RuntimeError("one or more cached follow-ups failed")
                for r in requests:
                    cached = r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                    if cached < args.target_tokens - 256:
                        raise RuntimeError("full-context follow-up did not retain its independent prefix")
            start = min(r["started"] for r in requests)
            first = min(r["first_token"] for r in requests)
            last = max(r["last_token"] for r in requests)
            n = sum(r["usage"]["completion_tokens"] for r in requests)
            result["aggregate_generation_window_tok_s"] = n / (last - first)
            result["aggregate_end_to_end_tok_s"] = n / (max(r["finished"] for r in requests) - start)
            result["all_decode_intervals_overlap"] = max(r["first_token"] for r in requests) < min(r["last_token"] for r in requests)
            result["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyboardInterrupt) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        done.set()
        if sampler is not None:
            sampler.join(timeout=10)
        if process is not None:
            stop_group(process)
        result["safety_errors"] = safety_errors
        (args.output / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
