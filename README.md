# Local LLM Inference

Deployment templates, an OpenAI-compatible gateway, metrics tooling, benchmark
harnesses, and research notes for self-hosted language-model inference.

This repository intentionally excludes model weights, credentials, local
sessions, virtual environments, generated benchmark runs, and machine-specific
telemetry. Download model files separately and provide credentials through the
environment or an operating-system secret manager.

## Components

- `lan-inference-gateway/`: authenticated, runtime-independent OpenAI-compatible
  gateway with routing and readiness checks.
- `operations/`: systemd templates, installer, monitoring configuration, and
  operational runbooks.
- `tools/`: metrics exporter and benchmark preparation/control utilities.
- `swebench/`: reproducible SWE-bench launcher and configuration files.
- `research/`: benchmark summaries and design notes.

## Recent Research

- [Qwen4-35B-A3B on one RTX 3090](research/qwen4-35b-a3b-single-3090-512k-2026-12-05.md):
  512K capacity and speed measurements, earlier llamAmpere comparisons, and
  the decision to keep Flash-Next while replacing the GPU 2 Qwen3.8 service.
  The experimental Qwen4 deployment is not included in the public installer.

- [Qwen4 on two RTX 5090s](research/qwen4-rtx5090-capacity-and-speed-2026-12-07.md):
  measured three- and four-session 512K–1M capacity, prefill/decode rates,
  host-memory tradeoffs, and serving adjustments for the Strata/DFlash2 fork.

## Hardware Profiles

The original operational templates target the three-GPU RTX 3090 host:

- `atx-dual`: two independent llamAmpere Qwen replicas on physical GPUs 1 and
  2, with Muse on GPU 0 and the authenticated gateway on port 8088.
- `stock-q4-tensor`: manual two-GPU llama.cpp rollback/reference profile.

The RTX 5090 material is maintained separately under
`operations/hardware/rtx5090/`. It is an opt-in standalone llama.cpp reference
profile for physical GPU 0 on the two-RTX 5090 workstation. It is not a value
accepted by `qwen-profile-switch.sh`, does not install the gateway, and must
not be activated concurrently with a service that owns that GPU or port.

The workstation now uses **two RTX A5000s** for Qwen4 IQ4_XS + Strata/DFlash2,
four independent 524288-token windows with INT8 KV streamed from host RAM,
through authenticated port **8080**.
The [deployment runbook](operations/qwen4-strata-4x512k-migration.md) records
the final KV/fan settings, boot service checks, bounded prefill/decode measurements,
and CPU/RAM thermal limitations. Client setup is in the
[OpenCode / OMP guide](operations/clients-rtx5090-qwen4.md).
The older single-card llama.cpp material is a legacy reference, not the active
workstation deployment. The separate RTX 3090 host remains on its own profiles.

The dated plan for consolidating these profiles and evaluating vLLM/SGLang is
`research/qwen3.8-27b-rtx5090-consolidation-and-serving-plan-2026-09-20.md`.

## Gateway Development

```bash
cd lan-inference-gateway
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest
```

## Deployment

Review the files in `operations/config/` and the systemd templates before
installing. The current installer is tailored to a Linux host and requires the
repository path, service user, model path, firewall ranges, and backend profile
to match the target machine.

```bash
sudo env \
  AI_SERVER_LAN_SUBNET=192.0.2.0/24 \
  AI_SERVER_PROMETHEUS_IP=192.0.2.10 \
  /path/to/localLLMinference/operations/install.sh
sudo /usr/local/sbin/ai-qwen-profile-switch atx-dual
```

The reserved documentation network values above are examples only. The full
variable list is in `operations/config/install.env.example`. After installation,
select the active Qwen topology with `ai-qwen-profile-switch`; it starts the
matching services and preserves the existing gateway token.

The installer generates the gateway token outside the repository. Never copy
that token, a Tailscale authentication key, a Grafana password, or a client API
key into this tree.

## Security

Keep the private llama.cpp listener loopback-only and expose only the
authenticated gateway. Do not commit files ignored by the root `.gitignore`,
and review generated logs and benchmark outputs before sharing them elsewhere.
