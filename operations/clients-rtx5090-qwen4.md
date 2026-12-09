# Monstera Qwen4 clients: OpenCode and Oh My Pi

These instructions target **Monstera, now using two RTX A5000s**, with the
[Qwen4 Strata RAM-KV profile](qwen4-strata-4x512k-migration.md). The GPU replacement
does not change its API, model ID, or four 512K windows, nor the separate RTX
3090 machine's port-8088 providers in [clients.md](clients.md).

## Endpoint, credentials, and capacity

| Setting | Monstera value |
|---|---|
| Remote/Tailscale API base | `http://100.114.27.79:8080/v1` |
| Same-machine API base | `http://127.0.0.1:8080/v1` |
| LAN API base | `http://<MONSTERA_LAN_IP>:8080/v1` |
| Wire model ID | `qwen4-35b-a3b-q4-strata-native` |
| Context | **524288 tokens per request**, including prompt, tools/history, and output |
| Example output budget | 8192 tokens, reserved within that context |
| Server concurrency | **Four active requests total**, shared by all clients and subagents |
| Transport | OpenAI **Chat Completions** / SSE, text and function tools |

The existing Monstera API key is unchanged. Do not use the other machine's key,
port 8088, GPU2 model names, or private backend port 18081. The old
`qwen3.8-27b-q4-gpukv-native` ID is retired on Monstera, not aliased to Qwen4.
Keep the RTX 3090 provider intact and add a distinct `monstera-qwen4` provider.

Load the key from your secret manager, or enter it without shell history:

```bash
read -r -s -p 'Monstera gateway token: ' AI_SERVER_API_KEY
printf '\n'
export AI_SERVER_API_KEY
export AI_SERVER_BASE_URL=http://100.114.27.79:8080/v1
curl --fail --silent --show-error \
  -H "Authorization: Bearer $AI_SERVER_API_KEY" "$AI_SERVER_BASE_URL/models"
```

The authenticated list must contain the Qwen4 wire ID above. Without a valid
key, `/v1/models` and `/readyz` return 401. Never put the literal token in a
committed config, command argument, or screenshot. These examples refer to the
environment variable instead. `AI_SERVER_BASE_URL` is for this connectivity
check; each harness below has its own explicit base URL.

Four windows are **not** a 2097152-token context for one request. Start with
one main agent and at most three simultaneous worker calls across the host.
Additional requests enter the bounded gateway queue; they do not create more
GPU slots. Full histories and output must fit together. Leave compaction
headroom: client token estimates need not exactly match the server tokenizer.
Idle histories can require cold prefill again; there is no extra host-RAM
conversation-parking pool. No replica-affinity header is needed for this single
engine. Do not copy the RTX 3090 GPU2/pool role split.

## OpenCode 2.x

The example uses the **OpenCode 2.x** schema (`providers`, `package`, `settings`),
verified with the installed **2.2.5** CLI. It is not the older
`provider` / `npm` / `options` schema in the RTX 3090 examples. Check
`opencode --version` before editing an older installation.

Merge this into `~/.config/opencode/opencode.json` (or `opencode.jsonc`), or
into a project's corresponding file. Do not overwrite unrelated providers,
agents, permissions, or credentials. A project's model selection or an already
selected session model can override your global default.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "monstera-qwen4/qwen4-35b-a3b-q4-strata-native",
  "providers": {
    "monstera-qwen4": {
      "name": "Monstera RTX 5090 Qwen4",
      "env": ["AI_SERVER_API_KEY"],
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://100.114.27.79:8080/v1",
        "headerTimeout": 1800000,
        "chunkTimeout": 1800000
      },
      "models": {
        "qwen4-35b-a3b-q4-strata-native": {
          "name": "Qwen4 35B A3B IQ4_XS Strata, 512K",
          "capabilities": {
            "input": ["text"],
            "output": ["text"],
            "tools": true,
            "reasoning": {
              "supported": true,
              "toggle": true,
              "effort": ["low", "high", "xhigh"]
            }
          },
          "limit": {"context": 524288, "input": 516096, "output": 8192},
          "compatibility": {"reasoningField": "reasoning_content"},
          "body": {"reasoning_effort": "none"},
          "variants": [
            {"id": "none", "body": {"reasoning_effort": "none"}},
            {"id": "low", "body": {"reasoning_effort": "low"}},
            {"id": "high", "body": {"reasoning_effort": "high"}},
            {"id": "xhigh", "body": {"reasoning_effort": "xhigh"}}
          ]
        }
      }
    }
  }
}
```

Export `AI_SERVER_API_KEY` in the environment that starts OpenCode. If you use
its persistent background server, make the key available to that server too;
exporting it only in a later client shell does not configure an existing server.
`--standalone` uses a private server for a self-contained connectivity check:

```bash
opencode debug config --standalone
opencode models --standalone
opencode run --standalone \
  --model monstera-qwen4/qwen4-35b-a3b-q4-strata-native#none \
  'Reply with one short greeting. Do not call tools.'
```

`debug config` is for private inspection; do not publish its output if other
providers contain credentials. For normal interactive work run `opencode`,
then select the Monstera provider/model in `/models`. Switch existing sessions
explicitly. Update model references on any separately configured OpenCode
agents; changing the root default does not replace their explicit models.

The header/chunk budgets allow cold prefill and gateway queuing. They are not
speed claims. The default body selects the measured **non-thinking** mode;
`#high` and `#xhigh` opt into reasoning and do not inherit the measured decode
rates. Use Chat Completions, not an OpenAI Responses/Codex package: the public
gateway does not proxy those transports.

## Oh My Pi (OMP)

The example follows **OMP 19.4.5** custom-provider and compatibility settings.
Merge the provider into `~/.omp/agent/models.yml` (or its existing `.yaml`
sibling). For a named profile, use
`~/.omp/profiles/<profile>/agent/models.yml` instead. `PI_CODING_AGENT_DIR` can
relocate the default profile's agent directory. Provider definitions belong
in `models.yml`, not a `config.yml` settings overlay.

```yaml
providers:
  monstera-qwen4:
    baseUrl: http://100.114.27.79:8080/v1
    api: openai-completions
    apiKey: AI_SERVER_API_KEY
    models:
      - id: qwen4-35b-a3b-q4-strata-native
        name: Qwen4 35B A3B IQ4_XS Strata, 512K
        reasoning: true
        thinking:
          mode: effort
          efforts: [low, high, xhigh]
          defaultLevel: high
        input: [text]
        contextWindow: 524288
        maxTokens: 8192
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: true
          thinkingFormat: openai
          reasoningDisableMode: none-effort
          maxTokensField: max_tokens
          streamFirstEventTimeoutMs: 1800000
          streamIdleTimeoutMs: 1800000
```

`apiKey: AI_SERVER_API_KEY` resolves the exported environment variable, not a
literal API key. The explicit reasoning dialect prevents endpoint guessing or
thinking-control probes. Do **not** call the backend `type: vllm`: Strata's
OpenAI reasoning control here is top-level `reasoning_effort`, and vLLM's
chat-template knobs are a different contract.

Merge role assignments into the same profile's `config.yml`, or into a project's
`.omp/config.yml` when only that project should switch. Project roles override
global roles. These eight entries assign work; they do not reserve eight slots:

```yaml
modelRoles:
  default: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  plan: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  slow: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  task: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  smol: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  tiny: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  commit: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
  advisor: monstera-qwen4/qwen4-35b-a3b-q4-strata-native:off
providers:
  maxInFlightRequests:
    monstera-qwen4: 4
```

This OMP limit is shared by local processes using the same configuration root,
not by OpenCode or clients on other hosts. The gateway enforces server-wide
capacity. Keep unrelated roles/providers; this text-only chat endpoint is not an
image, speech, embedding, native-judge, or web-search service.

Validate and select the model without changing another profile:

```bash
omp models find qwen4-35b-a3b-q4-strata-native --json
omp config get modelRoles --json
omp --model monstera-qwen4/qwen4-35b-a3b-q4-strata-native \
  --thinking off --offline --no-tools --no-session --no-title \
  --max-time 60s -p 'Reply with one short greeting.'
```

Use the same `--profile <profile>` on those commands for a named profile. For
normal work, omit print/no-tools/no-session options. `--thinking off` sends
`reasoning_effort: none`; `--thinking high` opts into reasoning. A model selected
in an existing session is not changed merely by editing a default role.

## Remove stale RTX 5090 selections, not RTX 3090 providers

Inspect filenames containing the retired Monstera ID without dumping secrets:

```bash
rg -l --fixed-strings 'qwen3.8-27b-q4-gpukv-native' \
  ~/.config/opencode ~/.omp/agent .omp .opencode opencode.json opencode.jsonc
```

Missing optional paths can be ignored. Include the relevant named-profile
agent directory when used. Review old OpenCode agent defaults, OMP
`modelRoles`, `task.agentModelOverrides`, `retry.fallbackChains`, project overrides,
and wrapper launch flags. Replace only Monstera selections with the new
provider/model. Do not delete valid RTX 3090 Flash/llamAmpere entries or change
that machine's URL/key. Resuming a chat can retain its previous model; use its
model picker to switch.

## Compatibility limits and sources

The deployed service accepts text, OpenAI function tools, streaming usage and
non-streaming chat. Activation checked the public tool-call protocol; it did
not establish coding-task quality. JSON-schema output is prompt-and-validate,
not constrained decoding. The backend is text-only even if the upstream model
family has multimodal variants. No client configuration can enlarge its served
window beyond 524288 tokens.

- [OpenCode providers](https://opencode.ai/docs/providers/) and
  [models](https://opencode.ai/docs/models/); [current JSON schema](https://opencode.ai/config.json).
- [OpenCode configuration locations](https://opencode.ai/docs/config/).
- [OMP model/provider configuration](https://github.com/can1357/oh-my-pi/blob/main/docs/models.md),
  [CLI reference](https://github.com/can1357/oh-my-pi/blob/main/docs/cli-reference.md), and
  [settings](https://github.com/can1357/oh-my-pi/blob/main/docs/settings.md).
