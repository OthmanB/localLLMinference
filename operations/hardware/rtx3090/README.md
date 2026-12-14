# Dual RTX 3090 Qwen4 configuration B

Configuration B runs Qwen4-35B-A3B UD-IQ4_XS on two RTX 3090s (200 W caps) using [Strata v0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30), CUDA engine 0.1.79, and the RadixArk Qwen4 DFlash2 Q4_0 selector pack. It uses a 21/19 layer split, three independent 524,288-token slots, YaRN 2×, all 10,240 experts in VRAM, and a fully GPU-resident K8V4 cache. The prefill chunk is 3,840 tokens; direct slot copies avoid staging the live KV through host RAM at admission.

## Measured on two RTX 3090s

| Same quick workload | A | B |
|---|---:|---:|
| Concurrent 524,288-token slots | 4 | 3 |
| GPU-resident KV cells per slot | 425,984 | 524,288 |
| Free VRAM after the run, GPU 0 / 1 | 727 / 772 MiB | 1,551 / 1,660 MiB |
| Backend proportional host RAM after the run | 26.0 GiB | 6.1 GiB |
| Cold prefill, about 27K input tokens | 5,682 tok/s | 5,819 tok/s |
| Solo decode after the cold prefill | 168.0 tok/s | 173.5 tok/s |
| Per-stream decode at full concurrency | 62–67 tok/s | 84–88 tok/s |
| Aggregate decode at full concurrency | 246.2 tok/s | 239.5 tok/s |

The quick workload tests slot admission and concurrent decoding; it does not fill all slots to 524K or measure long-context answer quality. At the tested layer split, increasing the prefill chunk further would come at the expense of keeping every expert resident.

## Replace the single-session GPU 2 profile

This cutover is for the `flash512-qwen-single` deployment with Qwen4 on GPU 2 and Flash-Next reserved on GPUs 0–1. It is separate from the A5000 and RTX 5090 deployments. Prepare the pinned engine in `RUNTIME_DIR/engine-0.1.79`, the v0.2.30 source in `RUNTIME_DIR/upstream`, and the prior GGUF trunk, tokenizer pack, expert profile, draft pack, and serving virtual environment in `ASSETS_DIR`. The Engram donor GGUF stays on the model volume. No model weights or credentials are included in the repository.

```sh
sudo bash operations/hardware/rtx3090/cutover-B.sh \
  "$USER" "$RUNTIME_DIR" "$ASSETS_DIR" "$ENGRAM_FILE"
```

The installer briefly interrupts the loopback backend while it moves port `8081` from GPU 2 to GPUs 0–1. It preserves the existing authenticated gateway on port `8088`, the direct `127.0.0.1:8081` API, and both model IDs:

- `qwen4-35b-a3b-iq4xs-524288-gpu2` (legacy explicit ID, now served on GPUs 0–1)
- `qwen4-35b-a3b-iq4xs-524288` (pooled ID, now admits up to three requests)

The gateway token and client configuration do not change. The installer checks the actual GPU placement, context, DFlash2 and expert residency, then tests the explicit ID and three simultaneous pooled requests through the authenticated gateway. It disables the GPU 2 and Flash-Next units only after acceptance, and attempts to restore the previous profile if the cutover fails. The installer prints the backup directory. The old GPU 2 unit and model assets are kept for rollback.

Production acceptance passed on the RTX 3090 host: `8081` reported three 524,288-token slots and both legacy model IDs; the authenticated gateway on `8088` served the explicit ID and three simultaneous pooled requests. An unauthenticated model listing returned 401. The new unit was active and enabled, the former GPU 2 unit and Flash-Next were inactive and disabled, and GPU 2 returned to 1 MiB of VRAM use. This was a live cutover check, not a reboot test.

To repeat the API acceptance on an installed profile, run as an operator with access to the existing gateway environment file:

```sh
sudo python3 operations/hardware/rtx3090/verify.py \
  --gateway-env /etc/ai-server/lan-inference-gateway.env
```
