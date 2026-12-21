# Round 6 December 2026 Models Benchmark Summary Across Five NVIDIA Generations

- Date UTC: `2026-12-20` for `RTX PRO 6000` and `2026-12-21` for `H100`, `A100`, `L4`, and `T4`
- Hardware: primary node `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `94.97 GiB` visible VRAM, `188` SMs, `$4.50/hr` On-Demand), plus cross-generation nodes `NVIDIA H100 80GB HBM3` (`$11.06/hr`), `NVIDIA A100-SXM4-80GB` (`$5.07/hr`), `NVIDIA L4 24 GB` (`$0.84/hr`), and `Tesla T4 16 GB` (`$0.58/hr`) at public On-Demand reference rates
- Dense serving container: pinned `vllm/vllm-openai:v0.35.0`, digest `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`, `torch 2.14.0+cu132`, driver `580.196.07`
- MoE serving container for `Qwen4-35B-A3B`: pinned nightly `vllm/vllm-openai@sha256:edd92a635129b3a31b1594a7a29f607dd15dd2714e1b1af6061ccfdd2e4ff662`
- Raw artifacts: `81` `g4_r6_*.json` files under `results/r6_rtx_pro_6000/`, `70` cross-generation JSONs under `results/r6_cross_gpu/`, plus the sanitized SGLang startup traceback
- Scope note: all three December 2026 model architectures ran end-to-end on `RTX PRO 6000 96 GB`, and the homogeneous 5-generation `Qwen` ladder completed across `T4`, `L4`, `A100 80 GB`, `RTX PRO 6000 96 GB`, and `H100 80 GB HBM3` with `failed = 0` and live `logprobs_diff = true` across every LoRA arm.

## 1. `Exp 1` Online Serving with Cold Prefill: `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.8-27B`

All dense arms ran `vllm serve` with `--no-enable-prefix-caching` and `vllm bench serve` with `--dataset-name random`, `1024` input tokens, `128` output tokens, `--ignore-eos`, and `--seed 42`. Every active LoRA arm passed live A/B logprobs verification against the base model inside the same container.

| Model | Precision | C | Variant | Out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT med ms | ITL med ms | E2EL med ms | On-Demand $/1M Out |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` | `BF16 + auto KV` | `1` | `base_no_lora` | 84.71 | 51.67 | 55.78 | 11.49 | 11.49 | 1510.52 | `$14.7569` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `1` | `base_in_lora` | 84.14 | 53.21 | 55.93 | 11.56 | 11.56 | 1521.03 | `$14.8566` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `1` | `lora_trackD` | 74.28 | 59.20 | 61.42 | 13.10 | 13.10 | 1722.95 | `$16.8276` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `16` | `base_no_lora` | 872.60 | 492.97 | 649.00 | 14.55 | 13.40 | 2342.63 | `$1.4325` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `16` | `base_in_lora` | 866.76 | 497.71 | 661.53 | 14.65 | 13.46 | 2356.98 | `$1.4421` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `16` | `lora_trackD` | 781.54 | 560.77 | 743.30 | 16.15 | 14.78 | 2615.80 | `$1.5994` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `64` | `base_no_lora` | 1674.17 | 968.08 | 2584.58 | 30.17 | 18.57 | 4836.35 | `$0.7466` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `64` | `base_in_lora` | 1667.45 | 991.09 | 2596.36 | 30.15 | 18.63 | 4850.57 | `$0.7496` |
| `Qwen3.5-9B` | `BF16 + auto KV` | `64` | `lora_trackD` | 1508.84 | 1107.01 | 2939.58 | 33.26 | 19.97 | 5371.79 | `$0.8285` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `1` | `base_no_lora` | 125.17 | 38.50 | 42.01 | 7.75 | 7.75 | 1022.39 | `$9.9861` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `1` | `base_in_lora` | 125.01 | 40.33 | 43.64 | 7.74 | 7.75 | 1023.76 | `$9.9993` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `1` | `lora_trackD` | 104.35 | 47.59 | 48.87 | 9.29 | 9.29 | 1226.81 | `$11.9792` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `16` | `base_no_lora` | 1285.93 | 318.26 | 442.09 | 10.04 | 9.21 | 1584.63 | `$0.9721` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `16` | `base_in_lora` | 1283.53 | 325.29 | 435.86 | 9.99 | 9.20 | 1591.53 | `$0.9739` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `16` | `lora_trackD` | 1101.82 | 397.11 | 529.51 | 11.48 | 10.49 | 1854.96 | `$1.1345` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `64` | `base_no_lora` | 2438.86 | 625.15 | 1682.83 | 21.03 | 13.54 | 3315.22 | `$0.5125` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `64` | `base_in_lora` | 2432.76 | 649.52 | 1693.81 | 20.99 | 13.55 | 3320.75 | `$0.5138` |
| `Qwen3.5-9B` | `FP8 + FP8 KV` | `64` | `lora_trackD` | 2091.48 | 763.39 | 2066.94 | 24.22 | 14.90 | 3866.45 | `$0.5977` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `1` | `base_no_lora` | 84.73 | 52.08 | 55.33 | 11.48 | 11.48 | 1510.21 | `$14.7519` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `1` | `base_in_lora` | 84.19 | 52.68 | 56.83 | 11.55 | 11.56 | 1519.83 | `$14.8471` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `1` | `lora_trackD` | 74.26 | 60.82 | 62.06 | 13.09 | 13.10 | 1723.61 | `$16.8323` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `16` | `base_no_lora` | 885.79 | 499.52 | 662.71 | 14.25 | 13.08 | 2304.95 | `$1.4112` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `16` | `base_in_lora` | 879.59 | 503.26 | 671.49 | 14.35 | 13.15 | 2319.82 | `$1.4211` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `16` | `lora_trackD` | 791.61 | 561.99 | 746.58 | 15.88 | 14.51 | 2581.50 | `$1.5791` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `64` | `base_no_lora` | 1716.09 | 965.57 | 2588.60 | 29.27 | 17.60 | 4715.20 | `$0.7284` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `64` | `base_in_lora` | 1708.43 | 989.52 | 2599.57 | 29.23 | 17.65 | 4732.99 | `$0.7317` |
| `Qwen3.5-9B` | `BF16 + NVFP4 KV` | `64` | `lora_trackD` | 1542.61 | 1107.81 | 2953.66 | 32.29 | 19.02 | 5241.91 | `$0.8103` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `1` | `base_no_lora` | 26.99 | 157.85 | 162.50 | 36.09 | 36.10 | 4741.88 | `$46.3130` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `1` | `base_in_lora` | 26.88 | 160.27 | 168.44 | 36.22 | 36.23 | 4760.31 | `$46.4958` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `1` | `lora_trackD` | 24.73 | 177.10 | 178.78 | 39.36 | 39.36 | 5176.05 | `$50.5492` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `16` | `base_no_lora` | 274.76 | 1784.69 | 2244.78 | 44.44 | 41.00 | 7437.97 | `$4.5494` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `16` | `base_in_lora` | 274.01 | 1777.48 | 2240.00 | 44.66 | 41.10 | 7471.86 | `$4.5619` |
| `Qwen3.8-27B` | `BF16 + auto KV` | `16` | `lora_trackD` | 253.53 | 1975.26 | 2482.62 | 47.60 | 43.92 | 8076.53 | `$4.9304` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `1` | `base_no_lora` | 44.49 | 98.30 | 99.99 | 21.88 | 21.88 | 2876.76 | `$28.0949` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `1` | `base_in_lora` | 44.46 | 99.32 | 102.30 | 21.88 | 21.89 | 2878.31 | `$28.1129` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `1` | `lora_trackD` | 38.83 | 118.31 | 119.67 | 25.02 | 25.03 | 3296.18 | `$32.1926` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `16` | `base_no_lora` | 436.69 | 1103.16 | 1414.30 | 28.14 | 25.85 | 4680.23 | `$2.8625` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `16` | `base_in_lora` | 436.06 | 1105.88 | 1418.14 | 28.16 | 25.85 | 4687.09 | `$2.8666` |
| `Qwen3.8-27B` | `FP8 + FP8 KV` | `16` | `lora_trackD` | 387.85 | 1360.11 | 1663.53 | 30.67 | 28.47 | 5270.88 | `$3.2229` |

Key dense `Exp 1` findings:
- `Qwen3.5-9B` `BF16 + auto KV` at `C=1`: flag overhead `-0.67%`, active LoRA drop `-11.71%`, TPOT delta `+1.54 ms`, per-layer dispatch `48.2 us/layer`, A/B logprobs diff `True` with max delta `4.00`.
- `Qwen3.5-9B` `BF16 + auto KV` at `C=16`: active LoRA drop `-9.83%`, TPOT delta `+1.50 ms`, On-Demand `$1.5994/1M`.
- `Qwen3.5-9B` `FP8 + FP8 KV` at `C=1`: flag overhead `-0.13%`, active LoRA drop `-16.53%`, TPOT delta `+1.54 ms`, per-layer dispatch `48.2 us/layer`, A/B logprobs diff `True` with max delta `3.86`.
- `Qwen3.5-9B` `FP8 + FP8 KV` at `C=16`: active LoRA drop `-14.16%`, TPOT delta `+1.49 ms`, On-Demand `$1.1345/1M`.
- `Qwen3.5-9B` `BF16 + NVFP4 KV` at `C=1`: flag overhead `-0.64%`, active LoRA drop `-11.79%`, TPOT delta `+1.54 ms`, per-layer dispatch `48.1 us/layer`, A/B logprobs diff `True` with max delta `5.46`.
- `Qwen3.5-9B` `BF16 + NVFP4 KV` at `C=16`: active LoRA drop `-10.00%`, TPOT delta `+1.53 ms`, On-Demand `$1.5791/1M`.
- `Qwen3.8-27B` `BF16 + auto KV` at `C=1`: flag overhead `-0.39%`, active LoRA drop `-8.02%`, TPOT delta `+3.14 ms`, per-layer dispatch `49.1 us/layer`, A/B logprobs diff `True` with max delta `6.68`.
- `Qwen3.8-27B` `BF16 + auto KV` at `C=16`: active LoRA drop `-7.48%`, TPOT delta `+2.94 ms`, On-Demand `$4.9304/1M`.
- `Qwen3.8-27B` `FP8 + FP8 KV` at `C=1`: flag overhead `-0.06%`, active LoRA drop `-12.67%`, TPOT delta `+3.14 ms`, per-layer dispatch `49.1 us/layer`, A/B logprobs diff `True` with max delta `11.62`.
- `Qwen3.8-27B` `FP8 + FP8 KV` at `C=16`: active LoRA drop `-11.06%`, TPOT delta `+2.51 ms`, On-Demand `$3.2229/1M`.

## 2. `Exp 1B` Sparse MoE `Qwen/Qwen4-35B-A3B`: `FP8` vs Official Calibrated `nvidia/Qwen4-35B-A3B-NVFP4`

Same online serving protocol: `--no-enable-prefix-caching`, `--random-input-len 1024` yielding identical BPE re-tokenized `973.7–981.4` input tokens across both arms, exact `128.0` output tokens, `--ignore-eos`, `--seed 42`, pinned December 2026 nightly `vLLM` image with native `qwen4_moe` and ModelOpt `NVFP4` support.

| Quantization | Mode | C | Out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT med ms | E2EL med ms | On-Demand $/1M Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-FP8` | `eager` | `1` | 23.44 | 95.52 | 144.17 | 42.14 | 5448.25 | `$53.3313` |
| `Qwen4-35B-A3B-FP8` | `eager` | `16` | 317.63 | 432.10 | 1545.54 | 45.22 | 6170.73 | `$3.9354` |
| `Qwen4-35B-A3B-FP8` | `eager` | `64` | 940.26 | 635.79 | 3063.10 | 55.71 | 8434.62 | `$1.3294` |
| `Qwen4-35B-A3B-FP8` | `CUDA Graphs` | `1` | 157.71 | 55.28 | 103.68 | 5.90 | 805.22 | `$7.9259` |
| `Qwen4-35B-A3B-FP8` | `CUDA Graphs` | `16` | 834.05 | 388.94 | 458.16 | 16.04 | 2435.87 | `$1.4987` |
| `Qwen4-35B-A3B-FP8` | `CUDA Graphs` | `64` | 1436.12 | 636.88 | 1678.82 | 38.67 | 5635.39 | `$0.8704` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `eager` | `1` | 28.57 | 80.38 | 91.23 | 34.48 | 4459.30 | `$43.7467` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `eager` | `16` | 382.69 | 380.84 | 1445.54 | 37.17 | 5096.48 | `$3.2664` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `eager` | `64` | 1089.07 | 566.67 | 2828.47 | 47.81 | 7238.42 | `$1.1478` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `CUDA Graphs` | `1` | 158.24 | 47.30 | 56.17 | 5.98 | 807.67 | `$7.8995` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `CUDA Graphs` | `16` | 1150.73 | 346.68 | 399.68 | 11.21 | 1775.06 | `$1.0863` |
| `nvidia/Qwen4-35B-A3B-NVFP4` | `CUDA Graphs` | `64` | 2021.59 | 571.37 | 1508.37 | 26.66 | 3992.57 | `$0.6183` |

Key `Qwen4-35B-A3B` MoE findings:
- CUDA Graphs accelerate single-stream sparse MoE decode by `6.73x` in `FP8` and `5.54x` in `NVFP4`.
- Real calibrated ModelOpt `NVFP4` with CUDA Graphs outperforms `FP8` by `+38.0%` at `C=16` and `+40.8%` at `C=64`, cutting On-Demand output cost at `C=64` to `$0.6183/1M`.

## 2B. Cross-Generation December 2026 `Qwen` Ladder Across Five NVIDIA Architectures

All five GPU generations ran the same online serving protocol on driver `580.196.07` with pinned `vLLM 0.35.0` digest `sha256:626d4b15...` for dense models and nightly `sha256:edd92a63...` for `Qwen4-35B-A3B`. Dense runs used exact `1024.0` input and `128.0` output tokens with `--no-enable-prefix-caching` and `--ignore-eos`, and every active LoRA arm passed live A/B logprobs verification against the base model inside the same container.

### `Qwen/Qwen3.5-9B` with `32` layers and `Qwen/Qwen3.8-27B` with `64` layers Cross-GPU Matrix

| GPU & Arch | Model | Precision | `C=1` Base in LoRA | `C=1` LoRA | `C=1` Drop | `ΔTPOT` ms | `us/layer` | `C=16` LoRA | `C=64` LoRA | On-Demand $/hr | `C=16` OD $/1M |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tesla T4 16 GB · sm_75` | `Qwen3.5-9B` | `AWQ INT4 + FP16 CG` | 25.90 | 11.79 | `-54.46%` | `+41.78` | `1305.5` | 51.95 | n/a | `$0.58` | `$3.1015` |
| `NVIDIA L4 24 GB · sm_89` | `Qwen3.5-9B` | `FP8 + FP8 KV` | 23.41 | 21.83 | `-6.79%` | `+2.85` | `88.9` | 195.38 | n/a | `$0.84` | `$1.1942` |
| `A100 80 GB SXM4 · sm_80` | `Qwen3.5-9B` | `BF16 + auto KV` | 83.72 | 68.03 | `-18.74%` | `+2.44` | `76.2` | 611.80 | 1035.59 | `$5.07` | `$2.3019` |
| `RTX PRO 6000 96 GB · sm_120` | `Qwen3.5-9B` | `BF16 + auto KV` | 84.14 | 74.28 | `-11.71%` | `+1.54` | `48.2` | 781.54 | 1508.84 | `$4.50` | `$1.5994` |
| `RTX PRO 6000 96 GB · sm_120` | `Qwen3.5-9B` | `FP8 + FP8 KV` | 125.01 | 104.35 | `-16.53%` | `+1.54` | `48.2` | 1101.82 | 2091.48 | `$4.50` | `$1.1345` |
| `H100 80 GB HBM3 · sm_90` | `Qwen3.5-9B` | `BF16 + auto KV` | 139.10 | 105.08 | `-24.46%` | `+2.15` | `67.1` | 1142.38 | 2219.20 | `$11.06` | `$2.6893` |
| `H100 80 GB HBM3 · sm_90` | `Qwen3.5-9B` | `FP8 + FP8 KV` | 189.77 | 133.53 | `-29.63%` | `+2.00` | `62.6` | 1424.90 | 2730.68 | `$11.06` | `$2.1561` |
| `A100 80 GB SXM4 · sm_80` | `Qwen3.8-27B` | `BF16 + auto KV` | 27.40 | 23.61 | `-13.83%` | `+5.58` | `87.2` | 209.11 | n/a | `$5.07` | `$6.7350` |
| `RTX PRO 6000 96 GB · sm_120` | `Qwen3.8-27B` | `BF16 + auto KV` | 26.88 | 24.73 | `-8.02%` | `+3.14` | `49.1` | 253.53 | n/a | `$4.50` | `$4.9304` |
| `RTX PRO 6000 96 GB · sm_120` | `Qwen3.8-27B` | `FP8 + FP8 KV` | 44.46 | 38.83 | `-12.67%` | `+3.14` | `49.1` | 387.85 | n/a | `$4.50` | `$3.2229` |
| `H100 80 GB HBM3 · sm_90` | `Qwen3.8-27B` | `BF16 + auto KV` | 47.25 | 38.59 | `-18.32%` | `+4.41` | `68.9` | 402.78 | n/a | `$11.06` | `$7.6275` |
| `H100 80 GB HBM3 · sm_90` | `Qwen3.8-27B` | `FP8 + FP8 KV` | 72.63 | 53.39 | `-26.49%` | `+4.63` | `72.3` | 531.81 | n/a | `$11.06` | `$5.7769` |

Boundary notes:
- `Tesla T4 16 GB`: `cyankiwi/Qwen3.5-9B-AWQ-4bit` with CUDA Graphs succeeded at `C=1` and `C=16` with `max_shared_logprob_delta = 10.47`. Turing lacks BF16 and FP8 tensor cores, causing a `-54.46%` LoRA drop at `C=1` and `+41.78 ms` `ΔTPOT`.
- `NVIDIA L4 24 GB`: `Qwen3.5-9B` `BF16` with CUDA Graphs hit OOM at `22 GiB`; `--enforce-eager` base control completed at `15.37 tok/s` at `C=1` and `51.74 tok/s` at `C=16` with `TTFT p50 = 30.06 s`, whereas `FP8 + FP8 KV` fit cleanly with CUDA Graphs and LoRA.

### `Qwen4-35B-A3B` Sparse MoE: `H100 FP8` vs `RTX PRO 6000 FP8` and `ModelOpt NVFP4`

| GPU & Format | C | Out tok/s | TTFT p50 ms | TPOT med ms | E2EL med ms | On-Demand $/hr | On-Demand $/1M Out |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H100 80 GB · FP8 CG` | `1` | 196.29 | 106.31 | 3.93 | 605.89 | `$11.06` | `$15.6513` |
| `RTX PRO 6000 96 GB · FP8 CG` | `1` | 157.71 | 55.28 | 5.90 | 805.22 | `$4.50` | `$7.9259` |
| `RTX PRO 6000 96 GB · NVFP4 CG` | `1` | 158.24 | 47.30 | 5.98 | 807.67 | `$4.50` | `$7.8995` |
| `H100 80 GB · FP8 CG` | `16` | 1388.44 | 346.66 | 8.84 | 1460.65 | `$11.06` | `$2.2127` |
| `RTX PRO 6000 96 GB · FP8 CG` | `16` | 834.05 | 388.94 | 16.04 | 2435.87 | `$4.50` | `$1.4987` |
| `RTX PRO 6000 96 GB · NVFP4 CG` | `16` | 1150.73 | 346.68 | 11.21 | 1775.06 | `$4.50` | `$1.0863` |
| `H100 80 GB · FP8 CG` | `64` | 2618.82 | 497.51 | 20.52 | 3089.33 | `$11.06` | `$1.1731` |
| `RTX PRO 6000 96 GB · FP8 CG` | `64` | 1436.12 | 636.88 | 38.67 | 5635.39 | `$4.50` | `$0.8704` |
| `RTX PRO 6000 96 GB · NVFP4 CG` | `64` | 2021.59 | 571.37 | 26.66 | 3992.57 | `$4.50` | `$0.6183` |

- At `C=64`, `H100 FP8` outperforms `RTX PRO 6000 ModelOpt NVFP4` by `+29.5%` in throughput, yet costs `1.90x` more per million output tokens at On-Demand rates: `$1.1731` versus `$0.6183`.

## 3. `Exp 2` Balanced 4-Agent Packing in `FP8`: `1x Multi-LoRA` vs Hardware `MIG`

All four sweeps used clean balanced routing without tool-call parser buffering, `64` episodes per concurrency level, exact tokenizer sizing, per-concurrency `/reset_prefix_cache` resets and unique system salts, and per-port Prometheus metrics reporting the minimum and maximum slice decode rates.

### 3A. `Qwen/Qwen3.5-9B`: `1x Multi-LoRA FP8` vs `MIG 4x1g.24gb FP8`

| C | `1x` tok/s | `MIG4` tok/s | `1x` ep/m | `MIG4` ep/m | `1x` $/1k | `MIG4` $/1k | `1x` TTFT p95 s | `MIG4` TTFT p95 s | `1x` E2E p95 s | `MIG4` E2E p95 s | `1x` Srv Dec | `MIG4` Min..Max Dec | `1x` SLA | `MIG4` SLA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `1` | 103.98 | 38.06 | 37.48 | 13.78 | `$2.0008` | `$5.4446` | 0.080 | 0.232 | 3.304 | 9.090 | 107.5 | `39.1..39.1` | `0.8594` | `0.8906` |
| `4` | 355.40 | 138.70 | 121.32 | 51.38 | `$0.6182` | `$1.4598` | 0.149 | 0.233 | 4.044 | 9.356 | 97.8 | `37.6..39.2` | `0.8750` | `0.8906` |
| `8` | 599.60 | 252.41 | 210.90 | 93.15 | `$0.3556` | `$0.8052` | 0.395 | 0.368 | 4.515 | 10.191 | 86.2 | `35.7..39.1` | `0.8594` | `0.9062` |
| `16` | 908.00 | 427.70 | 325.73 | 151.02 | `$0.2303` | `$0.4966` | 0.712 | 0.610 | 5.738 | 11.442 | 72.7 | `33.1..35.8` | `0.8438` | `0.8594` |
| `32` | 1209.35 | 477.69 | 487.70 | 170.68 | `$0.1538` | `$0.4394` | 1.203 | 1.096 | 6.289 | 12.099 | 60.5 | `28.1..31.3` | `0.9062` | `0.8125` |
| `64` | 1377.22 | 523.77 | 509.48 | 205.47 | `$0.1472` | `$0.3650` | 2.304 | 2.066 | 6.668 | 12.388 | 53.3 | `16.6..30.3` | `0.5156` | `0.4062` |

### 3B. `Qwen/Qwen3.8-27B`: `1x Multi-LoRA FP8` vs `MIG 2x2g.48gb FP8`

| C | `1x` tok/s | `MIG2` tok/s | `1x` ep/m | `MIG2` ep/m | `1x` $/1k | `MIG2` $/1k | `1x` TTFT p95 s | `MIG2` TTFT p95 s | `1x` E2E p95 s | `MIG2` E2E p95 s | `1x` Srv Dec | `MIG2` Min..Max Dec | `1x` SLA | `MIG2` SLA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `1` | 34.95 | 20.07 | 35.51 | 18.93 | `$2.1121` | `$3.9609` | 0.244 | 0.426 | 2.753 | 4.897 | 40.1 | `22.8..22.9` | `1.0000` | `0.0000` |
| `4` | 96.14 | 67.14 | 93.46 | 64.42 | `$0.8025` | `$1.1642` | 0.569 | 0.607 | 3.961 | 5.765 | 28.2 | `19.4..20.2` | `0.9531` | `0.0000` |
| `8` | 140.60 | 103.49 | 140.42 | 103.82 | `$0.5341` | `$0.7224` | 1.514 | 1.482 | 5.810 | 6.732 | 20.8 | `15.8..15.9` | `0.1250` | `0.0000` |
| `16` | 172.10 | 146.00 | 175.67 | 143.90 | `$0.4269` | `$0.5212` | 3.412 | 3.315 | 9.018 | 9.487 | 14.1 | `12.0..12.0` | `0.0469` | `0.0000` |
| `32` | 198.05 | 174.64 | 200.56 | 180.61 | `$0.3740` | `$0.4153` | 6.653 | 7.045 | 15.548 | 17.392 | 9.5 | `8.4..8.5` | `0.0625` | `0.0000` |

## 4. `Exp 3` Prefix-Cache Isolation on Hybrid GDN `Qwen/Qwen3.5-9B`

| KV Mode | Context | `same_adapter` Hit | `cross_adapter` Hit | `same` TTFT p95 s | `cross` TTFT p95 s | TTFT p95 Penalty |
|---|---:|---:|---:|---:|---:|---:|
| `FP8 + FP8 KV` | `4096` | `0.2242` | `0.0000` | 0.565 | 0.561 | `-0.6%` |
| `FP8 + FP8 KV` | `8192` | `0.3389` | `0.0000` | 0.763 | 1.059 | `+38.7%` |
| `FP8 + FP8 KV` | `16384` | `0.3968` | `0.0000` | 1.587 | 2.359 | `+48.6%` |
| `FP8 + FP8 KV` | `32768` | `0.4260` | `0.0000` | 3.494 | 5.113 | `+46.3%` |
| `BF16 + NVFP4 KV` | `4096` | `0.3956` | `0.0000` | 0.610 | 0.834 | `+36.8%` |
| `BF16 + NVFP4 KV` | `8192` | `0.3987` | `0.0000` | 0.987 | 1.489 | `+50.8%` |
| `BF16 + NVFP4 KV` | `16384` | `0.4002` | `0.0000` | 2.130 | 3.097 | `+45.4%` |
| `BF16 + NVFP4 KV` | `32768` | `0.4010` | `0.0000` | 4.748 | 6.784 | `+42.9%` |

## 5. `Exp 4` Serving Engines on `32` Verified `Qwen/Qwen3.5-9B` LoRAs

| Engine & Precision | `max_loras` | `ok/total` | Out tok/s | TTFT p95 s | E2E p95 s | Peak VRAM GB | On-Demand $/1M Out |
|---|---:|---|---:|---:|---:|---:|---:|
| `vLLM 0.35.0 FP8` | `4` | `128/128` | 369.06 | 4.323 | 5.562 | 82.61 | `$3.3870` |
| `vLLM 0.35.0 FP8` | `8` | `128/128` | 629.80 | 1.860 | 3.267 | 82.81 | `$1.9848` |
| `vLLM 0.35.0 FP8` | `16` | `128/128` | 956.74 | 0.498 | 2.151 | 83.13 | `$1.3065` |
| `vLLM 0.35.0 FP8` | `32` | `128/128` | 1093.17 | 0.226 | 1.892 | 83.12 | `$1.1435` |
| `vLLM 0.35.0 BF16` | `4` | `128/128` | 263.62 | 5.977 | 7.778 | 82.68 | `$4.7417` |
| `vLLM 0.35.0 BF16` | `8` | `128/128` | 475.16 | 2.391 | 4.316 | 82.83 | `$2.6307` |
| `vLLM 0.35.0 BF16` | `16` | `128/128` | 746.21 | 0.551 | 2.752 | 83.17 | `$1.6751` |
| `vLLM 0.35.0 BF16` | `32` | `128/128` | 827.93 | 0.282 | 2.495 | 83.16 | `$1.5098` |

- `SGLang 1.0.1` across both `csgmv` and `triton` backends failed at server startup on standard `Qwen/Qwen3.5-9B` LoRAs with `NotImplementedError: get_hidden_dim not implemented for in_proj_z` in `sglang/srt/models/qwen3_5.py:1787`.

## 6. `Exp 5` Security Quality, Statistical Tests, Guided Decoding, and `5x` Determinism

### 6A. `Qwen/Qwen3.5-9B` Quality Matrix on `n=533` Items

| Task | N | Base BF16 | `BF16 + auto KV` | `BF16 + FP8 KV` | `BF16 + NVFP4 KV` | `FP8 + FP8 KV` | McNemar `auto` vs `FP8` p | McNemar `auto` vs `NVFP4 KV` p |
|---|---:|---|---|---|---|---|---:|---:|
| `t3` | `48` | `0.4583` | `1.0000` `[0.926, 1.000]` | `1.0000` `[0.926, 1.000]` | `1.0000` `[0.926, 1.000]` | `1.0000` `[0.926, 1.000]` | `1.0000` | `1.0000` |
| `trackF_disjoint181` | `181` | `0.0000` | `0.9890` `[0.961, 0.997]` | `0.9890` `[0.961, 0.997]` | `0.9890` `[0.961, 0.997]` | `0.9890` `[0.961, 0.997]` | `1.0000` | `1.0000` |
| `trackG` | `64` | `0.0000` | `0.8125` `[0.700, 0.889]` | `0.7656` `[0.649, 0.853]` | `0.7812` `[0.666, 0.865]` | `0.8125` `[0.700, 0.889]` | `1.0000` | `0.5000` |
| `trackD` | `200` | `0.9800` | `0.9600` `[0.923, 0.980]` | `0.9550` `[0.917, 0.976]` | `0.9700` `[0.936, 0.986]` | `0.9700` `[0.936, 0.986]` | `0.6250` | `0.5000` |
| `trackC` | `40` | `0.0000` | `0.8000` `[0.652, 0.895]` | `0.8500` `[0.709, 0.929]` | `0.7000` `[0.546, 0.819]` | `0.8500` `[0.709, 0.929]` | `0.6250` | `0.2188` |

- Guided Decoding JSON Schema on `Qwen3.5-9B` `FP8 + FP8 KV` `trackC`: `all_syntax_rate=0.6000` `[0.446, 0.737]`, `json_valid_rate=1.0000`, paired McNemar vs unguided `FP8 + FP8 KV` `p=0.0213`.
- `Qwen3.5-9B` `trackD` `bf16_autokv`: `FPR=0.0000`, `FNR=0.0800`, `Precision=1.0000`, `Recall=0.9200`.
- `Qwen3.5-9B` `trackD` `bf16_fp8kv`: `FPR=0.0000`, `FNR=0.0900`, `Precision=1.0000`, `Recall=0.9100`.
- `Qwen3.5-9B` `trackD` `bf16_nvfp4kv`: `FPR=0.0000`, `FNR=0.0600`, `Precision=1.0000`, `Recall=0.9400`.
- `Qwen3.5-9B` `trackD` `fp8_fp8kv`: `FPR=0.0000`, `FNR=0.0600`, `Precision=1.0000`, `Recall=0.9400`.
- `Qwen3.5-9B` `trackG` `balanced SFT 8ep` in `BF16 + auto KV`: `verdict_acc=0.8125`, `verdict_macro_f1=0.4350`, `exact_all3_acc=0.8125`, per-class F1 `{'CONFIRMED_REACHABLE_T': 0.0, 'KLEENE_UNKNOWN_U': 0.8308, 'EXPOSED_ISOLATED_F': 0.0, 'ISOLATED_SAFE_F': 0.9091}`.
- `Qwen3.5-9B` `trackG` `SFT 16ep` in `BF16 + auto KV`: `verdict_acc=0.8125`, `verdict_macro_f1=0.4304`, `exact_all3_acc=0.8125`, per-class F1 `{'CONFIRMED_REACHABLE_T': 0.0, 'KLEENE_UNKNOWN_U': 0.8065, 'EXPOSED_ISOLATED_F': 0.0, 'ISOLATED_SAFE_F': 0.9153}`.
- `Qwen3.5-9B` `trackG` `balanced RLVR` in `BF16 + auto KV`: `verdict_acc=0.7656`, `verdict_macro_f1=0.5749`, `exact_all3_acc=0.6875`, per-class F1 `{'CONFIRMED_REACHABLE_T': 0.0, 'KLEENE_UNKNOWN_U': 0.7812, 'EXPOSED_ISOLATED_F': 0.6667, 'ISOLATED_SAFE_F': 0.8519}`.

### 6B. `Qwen/Qwen3.5-9B` Determinism `5x temp=0` on `n=24` and Real `enable_lora=False` Merged Controls

| Mode | Task | `enable_lora` | Full N Score | Exact Match `n=24` | `json_flip` | `verdict_flip` | `field_flip` | `n=24` 5-Repeat Mean ± SD |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Runtime LoRA BF16 + auto KV` | `trackF_disjoint181` | `True` | `0.9890` | `1.0000` | `0` | `0` | `0` | `1.0000 ± 0.0000` |
| `Runtime LoRA BF16 + FP8 KV` | `trackF_disjoint181` | `True` | `0.9890` | `1.0000` | `0` | `0` | `0` | `1.0000 ± 0.0000` |
| `Runtime LoRA BF16 + NVFP4 KV` | `trackF_disjoint181` | `True` | `0.9890` | `0.9583` | `0` | `0` | `0` | `1.0000 ± 0.0000` |
| `Runtime LoRA FP8 + FP8 KV` | `trackF_disjoint181` | `True` | `0.9890` | `0.9167` | `0` | `0` | `0` | `1.0000 ± 0.0000` |
| **`Merged trackF BF16 + auto KV`** | `trackF_disjoint181` | **`False`** | **`0.9890`** | **`1.0000`** | **`0`** | **`0`** | `0` | `1.0000 ± 0.0000` |
| `Runtime LoRA BF16 + auto KV` | `trackG` | `True` | `0.8125` | `0.9583` | `0` | `0` | `0` | `0.7917 ± 0.0000` |
| `Runtime LoRA BF16 + FP8 KV` | `trackG` | `True` | `0.7656` | `0.9167` | `0` | `0` | `0` | `0.7917 ± 0.0000` |
| `Runtime LoRA BF16 + NVFP4 KV` | `trackG` | `True` | `0.7812` | `0.5833` | `0` | `1` | `1` | `0.7583 ± 0.0186` |
| `Runtime LoRA FP8 + FP8 KV` | `trackG` | `True` | `0.8125` | `0.6250` | `0` | `3` | `3` | `0.7750 ± 0.0373` |
| **`Merged trackG BF16 + auto KV`** | `trackG` | **`False`** | **`0.7969`** | **`1.0000`** | **`0`** | **`0`** | `0` | `0.7917 ± 0.0000` |
| `Runtime LoRA BF16 + auto KV` | `trackD` | `True` | `0.9600` | `0.9167` | `0` | `0` | `0` | `0.9167 ± 0.0000` |
| `Runtime LoRA BF16 + FP8 KV` | `trackD` | `True` | `0.9550` | `0.8750` | `0` | `0` | `0` | `0.9167 ± 0.0000` |
| `Runtime LoRA BF16 + NVFP4 KV` | `trackD` | `True` | `0.9700` | `0.7917` | `0` | `0` | `0` | `0.9167 ± 0.0000` |
| `Runtime LoRA FP8 + FP8 KV` | `trackD` | `True` | `0.9700` | `0.5833` | `0` | `0` | `0` | `0.9167 ± 0.0000` |
| **`Merged trackD BF16 + auto KV`** | `trackD` | **`False`** | **`0.9600`** | **`1.0000`** | **`0`** | **`0`** | `0` | `0.9167 ± 0.0000` |
| `Runtime LoRA BF16 + auto KV` | `trackC` | `True` | `0.8000` | `0.5000` | `0` | `n/a` | `12` | `0.7333 ± 0.0228` |
| `Runtime LoRA BF16 + FP8 KV` | `trackC` | `True` | `0.8500` | `0.2917` | `0` | `n/a` | `17` | `0.7417 ± 0.0349` |
| `Runtime LoRA BF16 + NVFP4 KV` | `trackC` | `True` | `0.7000` | `0.0833` | `0` | `n/a` | `22` | `0.6917 ± 0.0632` |
| `Runtime LoRA FP8 + FP8 KV` | `trackC` | `True` | `0.8500` | `0.0000` | `0` | `n/a` | `24` | `0.7417 ± 0.0995` |
| `Guided JSON Schema FP8 + FP8 KV` | `trackC` | `True` | `0.6000` | `0.0000` | `1` | `n/a` | `24` | `0.6000 ± 0.0559` |
| **`Merged trackC BF16 + auto KV`** | `trackC` | **`False`** | **`0.8500`** | **`0.5833`** | **`0`** | **`n/a`** | `10` | `0.7250 ± 0.0373` |

### 6C. `Qwen/Qwen3.8-27B` Quality `n=493` and `5x temp=0` Determinism `n=24`

| Task | N | Base BF16 | `BF16 + auto KV` | `FP8 + FP8 KV` | McNemar p | `BF16` Exact `n=24` | `FP8` Exact `n=24` | `BF16` vflip/fflip | `FP8` vflip/fflip |
|---|---:|---|---|---|---:|---:|---:|---|---|
| `t3` | `48` | `0.5417` | `1.0000` `[0.926, 1.000]` | `1.0000` `[0.926, 1.000]` | `1.0000` | `1.0000` | `1.0000` | `0/0` | `0/0` |
| `trackF_disjoint181` | `181` | `0.0000` | `0.9834` `[0.952, 0.994]` | `0.9834` `[0.952, 0.994]` | `1.0000` | `1.0000` | `1.0000` | `0/0` | `0/0` |
| `trackG` | `64` | `0.0000` | `0.7969` `[0.683, 0.877]` | `0.8281` `[0.718, 0.901]` | `0.5000` | `0.8333` | `0.4167` | `1/1` | `3/3` |
| `trackD` | `200` | `1.0000` | `1.0000` `[0.981, 1.000]` | `0.9950` `[0.972, 0.999]` | `1.0000` | `1.0000` | `0.6250` | `0/0` | `1/1` |
- `Qwen3.8-27B` `bf16_autokv`: `trackD FPR=0.0000, FNR=0.0000`; `trackG verdict_macro_f1=0.4937, exact_all3_acc=0.7969`.
- `Qwen3.8-27B` `fp8_fp8kv`: `trackD FPR=0.0000, FNR=0.0100`; `trackG verdict_macro_f1=0.5099, exact_all3_acc=0.8281`.

## 7. Archival 6-GPU Ladder (`Llama-3.1-8B-Instruct`, Offline `LLM.generate`, Warm Prefix)

Not directly comparable to cold online `Qwen3.5-9B` serving above; included from sanitized archival runs (`results/archival_6gpu/`).

| GPU | Precision | C=1 Base-in-LoRA tok/s | C=1 LoRA tok/s | C=1 Drop | dTPOT ms | C=16 LoRA tok/s |
|---|---|---:|---:|---:|---:|---:|
| `Tesla T4 16 GB (sm_75)` | `AWQ INT4 + FP16` | 26.99 | 12.93 | `-52.09%` | `+40.29` | 121.43 |
| `NVIDIA L4 24 GB (sm_89)` | `BF16` | 16.33 | 15.56 | `-4.70%` | `+3.02` | 224.31 |
| `NVIDIA L4 24 GB (sm_89)` | `FP8` | 27.22 | 25.22 | `-7.35%` | `+2.92` | 351.53 |
| `NVIDIA L40S 48 GB (sm_89, 238 in-tok)` | `BF16` | 47.22 | 44.31 | `-6.17%` | `+1.39` | 645.95 |
| `NVIDIA L40S 48 GB (sm_89, 238 in-tok)` | `FP8` | 72.36 | 65.76 | `-9.13%` | `+1.39` | 984.28 |
| `A100 80 GB SXM4 (sm_80)` | `BF16` | 88.23 | 73.28 | `-16.94%` | `+2.31` | 1043.97 |
| `RTX PRO 6000 96 GB (sm_120)` | `BF16` | 89.93 | 80.64 | `-10.33%` | `+1.28` | 1205.17 |
| `RTX PRO 6000 96 GB (sm_120)` | `FP8` | 146.77 | 123.94 | `-15.56%` | `+1.26` | 1831.34 |
| `H100 80 GB HBM3 (sm_90)` | `BF16` | 146.92 | 113.85 | `-22.51%` | `+1.98` | 1703.42 |
| `H100 80 GB HBM3 (sm_90)` | `FP8 per-tensor` | 225.20 | 156.94 | `-30.31%` | `+1.93` | 2311.19 |
