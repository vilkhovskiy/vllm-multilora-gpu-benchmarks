# vLLM Multi-LoRA GPU Benchmarks & Preflight LoRA Auditor

Reproducible benchmark harness, standalone streaming `.safetensors` LoRA auditor, figure generator, and sanitized raw JSON measurements backing the three-part engineering series on `vilkhovskiy.com` (EN) and `vilkhovskiy.ru` (RU):

1. **Part 1. Multi-LoRA Physics, ModelOpt NVFP4 & GPU Economics:** [EN (`vilkhovskiy.com`)](https://vilkhovskiy.com/blog/multi-lora-five-gpu-generations-amdahl-tco/) | [RU (`vilkhovskiy.ru`)](https://vilkhovskiy.ru/blog/multi-lora-five-gpu-generations-amdahl-tco/)
2. **Part 2. Packing Four Security Agents on RTX PRO 6000: Multi-LoRA vs MIG & SGLang:** [EN (`vilkhovskiy.com`)](https://vilkhovskiy.com/blog/four-security-agents-rtx-pro-6000-multilora-engines/) | [RU (`vilkhovskiy.ru`)](https://vilkhovskiy.ru/blog/four-security-agents-rtx-pro-6000-multilora-engines/)
3. **Part 3. LoRA Preflight Audit, FP8 Quality, Guided Decoding & vLLM Nondeterminism:** [EN (`vilkhovskiy.com`)](https://vilkhovskiy.com/blog/lora-audit-quantization-and-nondeterminism-vllm/) | [RU (`vilkhovskiy.ru`)](https://vilkhovskiy.ru/blog/lora-audit-quantization-and-nondeterminism-vllm/)

## Headline Findings

| Experiment | Configuration | Measured Result | Raw Artifact |
|---|---|---|---|
| **Exp 1: Per-layer Amdahl tax** | `Qwen3.5-9B` (32L) & `Qwen3.8-27B` (64L), LoRA `r=8`, `C=1` | `+1.54 ms` on 32L and `+3.14 ms` on 64L (`48–49 us/layer` across BF16 & FP8) | `results/r6_rtx_pro_6000/g4_r6_exp1_*.json` |
| **Exp 1B: ModelOpt NVFP4 vs FP8** | `nvidia/Qwen4-35B-A3B-NVFP4` vs `Qwen4-35B-A3B-FP8` on `RTX PRO 6000` & `H100` | On `RTX PRO 6000`, `NVFP4` leads `FP8` by `+40.8%` at `C=64` (`2021.59` vs `1436.12 tok/s`). `H100 FP8` reaches `2618.82 tok/s` (`+29.5%`) at `1.90x` higher On-Demand cost (`$1.1731` vs `$0.6183/1M`) | `results/r6_rtx_pro_6000/g4_r6_exp1_q4moe35b_*.json`, `results/r6_cross_gpu/h100_moe_r6_*.json` |
| **Exp 1C: 5-GPU December 2026 ladder** | `Qwen3.5-9B` & `Qwen3.8-27B` across `T4`, `L4`, `A100`, `RTX PRO 6000`, `H100` | `C=1` LoRA drop runs `-6.79%` on `L4 FP8` to `-29.63%` on `H100 FP8`, and `-54.46%` on `T4 AWQ`; `RTX PRO 6000` posts lowest per-layer latency (`48.2–49.1 us/layer`) | `results/r6_cross_gpu/*.json` |
| **Exp 2: Multi-LoRA vs MIG** | 4 agents on `RTX PRO 6000 96 GB`, `FP8` | `9B`: `1x Multi-LoRA` beats `MIG 4x1g.24gb` by `2.12–2.73x`; `27B`: `MIG 2x2g.48gb` drops to `22.8 tok/s` and `0%` SLA at `C=1` | `results/r6_rtx_pro_6000/g4_r6_exp2*.json` |
| **Exp 3: GDN prefix-cache isolation** | `Qwen3.5-9B`, `4K..32K` shared prefix, `vLLM 0.35.0` | `cross_adapter` hit rate = `0.0000` on all 8 runs; `+38.7..50.8%` `TTFT p95` penalty | `results/r6_rtx_pro_6000/g4_r6_exp3_*.json` |
| **Exp 4: 32 LoRAs & SGLang check** | `vLLM 0.35.0` vs `SGLang 1.0.1` on `Qwen3.5-9B` | `vLLM`: `128/128` OK, `1093.17 tok/s`, `+0.51 GB` VRAM (`max_loras` 4→32); `SGLang 1.0.1`: crashes on `in_proj_z` | `results/r6_rtx_pro_6000/g4_r6_exp4_*.json` |
| **Exp 5: Quality & determinism** | `Qwen3.5-9B` (`n=533`) & `Qwen3.8-27B` (`n=493`), `5x temp=0` | `FP8` preserves quality (`McNemar p >= 0.50`); Guided JSON drops `trackC` `85% → 60%` (`p=0.0213`); merged `BF16` (`enable_lora=False`) restores `100%` exact match on classifiers | `results/r6_rtx_pro_6000/g4_r6_exp5_*.json` |

## Repository Layout

```text
├── pyproject.toml                   # Package config & CLI entry points
├── LICENSE                          # MIT
├── scripts/
│   └── reproduce_commands.sh        # Exact vLLM, MIG, SGLang, and merge commands
├── src/multilora_bench/
│   ├── audit_lora.py                # Zero-dependency streaming LoRA safetensors auditor + CLI
│   ├── bench_suite.py               # Structural validators, Wilson CI, McNemar exact test, determinism
│   ├── worker.py                    # Unified online/offline benchmark client & Prometheus metrics poller
│   ├── merge_lora.py                # Shard-level CPU BF16 LoRA merge (zero PEFT dependency)
│   ├── summarize.py                 # Generates results/SUMMARY.md directly from raw JSONs
│   └── generate_figures.py          # Regenerates all 6 PNG charts from raw JSONs
├── figures/                         # 6 publication PNG charts regenerated from raw JSONs
├── results/
│   ├── r6_rtx_pro_6000/             # 81 sanitized Round 6 JSONs + SGLang traceback
│   ├── r6_cross_gpu/                # 70 sanitized December 2026 cross-GPU JSONs (H100, A100, L4, T4)
│   ├── archival_6gpu/               # 10 sanitized archival 6-GPU Llama-3.1-8B JSONs
│   └── SUMMARY.md                   # Dynamically generated full results report
└── tests/
    ├── test_audit_lora.py           # Preflight auditor edge-case tests (-0.0, NaN/Inf, EOF, FP8/BF16)
    ├── test_bench_suite.py          # Validators, determinism, merge guards, mock Exp2/Exp3 tests
    └── test_reproducibility.py      # Raw JSON integrity, summary sync, and repo sterility gate
```

## Quick Start

### 1. Install and Run the Test Suite

```bash
python3 -m pip install -e ".[dev]"
pytest -q
```

### 2. Audit Any LoRA `.safetensors` Checkpoint

The streaming auditor scans `100%` of `lora_A` and `lora_B` tensors in `1 MiB` chunks using only the Python standard library. It masks out the IEEE-754 sign bit so negative zero `-0.0` (`0x8000` in `BF16`) is never mistaken for a trained weight, and rejects `NaN`, `Inf`, truncated headers, and out-of-bounds `data_offsets`.

```bash
audit-lora-safetensors /path/to/adapter/adapter_model.safetensors
# Or scan an entire directory recursively with JSON output:
audit-lora-safetensors --json /path/to/adapters_dir
```

### 3. Regenerate the Summary Report and Figures from Raw JSONs

```bash
multilora-bench-summarize
# Optional: regenerate all 6 PNG figures after `pip install -e ".[figures]"`
multilora-bench-figures
```

## Pinned Reproduction Environment

All primary December 2026 measurements in `results/r6_rtx_pro_6000/` ran on `2026-12-20` on a single `NVIDIA RTX PRO 6000 Blackwell Server Edition` with `94.97 GiB` GDDR7, compute capability `sm_120`, `188` SMs, `600 W` power limit, and NVIDIA driver `580.196.07`. Cross-generation December 2026 measurements in `results/r6_cross_gpu/` ran on `2026-12-21` on `NVIDIA H100 80GB HBM3`, `NVIDIA A100-SXM4-80GB`, `NVIDIA L4 24 GB`, and `Tesla T4 16 GB` with the same driver `580.196.07` and pinned container digests:

- **Dense models:** `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.8-27B` inside `vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` with `torch 2.14.0+cu132`.
- **Sparse MoE:** `Qwen/Qwen4-35B-A3B-FP8` and `nvidia/Qwen4-35B-A3B-NVFP4` inside `vllm/vllm-openai@sha256:edd92a635129b3a31b1594a7a29f607dd15dd2714e1b1af6061ccfdd2e4ff662`.
- **Engine comparison:** `lmsysorg/sglang:v1.0.1`.

Exact CLI invocations for `vllm serve`, `vllm bench serve`, `nvidia-smi mig`, `SGLang`, and `multilora-merge-lora` are documented in [`scripts/reproduce_commands.sh`](scripts/reproduce_commands.sh).

## Scope & Methodological Disclosures

- **No private data or private adapter weights:** This repository contains only benchmark code, synthetic test fixtures using RFC 5737 documentation CIDRs `198.51.100.0/24` and `203.0.113.0/24`, and sanitized aggregate or per-item score JSONs.
- **Archival 6-GPU ladder:** The six-GPU comparison in `results/archival_6gpu/` used offline `LLM.generate` with warm prefixes on `Llama-3.1-8B-Instruct` on `2026-12-19`. It is stored separately from the cold online December 2026 `Qwen` benchmarks.
- **Rule syntax checks for `trackC`:** Functions `validate_suricata`, `validate_sigma`, and `validate_yarax` in `bench_suite.py` perform strict structural and YAML validation without invoking external `suricata -T`, `sigma-cli`, or `yr compile` binaries.

## License

MIT License. See [`LICENSE`](LICENSE).
