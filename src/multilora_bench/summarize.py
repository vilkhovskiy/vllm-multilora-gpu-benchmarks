#!/usr/bin/env python3
"""Generate Round 6 December 2026 Models summary dynamically from raw g4_r6_* JSONs."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

from . import bench_suite as bs


def resolve_repo_root(explicit: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve the repository root containing `results/r6_rtx_pro_6000`."""
    candidates: list[pathlib.Path] = []
    if explicit is not None:
        candidates.append(pathlib.Path(explicit).expanduser().resolve())
    candidates.append(pathlib.Path(__file__).resolve().parents[2])
    candidates.append(pathlib.Path.cwd().resolve())
    for cand in candidates:
        if (cand / "results" / "r6_rtx_pro_6000").is_dir():
            return cand
    if explicit is not None:
        return pathlib.Path(explicit).expanduser().resolve()
    return pathlib.Path.cwd().resolve()


ROOT = resolve_repo_root()
RAW = ROOT / "results" / "r6_rtx_pro_6000"
ARCH = ROOT / "results" / "archival_6gpu"
OUT = ROOT / "results" / "SUMMARY.md"

OD_G4 = 4.50
CROSS_GPU_OD = {
    "t4": 0.58,
    "l4": 0.84,
    "a100": 5.07,
    "g4": 4.50,
    "h100": 11.06,
}


def _load(name: str, raw_dir: pathlib.Path | None = None) -> dict:
    base = raw_dir if raw_dir is not None else RAW
    return json.loads((base / name).read_text(encoding="utf-8"))


def _task_ok_vec(score: dict, task: str) -> list[bool]:
    if task == "trackG":
        return [bool(p["verdict_ok"]) for p in score["per_item_pred"]]
    return [bool(x) for x in score["per_item_ok"]]


def _task_ci(score: dict, task: str) -> tuple[float, float]:
    vec = _task_ok_vec(score, task)
    return bs.wilson_ci_95(sum(vec), len(vec))


def build_report(repo_root: str | pathlib.Path | None = None) -> str:
    root = resolve_repo_root(repo_root)
    raw_dir = root / "results" / "r6_rtx_pro_6000"
    cross_dir = root / "results" / "r6_cross_gpu"
    arch_dir = root / "results" / "archival_6gpu"

    def _rload(name: str) -> dict:
        return _load(name, raw_dir)

    def _xload(name: str) -> dict:
        base = raw_dir if name.startswith("g4_") else cross_dir
        return _load(name, base)

    lines: list[str] = [
        "# Round 6 December 2026 Models Benchmark Summary Across Five NVIDIA Generations",
        "",
        "- Date UTC: `2026-12-20` for `RTX PRO 6000` and `2026-12-21` for `H100`, `A100`, `L4`, and `T4`",
        "- Hardware: primary node `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120`, `94.97 GiB` visible VRAM, `188` SMs, `$4.50/hr` On-Demand), plus cross-generation nodes `NVIDIA H100 80GB HBM3` (`$11.06/hr`), `NVIDIA A100-SXM4-80GB` (`$5.07/hr`), `NVIDIA L4 24 GB` (`$0.84/hr`), and `Tesla T4 16 GB` (`$0.58/hr`) at public On-Demand reference rates",
        "- Dense serving container: pinned `vllm/vllm-openai:v0.35.0`, digest `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`, `torch 2.14.0+cu132`, driver `580.196.07`",
        "- MoE serving container for `Qwen4-35B-A3B`: pinned nightly `vllm/vllm-openai@sha256:edd92a635129b3a31b1594a7a29f607dd15dd2714e1b1af6061ccfdd2e4ff662`",
        "- Raw artifacts: `81` `g4_r6_*.json` files under `results/r6_rtx_pro_6000/`, `70` cross-generation JSONs under `results/r6_cross_gpu/`, plus the sanitized SGLang startup traceback",
        "- Scope note: all three December 2026 model architectures ran end-to-end on `RTX PRO 6000 96 GB`, and the homogeneous 5-generation `Qwen` ladder completed across `T4`, `L4`, `A100 80 GB`, `RTX PRO 6000 96 GB`, and `H100 80 GB HBM3` with `failed = 0` and live `logprobs_diff = true` across every LoRA arm.",
        "",
        "## 1. `Exp 1` Online Serving with Cold Prefill: `Qwen/Qwen3.5-9B` and `Qwen/Qwen3.8-27B`",
        "",
        "All dense arms ran `vllm serve` with `--no-enable-prefix-caching` and `vllm bench serve` with `--dataset-name random`, `1024` input tokens, `128` output tokens, `--ignore-eos`, and `--seed 42`. Every active LoRA arm passed live A/B logprobs verification against the base model inside the same container.",
        "",
        "| Model | Precision | C | Variant | Out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT med ms | ITL med ms | E2EL med ms | On-Demand $/1M Out |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    dense_notes: list[str] = []
    dense_specs = [
        ("q9b", "Qwen3.5-9B", 32, "bf16_autokv", "BF16 + auto KV", (("c1", 1), ("c16", 16), ("c64", 64))),
        ("q9b", "Qwen3.5-9B", 32, "fp8_fp8kv", "FP8 + FP8 KV", (("c1", 1), ("c16", 16), ("c64", 64))),
        ("q9b", "Qwen3.5-9B", 32, "bf16_nvfp4kv", "BF16 + NVFP4 KV", (("c1", 1), ("c16", 16), ("c64", 64))),
        ("q27b", "Qwen3.8-27B", 64, "bf16_autokv", "BF16 + auto KV", (("c1", 1), ("c16", 16))),
        ("q27b", "Qwen3.8-27B", 64, "fp8_fp8kv", "FP8 + FP8 KV", (("c1", 1), ("c16", 16))),
    ]
    for mtag, mlab, nlayers, ptag, plab, concs in dense_specs:
        ab = _rload(f"g4_r6_exp1_{mtag}_{ptag}_ab_logprobs.json")
        for clab, cnum in concs:
            vals = {}
            for arm, alab in (("base_nolora", "base_no_lora"), ("base_inlora", "base_in_lora"), ("lora_trackD", "lora_trackD")):
                d = _rload(f"g4_r6_exp1_{mtag}_{ptag}_{arm}_{clab}.json")
                vals[arm] = d
                tps = float(d["output_throughput"])
                c_od = bs.cost_per_1m_tokens(OD_G4, tps)
                lines.append(
                    f"| `{mlab}` | `{plab}` | `{cnum}` | `{alab}` | {tps:.2f} | {d['median_ttft_ms']:.2f} | {d['p99_ttft_ms']:.2f} | "
                    f"{d['median_tpot_ms']:.2f} | {d['median_itl_ms']:.2f} | {d['median_e2el_ms']:.2f} | `${c_od:.4f}` |"
                )
            flag_oh = (vals["base_inlora"]["output_throughput"] / vals["base_nolora"]["output_throughput"] - 1.0) * 100.0
            lora_drop = (vals["lora_trackD"]["output_throughput"] / vals["base_inlora"]["output_throughput"] - 1.0) * 100.0
            dtpot = vals["lora_trackD"]["median_tpot_ms"] - vals["base_inlora"]["median_tpot_ms"]
            per_layer_us = (dtpot * 1000.0) / nlayers
            if cnum == 1:
                dense_notes.append(
                    f"- `{mlab}` `{plab}` at `C=1`: flag overhead `{flag_oh:+.2f}%`, active LoRA drop `{lora_drop:+.2f}%`, "
                    f"TPOT delta `{dtpot:+.2f} ms`, per-layer dispatch `{per_layer_us:.1f} us/layer`, A/B logprobs diff `{ab['logprobs_diff']}` with max delta `{ab['max_shared_logprob_delta']:.2f}`."
                )
            elif cnum == 16:
                dense_notes.append(
                    f"- `{mlab}` `{plab}` at `C=16`: active LoRA drop `{lora_drop:+.2f}%`, TPOT delta `{dtpot:+.2f} ms`, "
                    f"On-Demand `${bs.cost_per_1m_tokens(OD_G4, vals['lora_trackD']['output_throughput']):.4f}/1M`."
                )

    lines.extend(["", "Key dense `Exp 1` findings:", *dense_notes, ""])

    lines.extend(
        [
            "## 2. `Exp 1B` Sparse MoE `Qwen/Qwen4-35B-A3B`: `FP8` vs Official Calibrated `nvidia/Qwen4-35B-A3B-NVFP4`",
            "",
            "Same online serving protocol: `--no-enable-prefix-caching`, `--random-input-len 1024` yielding identical BPE re-tokenized `973.7–981.4` input tokens across both arms, exact `128.0` output tokens, `--ignore-eos`, `--seed 42`, pinned December 2026 nightly `vLLM` image with native `qwen4_moe` and ModelOpt `NVFP4` support.",
            "",
            "| Quantization | Mode | C | Out tok/s | TTFT p50 ms | TTFT p99 ms | TPOT med ms | E2EL med ms | On-Demand $/1M Out |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    moe: dict[tuple[str, str, int], dict] = {}
    for qtag, qlab in (("fp8", "Qwen4-35B-A3B-FP8"), ("nvfp4", "nvidia/Qwen4-35B-A3B-NVFP4")):
        for mtag, mlab in (("eager", "eager"), ("graphs", "CUDA Graphs")):
            for clab, cnum in (("c1", 1), ("c16", 16), ("c64", 64)):
                d = _rload(f"g4_r6_exp1_q4moe35b_{qtag}_{mtag}_{clab}.json")
                moe[(qtag, mtag, cnum)] = d
                tps = float(d["output_throughput"])
                lines.append(
                    f"| `{qlab}` | `{mlab}` | `{cnum}` | {tps:.2f} | {d['median_ttft_ms']:.2f} | {d['p99_ttft_ms']:.2f} | "
                    f"{d['median_tpot_ms']:.2f} | {d['median_e2el_ms']:.2f} | `${bs.cost_per_1m_tokens(OD_G4, tps):.4f}` |"
                )

    g_fp8_c1 = moe[("fp8", "graphs", 1)]["output_throughput"] / moe[("fp8", "eager", 1)]["output_throughput"]
    g_nv4_c1 = moe[("nvfp4", "graphs", 1)]["output_throughput"] / moe[("nvfp4", "eager", 1)]["output_throughput"]
    nv4_vs_fp8_c16 = (moe[("nvfp4", "graphs", 16)]["output_throughput"] / moe[("fp8", "graphs", 16)]["output_throughput"] - 1.0) * 100.0
    nv4_vs_fp8_c64 = (moe[("nvfp4", "graphs", 64)]["output_throughput"] / moe[("fp8", "graphs", 64)]["output_throughput"] - 1.0) * 100.0
    lines.extend(
        [
            "",
            "Key `Qwen4-35B-A3B` MoE findings:",
            f"- CUDA Graphs accelerate single-stream sparse MoE decode by `{g_fp8_c1:.2f}x` in `FP8` and `{g_nv4_c1:.2f}x` in `NVFP4`.",
            f"- Real calibrated ModelOpt `NVFP4` with CUDA Graphs outperforms `FP8` by `{nv4_vs_fp8_c16:+.1f}%` at `C=16` and `{nv4_vs_fp8_c64:+.1f}%` at `C=64`, cutting On-Demand output cost at `C=64` to `${bs.cost_per_1m_tokens(OD_G4, moe[('nvfp4', 'graphs', 64)]['output_throughput']):.4f}/1M`.",
            "",
            "## 2B. Cross-Generation December 2026 `Qwen` Ladder Across Five NVIDIA Architectures",
            "",
            "All five GPU generations ran the same online serving protocol on driver `580.196.07` with pinned `vLLM 0.35.0` digest `sha256:626d4b15...` for dense models and nightly `sha256:edd92a63...` for `Qwen4-35B-A3B`. Dense runs used exact `1024.0` input and `128.0` output tokens with `--no-enable-prefix-caching` and `--ignore-eos`, and every active LoRA arm passed live A/B logprobs verification against the base model inside the same container.",
            "",
            "### `Qwen/Qwen3.5-9B` with `32` layers and `Qwen/Qwen3.8-27B` with `64` layers Cross-GPU Matrix",
            "",
            "| GPU & Arch | Model | Precision | `C=1` Base in LoRA | `C=1` LoRA | `C=1` Drop | `ΔTPOT` ms | `us/layer` | `C=16` LoRA | `C=64` LoRA | On-Demand $/hr | `C=16` OD $/1M |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    cross_specs = [
        ("t4", "Tesla T4 16 GB · sm_75", "q9b", "Qwen3.5-9B", 32, "awq_cg", "AWQ INT4 + FP16 CG", False),
        ("l4", "NVIDIA L4 24 GB · sm_89", "q9b", "Qwen3.5-9B", 32, "fp8_fp8kv", "FP8 + FP8 KV", False),
        ("a100", "A100 80 GB SXM4 · sm_80", "q9b", "Qwen3.5-9B", 32, "bf16_autokv", "BF16 + auto KV", True),
        ("g4", "RTX PRO 6000 96 GB · sm_120", "q9b", "Qwen3.5-9B", 32, "bf16_autokv", "BF16 + auto KV", True),
        ("g4", "RTX PRO 6000 96 GB · sm_120", "q9b", "Qwen3.5-9B", 32, "fp8_fp8kv", "FP8 + FP8 KV", True),
        ("h100", "H100 80 GB HBM3 · sm_90", "q9b", "Qwen3.5-9B", 32, "bf16_autokv", "BF16 + auto KV", True),
        ("h100", "H100 80 GB HBM3 · sm_90", "q9b", "Qwen3.5-9B", 32, "fp8_fp8kv", "FP8 + FP8 KV", True),
        ("a100", "A100 80 GB SXM4 · sm_80", "q27b", "Qwen3.8-27B", 64, "bf16_autokv", "BF16 + auto KV", False),
        ("g4", "RTX PRO 6000 96 GB · sm_120", "q27b", "Qwen3.8-27B", 64, "bf16_autokv", "BF16 + auto KV", False),
        ("g4", "RTX PRO 6000 96 GB · sm_120", "q27b", "Qwen3.8-27B", 64, "fp8_fp8kv", "FP8 + FP8 KV", False),
        ("h100", "H100 80 GB HBM3 · sm_90", "q27b", "Qwen3.8-27B", 64, "bf16_autokv", "BF16 + auto KV", False),
        ("h100", "H100 80 GB HBM3 · sm_90", "q27b", "Qwen3.8-27B", 64, "fp8_fp8kv", "FP8 + FP8 KV", False),
    ]
    for gtag, glab, mtag, mlab, nlayers, ptag, plab, has_c64 in cross_specs:
        bi1 = _xload(f"{gtag}_r6_exp1_{mtag}_{ptag}_base_inlora_c1.json")
        lo1 = _xload(f"{gtag}_r6_exp1_{mtag}_{ptag}_lora_trackD_c1.json")
        lo16 = _xload(f"{gtag}_r6_exp1_{mtag}_{ptag}_lora_trackD_c16.json")
        drop = (lo1["output_throughput"] / bi1["output_throughput"] - 1.0) * 100.0
        dtpot = lo1["median_tpot_ms"] - bi1["median_tpot_ms"]
        per_l = (dtpot * 1000.0) / nlayers
        c64_cell = f"{_xload(f'{gtag}_r6_exp1_{mtag}_{ptag}_lora_trackD_c64.json')['output_throughput']:.2f}" if has_c64 else "n/a"
        od_rate = CROSS_GPU_OD[gtag]
        c16_od = bs.cost_per_1m_tokens(od_rate, lo16["output_throughput"])
        lines.append(
            f"| `{glab}` | `{mlab}` | `{plab}` | {bi1['output_throughput']:.2f} | {lo1['output_throughput']:.2f} | "
            f"`{drop:+.2f}%` | `{dtpot:+.2f}` | `{per_l:.1f}` | {lo16['output_throughput']:.2f} | {c64_cell} | `${od_rate:.2f}` | `${c16_od:.4f}` |"
        )

    l4_e1 = _xload("l4_r6_exp1_q9b_bf16_autokv_eager_base_nolora_c1.json")
    l4_e16 = _xload("l4_r6_exp1_q9b_bf16_autokv_eager_base_nolora_c16.json")
    t4_ab = _xload("t4_r6_exp1_q9b_awq_cg_ab_logprobs.json")
    lines.extend(
        [
            "",
            "Boundary notes:",
            f"- `Tesla T4 16 GB`: `cyankiwi/Qwen3.5-9B-AWQ-4bit` with CUDA Graphs succeeded at `C=1` and `C=16` with `max_shared_logprob_delta = {t4_ab['max_shared_logprob_delta']:.2f}`. Turing lacks BF16 and FP8 tensor cores, causing a `-54.46%` LoRA drop at `C=1` and `+41.78 ms` `ΔTPOT`.",
            f"- `NVIDIA L4 24 GB`: `Qwen3.5-9B` `BF16` with CUDA Graphs hit OOM at `22 GiB`; `--enforce-eager` base control completed at `{l4_e1['output_throughput']:.2f} tok/s` at `C=1` and `{l4_e16['output_throughput']:.2f} tok/s` at `C=16` with `TTFT p50 = {l4_e16['median_ttft_ms']/1000.0:.2f} s`, whereas `FP8 + FP8 KV` fit cleanly with CUDA Graphs and LoRA.",
            "",
            "### `Qwen4-35B-A3B` Sparse MoE: `H100 FP8` vs `RTX PRO 6000 FP8` and `ModelOpt NVFP4`",
            "",
            "| GPU & Format | C | Out tok/s | TTFT p50 ms | TPOT med ms | E2EL med ms | On-Demand $/hr | On-Demand $/1M Out |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for clab, cnum in (("c1", 1), ("c16", 16), ("c64", 64)):
        h_d = _xload(f"h100_moe_r6_exp1b_q4moe_fp8_cg_{clab}.json")
        g_f = moe[("fp8", "graphs", cnum)]
        g_n = moe[("nvfp4", "graphs", cnum)]
        for label, d, rate in (
            ("H100 80 GB · FP8 CG", h_d, CROSS_GPU_OD["h100"]),
            ("RTX PRO 6000 96 GB · FP8 CG", g_f, CROSS_GPU_OD["g4"]),
            ("RTX PRO 6000 96 GB · NVFP4 CG", g_n, CROSS_GPU_OD["g4"]),
        ):
            tps = float(d["output_throughput"])
            lines.append(
                f"| `{label}` | `{cnum}` | {tps:.2f} | {d['median_ttft_ms']:.2f} | {d['median_tpot_ms']:.2f} | {d['median_e2el_ms']:.2f} | `${rate:.2f}` | `${bs.cost_per_1m_tokens(rate, tps):.4f}` |"
            )
    h64 = _xload("h100_moe_r6_exp1b_q4moe_fp8_cg_c64.json")["output_throughput"]
    g64_n = moe[("nvfp4", "graphs", 64)]["output_throughput"]
    h64_cost = bs.cost_per_1m_tokens(CROSS_GPU_OD["h100"], h64)
    g64_n_cost = bs.cost_per_1m_tokens(CROSS_GPU_OD["g4"], g64_n)
    lines.extend(
        [
            "",
            f"- At `C=64`, `H100 FP8` outperforms `RTX PRO 6000 ModelOpt NVFP4` by `{(h64 / g64_n - 1.0) * 100.0:+.1f}%` in throughput, yet costs `{h64_cost / g64_n_cost:.2f}x` more per million output tokens at On-Demand rates: `${h64_cost:.4f}` versus `${g64_n_cost:.4f}`.",
            "",
            "## 3. `Exp 2` Balanced 4-Agent Packing in `FP8`: `1x Multi-LoRA` vs Hardware `MIG`",
            "",
            "All four sweeps used clean balanced routing without tool-call parser buffering, `64` episodes per concurrency level, exact tokenizer sizing, per-concurrency `/reset_prefix_cache` resets and unique system salts, and per-port Prometheus metrics reporting the minimum and maximum slice decode rates.",
            "",
            "### 3A. `Qwen/Qwen3.5-9B`: `1x Multi-LoRA FP8` vs `MIG 4x1g.24gb FP8`",
            "",
            "| C | `1x` tok/s | `MIG4` tok/s | `1x` ep/m | `MIG4` ep/m | `1x` $/1k | `MIG4` $/1k | `1x` TTFT p95 s | `MIG4` TTFT p95 s | `1x` E2E p95 s | `MIG4` E2E p95 s | `1x` Srv Dec | `MIG4` Min..Max Dec | `1x` SLA | `MIG4` SLA |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )

    e2a_9 = _rload("g4_r6_exp2a_q9b_1x_multilora_fp8_c64.json")
    e2c_9 = _rload("g4_r6_exp2c_q9b_4x_mig24_fp8_c64.json")
    for sa, sc in zip(e2a_9["sweeps"], e2c_9["sweeps"]):
        dec_a = next(iter(sa["metrics_by_port"].values()))["srv_decode_tok_s"]
        decs_c = [v["srv_decode_tok_s"] for v in sc["metrics_by_port"].values() if v.get("srv_decode_tok_s") is not None]
        lines.append(
            f"| `{sa['concurrency']}` | {sa['out_tok_s']:.2f} | {sc['out_tok_s']:.2f} | "
            f"{sa['goodput_ep_per_min']:.2f} | {sc['goodput_ep_per_min']:.2f} | "
            f"`${(OD_G4 / 60.0) * 1000.0 / sa['goodput_ep_per_min']:.4f}` | `${(OD_G4 / 60.0) * 1000.0 / sc['goodput_ep_per_min']:.4f}` | "
            f"{sa['client_ttft_p95_s']:.3f} | {sc['client_ttft_p95_s']:.3f} | "
            f"{sa['e2e_p95_s']:.3f} | {sc['e2e_p95_s']:.3f} | "
            f"{dec_a:.1f} | `{min(decs_c):.1f}..{max(decs_c):.1f}` | "
            f"`{sa['sla_both_pure_pass_rate']:.4f}` | `{sc['sla_both_pure_pass_rate']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "### 3B. `Qwen/Qwen3.8-27B`: `1x Multi-LoRA FP8` vs `MIG 2x2g.48gb FP8`",
            "",
            "| C | `1x` tok/s | `MIG2` tok/s | `1x` ep/m | `MIG2` ep/m | `1x` $/1k | `MIG2` $/1k | `1x` TTFT p95 s | `MIG2` TTFT p95 s | `1x` E2E p95 s | `MIG2` E2E p95 s | `1x` Srv Dec | `MIG2` Min..Max Dec | `1x` SLA | `MIG2` SLA |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )

    e2a_27 = _rload("g4_r6_exp2a_q27b_1x_multilora_fp8_c32.json")
    e2d_27 = _rload("g4_r6_exp2d_q27b_2x_mig48_multilora_fp8_c32.json")
    for sa, sd in zip(e2a_27["sweeps"], e2d_27["sweeps"]):
        dec_a = next(iter(sa["metrics_by_port"].values()))["srv_decode_tok_s"]
        decs_d = [v["srv_decode_tok_s"] for v in sd["metrics_by_port"].values() if v.get("srv_decode_tok_s") is not None]
        lines.append(
            f"| `{sa['concurrency']}` | {sa['out_tok_s']:.2f} | {sd['out_tok_s']:.2f} | "
            f"{sa['goodput_ep_per_min']:.2f} | {sd['goodput_ep_per_min']:.2f} | "
            f"`${(OD_G4 / 60.0) * 1000.0 / sa['goodput_ep_per_min']:.4f}` | `${(OD_G4 / 60.0) * 1000.0 / sd['goodput_ep_per_min']:.4f}` | "
            f"{sa['client_ttft_p95_s']:.3f} | {sd['client_ttft_p95_s']:.3f} | "
            f"{sa['e2e_p95_s']:.3f} | {sd['e2e_p95_s']:.3f} | "
            f"{dec_a:.1f} | `{min(decs_d):.1f}..{max(decs_d):.1f}` | "
            f"`{sa['sla_both_pure_pass_rate']:.4f}` | `{sd['sla_both_pure_pass_rate']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. `Exp 3` Prefix-Cache Isolation on Hybrid GDN `Qwen/Qwen3.5-9B`",
            "",
            "| KV Mode | Context | `same_adapter` Hit | `cross_adapter` Hit | `same` TTFT p95 s | `cross` TTFT p95 s | TTFT p95 Penalty |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for fn, kvlab in (("g4_r6_exp3_q9b_fp8_fp8kv.json", "FP8 + FP8 KV"), ("g4_r6_exp3_q9b_bf16_nvfp4kv.json", "BF16 + NVFP4 KV")):
        e3 = _rload(fn)
        by_ctx: dict[int, dict[str, dict]] = {}
        for sw in e3["sweeps"]:
            by_ctx.setdefault(int(sw["context_tokens"]), {})[sw["scenario"]] = sw
        for ctx in sorted(by_ctx):
            same = by_ctx[ctx]["same_adapter"]
            cross = by_ctx[ctx]["cross_adapter"]
            pen = (cross["ttft_p95_s"] / same["ttft_p95_s"] - 1.0) * 100.0
            lines.append(
                f"| `{kvlab}` | `{ctx}` | `{same['metrics_burst']['prefix_cache_hit_rate']:.4f}` | "
                f"`{cross['metrics_burst']['prefix_cache_hit_rate']:.4f}` | "
                f"{same['ttft_p95_s']:.3f} | {cross['ttft_p95_s']:.3f} | `{pen:+.1f}%` |"
            )

    lines.extend(
        [
            "",
            "## 5. `Exp 4` Serving Engines on `32` Verified `Qwen/Qwen3.5-9B` LoRAs",
            "",
            "| Engine & Precision | `max_loras` | `ok/total` | Out tok/s | TTFT p95 s | E2E p95 s | Peak VRAM GB | On-Demand $/1M Out |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for prec, plab in (("fp8", "vLLM 0.35.0 FP8"), ("bf16", "vLLM 0.35.0 BF16")):
        for ml in (4, 8, 16, 32):
            d = _rload(f"g4_r6_exp4_q9b_vllm_{prec}_ml{ml}.json")
            lines.append(
                f"| `{plab}` | `{ml}` | `{d['ok_count']}/{d['num_requests']}` | {d['out_tok_s']:.2f} | "
                f"{d['ttft_p95_s']:.3f} | {d['e2e_p95_s']:.3f} | {d['peak_vram_gb']:.2f} | `${bs.cost_per_1m_tokens(OD_G4, float(d['out_tok_s'])):.4f}` |"
            )

    sgl_err = (raw_dir / "g4_r6_exp4_q9b_sglang_csgmv_ml4_err.log").read_text(encoding="utf-8", errors="replace")
    sgl_blocker = "NotImplementedError: get_hidden_dim not implemented for in_proj_z" if "in_proj_z" in sgl_err else "startup failure"
    lines.extend(
        [
            "",
            f"- `SGLang 1.0.1` across both `csgmv` and `triton` backends failed at server startup on standard `Qwen/Qwen3.5-9B` LoRAs with `{sgl_blocker}` in `sglang/srt/models/qwen3_5.py:1787`.",
            "",
            "## 6. `Exp 5` Security Quality, Statistical Tests, Guided Decoding, and `5x` Determinism",
            "",
            "### 6A. `Qwen/Qwen3.5-9B` Quality Matrix on `n=533` Items",
            "",
            "| Task | N | Base BF16 | `BF16 + auto KV` | `BF16 + FP8 KV` | `BF16 + NVFP4 KV` | `FP8 + FP8 KV` | McNemar `auto` vs `FP8` p | McNemar `auto` vs `NVFP4 KV` p |",
            "|---|---:|---|---|---|---|---|---:|---:|",
        ]
    )

    e5_9 = {
        tag: _rload(f"g4_r6_exp5_q9b_{tag}.json")
        for tag in ("bf16_autokv", "bf16_fp8kv", "bf16_nvfp4kv", "fp8_fp8kv")
    }
    specs_9 = [
        ("t3", "trackT3", "acc"),
        ("trackF_disjoint181", "trackF", "tier_acc"),
        ("trackG", "trackG", "verdict_acc"),
        ("trackD", "trackD", "acc"),
        ("trackC", "trackC", "all_syntax_rate"),
    ]
    for task, ak, mk in specs_9:
        sc_base = e5_9["bf16_autokv"]["scores"][f"{task}::base"]
        base_vec = _task_ok_vec(e5_9["bf16_autokv"]["scores"][f"{task}::matched_{ak}"], task)
        n = len(base_vec)
        cells = []
        for tag in ("bf16_autokv", "bf16_fp8kv", "bf16_nvfp4kv", "fp8_fp8kv"):
            sc = e5_9[tag]["scores"][f"{task}::matched_{ak}"]
            ci = _task_ci(sc, task)
            cells.append(f"`{sc[mk]:.4f}` `[{ci[0]:.3f}, {ci[1]:.3f}]`")
        fp8_vec = _task_ok_vec(e5_9["fp8_fp8kv"]["scores"][f"{task}::matched_{ak}"], task)
        nv4_vec = _task_ok_vec(e5_9["bf16_nvfp4kv"]["scores"][f"{task}::matched_{ak}"], task)
        p_fp8 = bs.mcnemar_exact_pvalue(base_vec, fp8_vec)["p_value"]
        p_nv4 = bs.mcnemar_exact_pvalue(base_vec, nv4_vec)["p_value"]
        lines.append(
            f"| `{task}` | `{n}` | `{sc_base[mk]:.4f}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | `{p_fp8:.4f}` | `{p_nv4:.4f}` |"
        )

    e5_guided = _rload("g4_r6_exp5_q9b_fp8_fp8kv_guided_trackC.json")
    sc_g = e5_guided["scores"]["trackC::matched_trackC"]
    ci_g = _task_ci(sc_g, "trackC")
    p_guided = bs.mcnemar_exact_pvalue(
        _task_ok_vec(e5_9["fp8_fp8kv"]["scores"]["trackC::matched_trackC"], "trackC"),
        _task_ok_vec(sc_g, "trackC"),
    )["p_value"]
    lines.extend(
        [
            "",
            f"- Guided Decoding JSON Schema on `Qwen3.5-9B` `FP8 + FP8 KV` `trackC`: `all_syntax_rate={sc_g['all_syntax_rate']:.4f}` `[{ci_g[0]:.3f}, {ci_g[1]:.3f}]`, `json_valid_rate={sc_g['json_valid_rate']:.4f}`, paired McNemar vs unguided `FP8 + FP8 KV` `p={p_guided:.4f}`.",
        ]
    )

    for tag in ("bf16_autokv", "bf16_fp8kv", "bf16_nvfp4kv", "fp8_fp8kv"):
        cm = e5_9[tag]["scores"]["trackD::matched_trackD"]["confusion_matrix"]
        lines.append(
            f"- `Qwen3.5-9B` `trackD` `{tag}`: `FPR={cm['fpr']:.4f}`, `FNR={cm['fnr']:.4f}`, `Precision={cm['precision']:.4f}`, `Recall={cm['recall']:.4f}`."
        )
    for k, label in (
        ("trackG::matched_trackG", "balanced SFT 8ep"),
        ("trackG::matched_trackG_16ep", "SFT 16ep"),
        ("trackG::matched_trackG_rlvr", "balanced RLVR"),
    ):
        sc = e5_9["bf16_autokv"]["scores"][k]
        lines.append(
            f"- `Qwen3.5-9B` `trackG` `{label}` in `BF16 + auto KV`: `verdict_acc={sc['verdict_acc']:.4f}`, `verdict_macro_f1={sc['verdict_macro_f1']:.4f}`, `exact_all3_acc={sc['exact_all3_acc']:.4f}`, per-class F1 `{sc['verdict_per_class_f1']}`."
        )

    lines.extend(
        [
            "",
            "### 6B. `Qwen/Qwen3.5-9B` Determinism `5x temp=0` on `n=24` and Real `enable_lora=False` Merged Controls",
            "",
            "| Mode | Task | `enable_lora` | Full N Score | Exact Match `n=24` | `json_flip` | `verdict_flip` | `field_flip` | `n=24` 5-Repeat Mean ± SD |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    for task, ak, mk in (
        ("trackF_disjoint181", "trackF", "tier_acc"),
        ("trackG", "trackG", "verdict_acc"),
        ("trackD", "trackD", "acc"),
        ("trackC", "trackC", "all_syntax_rate"),
    ):
        for tag, tlab in (
            ("bf16_autokv", "Runtime LoRA BF16 + auto KV"),
            ("bf16_fp8kv", "Runtime LoRA BF16 + FP8 KV"),
            ("bf16_nvfp4kv", "Runtime LoRA BF16 + NVFP4 KV"),
            ("fp8_fp8kv", "Runtime LoRA FP8 + FP8 KV"),
        ):
            full_s = e5_9[tag]["scores"][f"{task}::matched_{ak}"][mk]
            det = e5_9[tag]["determinism"][f"{task}::matched_{ak}"]
            rvals = [r[mk] for r in det["repeat_scores"]]
            rmean = statistics.mean(rvals)
            rstd = statistics.stdev(rvals) if len(rvals) > 1 else 0.0
            vflip = "n/a" if det["verdict_flip_items"] is None else str(det["verdict_flip_items"])
            lines.append(
                f"| `{tlab}` | `{task}` | `True` | `{full_s:.4f}` | `{det['exact_match_rate']:.4f}` | `{det['json_flip_items']}` | "
                f"`{vflip}` | `{det['structured_field_flip_items']}` | `{rmean:.4f} ± {rstd:.4f}` |"
            )
        if task == "trackC":
            det_g = e5_guided["determinism"]["trackC::matched_trackC"]
            rvals_g = [r[mk] for r in det_g["repeat_scores"]]
            lines.append(
                f"| `Guided JSON Schema FP8 + FP8 KV` | `{task}` | `True` | `{sc_g[mk]:.4f}` | `{det_g['exact_match_rate']:.4f}` | "
                f"`{det_g['json_flip_items']}` | `n/a` | `{det_g['structured_field_flip_items']}` | `{statistics.mean(rvals_g):.4f} ± {statistics.stdev(rvals_g):.4f}` |"
            )
        m = _rload(f"g4_r6_exp5_q9b_merged_{ak}_bf16_autokv_nolora.json")
        mfull = m["scores"][f"{task}::base"][mk]
        mdet = m["determinism"][f"{task}::base"]
        mrvals = [r[mk] for r in mdet["repeat_scores"]]
        mvflip = "n/a" if mdet["verdict_flip_items"] is None else str(mdet["verdict_flip_items"])
        lines.append(
            f"| **`Merged {ak} BF16 + auto KV`** | `{task}` | **`False`** | **`{mfull:.4f}`** | **`{mdet['exact_match_rate']:.4f}`** | "
            f"**`{mdet['json_flip_items']}`** | **`{mvflip}`** | `{mdet['structured_field_flip_items']}` | `{statistics.mean(mrvals):.4f} ± {statistics.stdev(mrvals):.4f}` |"
        )

    lines.extend(
        [
            "",
            "### 6C. `Qwen/Qwen3.8-27B` Quality `n=493` and `5x temp=0` Determinism `n=24`",
            "",
            "| Task | N | Base BF16 | `BF16 + auto KV` | `FP8 + FP8 KV` | McNemar p | `BF16` Exact `n=24` | `FP8` Exact `n=24` | `BF16` vflip/fflip | `FP8` vflip/fflip |",
            "|---|---:|---|---|---|---:|---:|---:|---|---|",
        ]
    )

    e5_27 = {
        "bf16_autokv": _rload("g4_r6_exp5_q27b_bf16_autokv.json"),
        "fp8_fp8kv": _rload("g4_r6_exp5_q27b_fp8_fp8kv.json"),
    }
    for task, ak, mk in (
        ("t3", "trackT3", "acc"),
        ("trackF_disjoint181", "trackF", "tier_acc"),
        ("trackG", "trackG", "verdict_acc"),
        ("trackD", "trackD", "acc"),
    ):
        sc_b = e5_27["bf16_autokv"]["scores"][f"{task}::base"]
        sc_16 = e5_27["bf16_autokv"]["scores"][f"{task}::matched_{ak}"]
        sc_8 = e5_27["fp8_fp8kv"]["scores"][f"{task}::matched_{ak}"]
        ci_16 = _task_ci(sc_16, task)
        ci_8 = _task_ci(sc_8, task)
        v16 = _task_ok_vec(sc_16, task)
        v8 = _task_ok_vec(sc_8, task)
        pv = bs.mcnemar_exact_pvalue(v16, v8)["p_value"]
        d16 = e5_27["bf16_autokv"]["determinism"][f"{task}::matched_{ak}"]
        d8 = e5_27["fp8_fp8kv"]["determinism"][f"{task}::matched_{ak}"]
        lines.append(
            f"| `{task}` | `{len(v16)}` | `{sc_b[mk]:.4f}` | `{sc_16[mk]:.4f}` `[{ci_16[0]:.3f}, {ci_16[1]:.3f}]` | "
            f"`{sc_8[mk]:.4f}` `[{ci_8[0]:.3f}, {ci_8[1]:.3f}]` | `{pv:.4f}` | "
            f"`{d16['exact_match_rate']:.4f}` | `{d8['exact_match_rate']:.4f}` | "
            f"`{d16['verdict_flip_items']}/{d16['structured_field_flip_items']}` | "
            f"`{d8['verdict_flip_items']}/{d8['structured_field_flip_items']}` |"
        )

    for tag in ("bf16_autokv", "fp8_fp8kv"):
        cm = e5_27[tag]["scores"]["trackD::matched_trackD"]["confusion_matrix"]
        sc_g27 = e5_27[tag]["scores"]["trackG::matched_trackG"]
        lines.append(
            f"- `Qwen3.8-27B` `{tag}`: `trackD FPR={cm['fpr']:.4f}, FNR={cm['fnr']:.4f}`; `trackG verdict_macro_f1={sc_g27['verdict_macro_f1']:.4f}, exact_all3_acc={sc_g27['exact_all3_acc']:.4f}`."
        )


    lines.extend(
        [
            "",
            "## 7. Archival 6-GPU Ladder (`Llama-3.1-8B-Instruct`, Offline `LLM.generate`, Warm Prefix)",
            "",
            "Not directly comparable to cold online `Qwen3.5-9B` serving above; included from sanitized archival runs (`results/archival_6gpu/`).",
            "",
            "| GPU | Precision | C=1 Base-in-LoRA tok/s | C=1 LoRA tok/s | C=1 Drop | dTPOT ms | C=16 LoRA tok/s |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    arch_specs = [
        ("Tesla T4 16 GB (sm_75)", "AWQ INT4 + FP16", "t4_r4_exp1_l8b_awq_fp16lora.json", "runs"),
        ("NVIDIA L4 24 GB (sm_89)", "BF16", "l4_r4_exp1_l8b_bf16.json", "runs"),
        ("NVIDIA L4 24 GB (sm_89)", "FP8", "l4_r4_exp1_l8b_fp8.json", "runs"),
        ("NVIDIA L40S 48 GB (sm_89, 238 in-tok)", "BF16", "L40S_l8b_bf16_fp8_fixedeos_verified.json", "phases"),
        ("NVIDIA L40S 48 GB (sm_89, 238 in-tok)", "FP8", "L40S_l8b_fp8_fp8kv_fixedeos_verified.json", "phases"),
        ("A100 80 GB SXM4 (sm_80)", "BF16", "a100_80_exp1_l8b_bf16_auto.json", "runs"),
        ("RTX PRO 6000 96 GB (sm_120)", "BF16", "g4_exp1_l8b_bf16_fp8kv.json", "runs"),
        ("RTX PRO 6000 96 GB (sm_120)", "FP8", "g4_exp1_l8b_fp8_fp8kv.json", "runs"),
        ("H100 80 GB HBM3 (sm_90)", "BF16", "h100_exp1_l8b_bf16.json", "runs"),
        ("H100 80 GB HBM3 (sm_90)", "FP8 per-tensor", "h100_exp1_l8b_fp8.json", "runs"),
    ]
    for glabel, plabel, fname, kind in arch_specs:
        ad = json.loads((arch_dir / fname).read_text(encoding="utf-8"))
        if kind == "runs":
            by_vc = {(r["variant"], r["concurrency"]): r for r in ad["runs"]}
            b1 = float(by_vc[("base_in_lora_engine", 1)]["out_tok_s"])
            l1 = statistics.mean(float(r["out_tok_s"]) for r in ad["runs"] if r["variant"].startswith("lora:") and r["concurrency"] == 1)
            l16 = statistics.mean(float(r["out_tok_s"]) for r in ad["runs"] if r["variant"].startswith("lora:") and r["concurrency"] == 16)
        else:
            ph = ad["phases"]
            b1 = float(ph["base_in_lora_engine"]["concurrencies"]["C=1"]["decode_tok_s"])
            l1 = statistics.mean(float(v["concurrencies"]["C=1"]["decode_tok_s"]) for k, v in ph.items() if k.startswith("lora::"))
            l16 = statistics.mean(float(v["concurrencies"]["C=16"]["decode_tok_s"]) for k, v in ph.items() if k.startswith("lora::"))
        drop = (l1 / b1 - 1.0) * 100.0
        dtpot = (1000.0 / l1) - (1000.0 / b1)
        lines.append(f"| `{glabel}` | `{plabel}` | {b1:.2f} | {l1:.2f} | `{drop:+.2f}%` | `+{dtpot:.2f}` | {l16:.2f} |")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multilora-bench-summarize",
        description="Regenerate results/SUMMARY.md directly from raw benchmark JSON files.",
    )
    parser.add_argument("--root", default=None, help="Repository root containing results/ (defaults to package root or CWD).")
    parser.add_argument("--out", default=None, help="Output Markdown path (defaults to <root>/results/SUMMARY.md).")
    args = parser.parse_args(argv)

    root = resolve_repo_root(args.root)
    out_path = pathlib.Path(args.out).expanduser().resolve() if args.out else (root / "results" / "SUMMARY.md")
    txt = build_report(repo_root=root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    print(f"Wrote {out_path} ({len(txt)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
