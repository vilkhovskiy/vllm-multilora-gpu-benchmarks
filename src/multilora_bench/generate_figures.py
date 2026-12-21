#!/usr/bin/env python3
"""Generate publication-quality Russian PNG charts strictly from verified Round 6 raw JSONs."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from . import bench_suite as bs
from .summarize import resolve_repo_root

ROOT = resolve_repo_root()
RAW_R6 = ROOT / "results" / "r6_rtx_pro_6000"
FIG_DIR = ROOT / "figures"

OD_G4 = 4.50

_PLOTTING_READY = False


def _require_plotting() -> tuple[Any, Any]:
    global _PLOTTING_READY
    try:
        import matplotlib
        import numpy as np
    except ModuleNotFoundError as exc:
        raise SystemExit(
            'Optional plotting dependencies (matplotlib, numpy) are not installed. '
            'Install them with: pip install -e ".[figures]"'
        ) from exc

    if not _PLOTTING_READY:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 10,
                "axes.titlesize": 11.5,
                "axes.titleweight": "bold",
                "axes.labelsize": 10,
                "axes.edgecolor": "#cbd5e1",
                "axes.linewidth": 0.9,
                "axes.grid": True,
                "grid.color": "#e2e8f0",
                "grid.linestyle": "--",
                "grid.linewidth": 0.7,
                "figure.facecolor": "#ffffff",
                "axes.facecolor": "#f8fafc",
                "savefig.dpi": 180,
                "savefig.bbox": "tight",
            }
        )
        _PLOTTING_READY = True
    else:
        import matplotlib.pyplot as plt

    return plt, np


def _load(name: str) -> dict[str, Any]:
    return json.loads((RAW_R6 / name).read_text(encoding="utf-8"))


def make_fig1() -> None:
    plt, np = _require_plotting()
    specs = [
        ("q9b", "bf16_autokv", "Qwen3.5-9B\nBF16 + auto KV", 32, "#2563eb"),
        ("q9b", "bf16_nvfp4kv", "Qwen3.5-9B\nBF16 + NVFP4 KV", 32, "#7c3aed"),
        ("q9b", "fp8_fp8kv", "Qwen3.5-9B\nFP8 + FP8 KV", 32, "#059669"),
        ("q27b", "bf16_autokv", "Qwen3.8-27B\nBF16 + auto KV", 64, "#0284c7"),
        ("q27b", "fp8_fp8kv", "Qwen3.8-27B\nFP8 + FP8 KV", 64, "#ea580c"),
    ]
    labels, drop_c1, drop_c16, dtpot_c1, us_layer, colors = [], [], [], [], [], []
    for mtag, ptag, lab, nlayers, col in specs:
        b1 = _load(f"g4_r6_exp1_{mtag}_{ptag}_base_inlora_c1.json")
        l1 = _load(f"g4_r6_exp1_{mtag}_{ptag}_lora_trackD_c1.json")
        b16 = _load(f"g4_r6_exp1_{mtag}_{ptag}_base_inlora_c16.json")
        l16 = _load(f"g4_r6_exp1_{mtag}_{ptag}_lora_trackD_c16.json")
        labels.append(lab)
        drop_c1.append(abs((l1["output_throughput"] / b1["output_throughput"] - 1.0) * 100.0))
        drop_c16.append(abs((l16["output_throughput"] / b16["output_throughput"] - 1.0) * 100.0))
        dt = l1["median_tpot_ms"] - b1["median_tpot_ms"]
        dtpot_c1.append(dt)
        us_layer.append(dt * 1000.0 / nlayers)
        colors.append(col)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    y = np.arange(len(labels))
    h = 0.36
    b_c1 = ax1.barh(y - h / 2, drop_c1, height=h, color="#2563eb", alpha=0.92, label="C=1 одиночный поток")
    b_c16 = ax1.barh(y + h / 2, drop_c16, height=h, color="#0ea5e9", alpha=0.85, label="C=16 пакетный поток")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_ylim(4.55, -1.05)
    ax1.set_xlabel("Потеря пропускной способности от LoRA r=8, %")
    ax1.set_title("Относительные потери скорости от LoRA (1024/128, без кэша)")
    ax1.set_xlim(0, 21.5)
    ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.8)
    for bar, v in zip(b_c1, drop_c1):
        ax1.text(v + 0.35, bar.get_y() + bar.get_height() / 2, f"-{v:.2f}%", va="center", fontsize=9, fontweight="bold")
    for bar, v in zip(b_c16, drop_c16):
        ax1.text(v + 0.35, bar.get_y() + bar.get_height() / 2, f"-{v:.2f}%", va="center", fontsize=8.5, color="#334155")

    b_dt = ax2.barh(y, dtpot_c1, height=0.56, color=colors, alpha=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Добавка к времени генерации токена ΔTPOT, мс (C=1)")
    ax2.set_title("Послойный инвариант: ~48–49 мкс/слой (32L vs 64L)")
    ax2.set_xlim(0, 5.4)
    for bar, dt, usl in zip(b_dt, dtpot_c1, us_layer):
        ax2.text(
            dt + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"+{dt:.2f} мс  ({usl:.1f} мкс/слой)",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Закон Амдала для LoRA r=8 на RTX PRO 6000 96 GB (Qwen3.5-9B и Qwen3.8-27B, vLLM 0.35.0)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_amdahl_inversion_5gpu.png")
    plt.close(fig)


def make_fig2() -> None:
    plt, np = _require_plotting()
    rows = [
        ("Qwen4-35B-A3B\nNVFP4 Graphs, C=64", _load("g4_r6_exp1_q4moe35b_nvfp4_graphs_c64.json")["output_throughput"], "#059669"),
        ("Qwen3.5-9B FP8\nLoRA r=8, C=64", _load("g4_r6_exp1_q9b_fp8_fp8kv_lora_trackD_c64.json")["output_throughput"], "#10b981"),
        ("Qwen4-35B-A3B\nFP8 Graphs, C=64", _load("g4_r6_exp1_q4moe35b_fp8_graphs_c64.json")["output_throughput"], "#0284c7"),
        ("Qwen4-35B-A3B\nNVFP4 Graphs, C=16", _load("g4_r6_exp1_q4moe35b_nvfp4_graphs_c16.json")["output_throughput"], "#059669"),
        ("Qwen3.5-9B FP8\nLoRA r=8, C=16", _load("g4_r6_exp1_q9b_fp8_fp8kv_lora_trackD_c16.json")["output_throughput"], "#10b981"),
        ("Qwen4-35B-A3B\nFP8 Graphs, C=16", _load("g4_r6_exp1_q4moe35b_fp8_graphs_c16.json")["output_throughput"], "#0284c7"),
        ("Qwen3.5-9B BF16\nLoRA r=8, C=16", _load("g4_r6_exp1_q9b_bf16_autokv_lora_trackD_c16.json")["output_throughput"], "#6366f1"),
        ("Qwen3.8-27B FP8\nLoRA r=8, C=16", _load("g4_r6_exp1_q27b_fp8_fp8kv_lora_trackD_c16.json")["output_throughput"], "#d97706"),
        ("Qwen3.8-27B BF16\nLoRA r=8, C=16", _load("g4_r6_exp1_q27b_bf16_autokv_lora_trackD_c16.json")["output_throughput"], "#dc2626"),
    ]
    labels = [r[0] for r in rows]
    tps_vals = [float(r[1]) for r in rows]
    od_costs = [bs.cost_per_1m_tokens(OD_G4, t) for t in tps_vals]
    cols = [r[2] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))
    y = np.arange(len(rows))
    bars1 = ax1.barh(y, tps_vals, height=0.62, color=cols, alpha=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Выходная скорость, ток/с (онлайн 1024/128, без кэша)")
    ax1.set_title("Скорость: плотные 9B/27B + LoRA против MoE 35B-A3B")
    ax1.set_xlim(0, 2600)
    for bar, v in zip(bars1, tps_vals):
        ax1.text(v + 30, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.8, fontweight="bold")

    b_od = ax2.barh(y, od_costs, height=0.62, color="#475569", alpha=0.9, label="On-Demand ($4.50/ч)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.invert_yaxis()
    ax2.set_xlabel("Цена 1 млн выходных токенов, USD (ниже = лучше)")
    ax2.set_title("Себестоимость 1M токенов, On-Demand ($4.50/ч)")
    ax2.set_xlim(0, 5.8)
    ax2.legend(loc="upper right", frameon=True)
    for bar, v in zip(b_od, od_costs):
        ax2.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"${v:.2f}", va="center", fontsize=8.8, fontweight="bold", color="#334155")

    fig.suptitle(
        "Экономика декабрьских моделей 2026 года на RTX PRO 6000 (ModelOpt NVFP4: +38..41% к FP8 на MoE)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_token_cost_and_rf_tco.png")
    plt.close(fig)


def make_fig3() -> None:
    plt, _ = _require_plotting()
    e9_1x = _load("g4_r6_exp2a_q9b_1x_multilora_fp8_c64.json")["sweeps"]
    e9_mig = _load("g4_r6_exp2c_q9b_4x_mig24_fp8_c64.json")["sweeps"]
    e27_1x = _load("g4_r6_exp2a_q27b_1x_multilora_fp8_c32.json")["sweeps"]
    e27_mig = _load("g4_r6_exp2d_q27b_2x_mig48_multilora_fp8_c32.json")["sweeps"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

    c9 = [s["concurrency"] for s in e9_1x]
    axes[0, 0].plot(c9, [s["out_tok_s"] for s in e9_1x], "o-", color="#2563eb", lw=2.2, label="1× Multi-LoRA FP8")
    axes[0, 0].plot(c9, [s["out_tok_s"] for s in e9_mig], "s--", color="#d97706", lw=2.2, label="MIG 4×1g.24gb FP8")
    axes[0, 0].set_title("Qwen3.5-9B FP8: скорость, ток/с")
    axes[0, 0].set_xlabel("Параллельность C (64 эпизода)")
    axes[0, 0].set_ylabel("Выходная скорость, ток/с")
    axes[0, 0].set_xticks(c9)
    axes[0, 0].legend(frameon=True)

    dec9_1x = [next(iter(s["metrics_by_port"].values()))["srv_decode_tok_s"] for s in e9_1x]
    dec9_mig_min = [min(v["srv_decode_tok_s"] for v in s["metrics_by_port"].values()) for s in e9_mig]
    dec9_mig_max = [max(v["srv_decode_tok_s"] for v in s["metrics_by_port"].values()) for s in e9_mig]
    axes[0, 1].plot(c9, dec9_1x, "o-", color="#2563eb", lw=2.2, label="1× Multi-LoRA (порт 8000)")
    axes[0, 1].plot(c9, dec9_mig_min, "s-", color="#dc2626", lw=2.2, label="MIG4 худший срез (min)")
    axes[0, 1].fill_between(c9, dec9_mig_min, dec9_mig_max, color="#f59e0b", alpha=0.18, label="MIG4 разброс по 4 портам")
    axes[0, 1].axhline(25.0, color="#64748b", ls=":", lw=1.5, label="Порог SLA 25 ток/с")
    axes[0, 1].set_title("Qwen3.5-9B FP8: серверный декод по портам")
    axes[0, 1].set_xlabel("Параллельность C")
    axes[0, 1].set_ylabel("Скорость декодирования, ток/с")
    axes[0, 1].set_xticks(c9)
    axes[0, 1].legend(fontsize=8.5, frameon=True)

    c27 = [s["concurrency"] for s in e27_1x]
    axes[1, 0].plot(c27, [s["out_tok_s"] for s in e27_1x], "o-", color="#059669", lw=2.2, label="1× Multi-LoRA FP8")
    axes[1, 0].plot(c27, [s["out_tok_s"] for s in e27_mig], "s--", color="#dc2626", lw=2.2, label="MIG 2×2g.48gb FP8")
    axes[1, 0].set_title("Qwen3.8-27B FP8: скорость, ток/с")
    axes[1, 0].set_xlabel("Параллельность C (64 эпизода)")
    axes[1, 0].set_ylabel("Выходная скорость, ток/с")
    axes[1, 0].set_xticks(c27)
    axes[1, 0].legend(frameon=True)

    dec27_1x = [next(iter(s["metrics_by_port"].values()))["srv_decode_tok_s"] for s in e27_1x]
    dec27_mig_min = [min(v["srv_decode_tok_s"] for v in s["metrics_by_port"].values()) for s in e27_mig]
    axes[1, 1].plot(c27, dec27_1x, "o-", color="#059669", lw=2.2, label="1× Multi-LoRA FP8 (полные 1.6 ТБ/с)")
    axes[1, 1].plot(c27, dec27_mig_min, "s-", color="#dc2626", lw=2.2, label="MIG 2×2g.48gb FP8 (половина ПСП)")
    axes[1, 1].axhline(25.0, color="#64748b", ls=":", lw=1.5, label="Порог SLA 25 ток/с")
    axes[1, 1].set_title("Qwen3.8-27B FP8: почему MIG 2×2g.48gb даёт 0% SLA")
    axes[1, 1].set_xlabel("Параллельность C")
    axes[1, 1].set_ylabel("Скорость декодирования, ток/с")
    axes[1, 1].set_xticks(c27)
    axes[1, 1].legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        "Сбалансированное размещение 4 агентов безопасности на RTX PRO 6000 96 GB в FP8",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_exp2_3way_multilora_timeslice_mig.png")
    plt.close(fig)


def make_fig4() -> None:
    plt, np = _require_plotting()
    fp8 = _load("g4_r6_exp3_q9b_fp8_fp8kv.json")["sweeps"]
    nv4 = _load("g4_r6_exp3_q9b_bf16_nvfp4kv.json")["sweeps"]

    def extract(sweeps: list[dict[str, Any]]) -> tuple[list[int], list[float], list[float], list[float]]:
        by_ctx: dict[int, dict[str, dict[str, Any]]] = {}
        for s in sweeps:
            by_ctx.setdefault(int(s["context_tokens"]), {})[s["scenario"]] = s
        ctxs = sorted(by_ctx)
        same_t = [by_ctx[c]["same_adapter"]["ttft_p95_s"] for c in ctxs]
        cross_t = [by_ctx[c]["cross_adapter"]["ttft_p95_s"] for c in ctxs]
        same_h = [by_ctx[c]["same_adapter"]["metrics_burst"]["prefix_cache_hit_rate"] * 100.0 for c in ctxs]
        return ctxs, same_t, cross_t, same_h

    c_fp8, s_fp8, x_fp8, h_fp8 = extract(fp8)
    c_nv4, s_nv4, x_nv4, h_nv4 = extract(nv4)
    x = np.arange(len(c_fp8))
    xlabs = [f"{c // 1024}K" for c in c_fp8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    w = 0.35
    b1 = ax1.bar(x - w / 2, s_fp8, width=w, color="#059669", label="same_adapter (один адаптер)")
    b2 = ax1.bar(x + w / 2, x_fp8, width=w, color="#dc2626", label="cross_adapter (hit = 0.00%)")
    ax1.axhline(2.0, color="#475569", ls=":", lw=1.6, label="Лимит SLA TTFT 2.0 с")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabs)
    ax1.set_ylabel("TTFT p95, сек")
    ax1.set_title("FP8 + FP8 KV: штраф изоляции KV-кэша")
    ax1.legend(frameon=True, fontsize=8.8)
    for bar, v in zip(b1, s_fp8):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}с", ha="center", fontsize=8.5, fontweight="bold")
    for bar, v in zip(b2, x_fp8):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}с", ha="center", fontsize=8.5, fontweight="bold", color="#991b1b")

    b3 = ax2.bar(x - w / 2, s_nv4, width=w, color="#7c3aed", label="same_adapter (один адаптер)")
    b4 = ax2.bar(x + w / 2, x_nv4, width=w, color="#ea580c", label="cross_adapter (hit = 0.00%)")
    ax2.axhline(2.0, color="#475569", ls=":", lw=1.6, label="Лимит SLA TTFT 2.0 с")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabs)
    ax2.set_ylabel("TTFT p95, сек")
    ax2.set_title("BF16 + NVFP4 KV: штраф изоляции KV-кэша")
    ax2.legend(frameon=True, fontsize=8.8)
    for bar, v in zip(b3, s_nv4):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}с", ha="center", fontsize=8.5, fontweight="bold")
    for bar, v in zip(b4, x_nv4):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}с", ha="center", fontsize=8.5, fontweight="bold", color="#9a3412")

    fig.suptitle(
        "Изоляция префикс-кэша на гибридной GDN-модели Qwen3.5-9B: cross_adapter hit = 0.00%",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_exp3_prefix_cache_isolation.png")
    plt.close(fig)


def make_fig5() -> None:
    plt, np = _require_plotting()
    mls = [4, 8, 16, 32]
    fp8 = [_load(f"g4_r6_exp4_q9b_vllm_fp8_ml{m}.json") for m in mls]
    bf16 = [_load(f"g4_r6_exp4_q9b_vllm_bf16_ml{m}.json") for m in mls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    x = np.arange(len(mls))
    w = 0.35
    b1 = ax1.bar(x - w / 2, [d["out_tok_s"] for d in fp8], width=w, color="#059669", label="vLLM 0.35.0 FP8")
    b2 = ax1.bar(x + w / 2, [d["out_tok_s"] for d in bf16], width=w, color="#2563eb", label="vLLM 0.35.0 BF16")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"max_loras={m}" for m in mls])
    ax1.set_ylabel("Выходная скорость, ток/с")
    ax1.set_title("32 реальных адаптера Qwen3.5-9B: пропускная способность")
    ax1.set_ylim(0, 1420)
    ax1.legend(loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 20, f"{v:.0f}", ha="center", fontsize=9, fontweight="bold")
    ax1.text(
        0.025,
        0.95,
        "SGLang 1.0.1 (csgmv & triton):\nошибка старта NotImplementedError\nна слое in_proj_z (GDN Qwen3.5)",
        transform=ax1.transAxes,
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef2f2", edgecolor="#ef4444", alpha=0.95),
        color="#991b1b",
    )

    ax2.plot(mls, [d["ttft_p95_s"] for d in fp8], "o-", color="#059669", lw=2.3, label="vLLM FP8 TTFT p95")
    ax2.plot(mls, [d["ttft_p95_s"] for d in bf16], "s--", color="#2563eb", lw=2.3, label="vLLM BF16 TTFT p95")
    ax2.set_xticks(mls)
    ax2.set_ylim(-0.35, 6.5)
    ax2.set_xlabel("Слоты max_loras в GPU-кэше (из 32 активных)")
    ax2.set_ylabel("TTFT p95, сек")
    ax2.set_title("Обвал задержки очередей при росте max_loras")
    ax2.legend(loc="upper right", frameon=True)
    fp8_offsets = [(14, -14), (10, -16), (0, -16), (-6, -15)]
    for m, d, oxy in zip(mls, fp8, fp8_offsets):
        ax2.annotate(f"{d['ttft_p95_s']:.2f}с", (m, d["ttft_p95_s"]), textcoords="offset points", xytext=oxy, ha="center", fontsize=8.8, color="#065f46", fontweight="bold")

    fig.suptitle(
        "Ротация 32 адаптеров Qwen3.5-9B (C=16, 128 запросов, 0 ошибок в vLLM 0.35.0)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_exp4_engines_and_sglang_trap.png")
    plt.close(fig)


def make_fig6() -> None:
    plt, np = _require_plotting()
    e9_auto = _load("g4_r6_exp5_q9b_bf16_autokv.json")
    e9_fp8 = _load("g4_r6_exp5_q9b_fp8_fp8kv.json")
    e9_nv4 = _load("g4_r6_exp5_q9b_bf16_nvfp4kv.json")
    e9_guid = _load("g4_r6_exp5_q9b_fp8_fp8kv_guided_trackC.json")
    m_f = _load("g4_r6_exp5_q9b_merged_trackF_bf16_autokv_nolora.json")
    m_g = _load("g4_r6_exp5_q9b_merged_trackG_bf16_autokv_nolora.json")
    m_d = _load("g4_r6_exp5_q9b_merged_trackD_bf16_autokv_nolora.json")
    m_c = _load("g4_r6_exp5_q9b_merged_trackC_bf16_autokv_nolora.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))

    tasks = [
        ("t3\n(n=48)", "t3", "trackT3", "acc"),
        ("trackF\n(n=181)", "trackF_disjoint181", "trackF", "tier_acc"),
        ("trackG\n(n=64)", "trackG", "trackG", "verdict_acc"),
        ("trackD\n(n=200)", "trackD", "trackD", "acc"),
        ("trackC\n(n=40)", "trackC", "trackC", "all_syntax_rate"),
    ]
    x = np.arange(len(tasks))
    w = 0.25
    v_auto = [e9_auto["scores"][f"{t}::matched_{a}"][m] * 100 for _, t, a, m in tasks]
    v_fp8 = [e9_fp8["scores"][f"{t}::matched_{a}"][m] * 100 for _, t, a, m in tasks]
    v_nv4 = [e9_nv4["scores"][f"{t}::matched_{a}"][m] * 100 for _, t, a, m in tasks]
    ax1.bar(x - w, v_auto, width=w, color="#2563eb", label="BF16 + auto KV")
    ax1.bar(x, v_fp8, width=w, color="#059669", label="FP8 + FP8 KV")
    ax1.bar(x + w, v_nv4, width=w, color="#7c3aed", label="BF16 + NVFP4 KV")
    guid_v = e9_guid["scores"]["trackC::matched_trackC"]["all_syntax_rate"] * 100
    ax1.scatter([4], [guid_v], color="#dc2626", s=95, zorder=5, marker="D", label=f"Guided JSON Schema ({guid_v:.0f}%, p=0.021)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in tasks])
    ax1.set_ylim(45, 118)
    ax1.set_ylabel("Точность / валидность синтаксиса, %")
    ax1.set_title("Качество Qwen3.5-9B (n=533): FP8 стабилен, Guided снизил trackC")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=True)

    dt_labels = ["trackF", "trackG", "trackD", "trackC"]
    det_merged = [
        m_f["determinism"]["trackF_disjoint181::base"]["exact_match_rate"] * 100,
        m_g["determinism"]["trackG::base"]["exact_match_rate"] * 100,
        m_d["determinism"]["trackD::base"]["exact_match_rate"] * 100,
        m_c["determinism"]["trackC::base"]["exact_match_rate"] * 100,
    ]
    det_auto = [
        e9_auto["determinism"]["trackF_disjoint181::matched_trackF"]["exact_match_rate"] * 100,
        e9_auto["determinism"]["trackG::matched_trackG"]["exact_match_rate"] * 100,
        e9_auto["determinism"]["trackD::matched_trackD"]["exact_match_rate"] * 100,
        e9_auto["determinism"]["trackC::matched_trackC"]["exact_match_rate"] * 100,
    ]
    det_fp8 = [
        e9_fp8["determinism"]["trackF_disjoint181::matched_trackF"]["exact_match_rate"] * 100,
        e9_fp8["determinism"]["trackG::matched_trackG"]["exact_match_rate"] * 100,
        e9_fp8["determinism"]["trackD::matched_trackD"]["exact_match_rate"] * 100,
        e9_fp8["determinism"]["trackC::matched_trackC"]["exact_match_rate"] * 100,
    ]
    xd = np.arange(len(dt_labels))
    ax2.bar(xd - w, det_merged, width=w, color="#0f766e", label="Слияние BF16 (enable_lora=False)")
    ax2.bar(xd, det_auto, width=w, color="#2563eb", label="Runtime LoRA BF16 + auto KV")
    ax2.bar(xd + w, det_fp8, width=w, color="#dc2626", label="Runtime LoRA FP8 + FP8 KV")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dt_labels)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Exact Match на 5 повторах при temp=0, % (n=24)")
    ax2.set_title("Детерминизм 5× temp=0: слияние LoRA против FP8")
    ax2.legend(loc="upper center", ncol=1, fontsize=8.2, frameon=True)

    def _fmt_pct(v: float) -> str:
        return f"{v:.0f}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"

    for i, (vm, va, vf) in enumerate(zip(det_merged, det_auto, det_fp8)):
        ax2.text(i - w, vm + 1.8, _fmt_pct(vm), ha="center", fontsize=7.6, fontweight="bold", color="#0f766e")
        ax2.text(i, va + 1.8, _fmt_pct(va), ha="center", fontsize=7.6, color="#1d4ed8")
        ax2.text(i + w, vf + 1.8, _fmt_pct(vf), ha="center", fontsize=7.6, fontweight="bold", color="#b91c1c")

    fig.suptitle(
        "Аудит качества и детерминизма Qwen3.5-9B на RTX PRO 6000 (vLLM 0.35.0)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_exp5_quality_and_determinism.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    global ROOT, RAW_R6, FIG_DIR
    parser = argparse.ArgumentParser(
        prog="multilora-bench-figures",
        description="Regenerate all 6 publication PNG charts directly from raw Round 6 JSONs.",
    )
    parser.add_argument("--root", default=None, help="Repository root containing results/ (defaults to package root or CWD).")
    parser.add_argument("--out-dir", default=None, help="Output directory for PNG charts (defaults to <root>/figures).")
    args = parser.parse_args(argv)
    _require_plotting()

    ROOT = resolve_repo_root(args.root)
    RAW_R6 = ROOT / "results" / "r6_rtx_pro_6000"
    FIG_DIR = pathlib.Path(args.out_dir).expanduser().resolve() if args.out_dir else (ROOT / "figures")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated 6 Round 6 figures in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
