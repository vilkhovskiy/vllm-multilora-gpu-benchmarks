#!/usr/bin/env python3
"""Exact zero-PEFT LoRA weight merge into a bfloat16 base checkpoint on CPU.

Uses shard-level safetensors merging directly from a local Hugging Face snapshot so
any architecture (including Qwen3.5 / Qwen3.8, Llama, and MoE models) merges cleanly
with bounded peak RAM while preserving `config.json`, tokenizer files, and chat
templates byte-for-byte.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import time


def compute_lora_scale(cfg: dict) -> float:
    """Compute LoRA scaling factor with guards for unsupported rank/alpha patterns."""
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("Non-empty rank_pattern/alpha_pattern is not supported by merge_lora.py")
    r = float(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r}")
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(r)
    return alpha / r


def resolve_base_key(raw_key: str, shard_keys: set[str]) -> str | None:
    """Map a PEFT safetensors key to the base checkpoint weight key."""
    k = raw_key
    for prefix in ("base_model.model.", "base_model."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    if ".lora_A." in k:
        k = k.split(".lora_A.")[0] + ".weight"
    elif ".lora_B." in k:
        k = k.split(".lora_B.")[0] + ".weight"
    candidates = [k]
    if k.startswith("model.language_model."):
        candidates.append("model." + k[len("model.language_model.") :])
    elif k.startswith("language_model."):
        candidates.append("model." + k)
        candidates.append(k[len("language_model.") :])
    elif k.startswith("model."):
        candidates.append("model.language_model." + k[len("model.") :])
    else:
        candidates.append("model." + k)
        candidates.append("model.language_model." + k)
    for cand in candidates:
        if cand in shard_keys:
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge a PEFT LoRA adapter into a BF16 Hugging Face checkpoint on CPU.")
    parser.add_argument("--base", default="Qwen/Qwen3.5-9B", help="Base model HF repo ID or local directory.")
    parser.add_argument("--adapter", required=True, help="Directory containing adapter_config.json and adapter_model.safetensors.")
    parser.add_argument("--out", required=True, help="Output directory for the merged checkpoint.")
    args = parser.parse_args(argv)

    try:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise SystemExit(
            f"Missing optional merge dependency ({exc.name}). Install with: pip install -e '.[merge]'"
        ) from exc

    t0 = time.perf_counter()
    ad = pathlib.Path(args.adapter)
    cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
    scale = compute_lora_scale(cfg)
    print(f"Base={args.base} Adapter={ad.name} r={cfg['r']} alpha={cfg['lora_alpha']} scale={scale}")

    base_path = pathlib.Path(args.base)
    if not base_path.is_dir():
        base_path = pathlib.Path(snapshot_download(args.base, cache_dir=os.environ.get("HF_HOME")))

    st = load_file(str(ad / "adapter_model.safetensors"), device="cpu")
    raw_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, tensor in st.items():
        if ".lora_A." in k:
            stem = k.split(".lora_A.")[0]
            raw_pairs.setdefault(stem, {})["A"] = tensor
        elif ".lora_B." in k:
            stem = k.split(".lora_B.")[0]
            raw_pairs.setdefault(stem, {})["B"] = tensor
    print(f"Found {len(raw_pairs)} LoRA layer pairs.")

    out_p = pathlib.Path(args.out)
    out_p.mkdir(parents=True, exist_ok=True)

    for item in base_path.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.endswith(".bin"):
            shutil.copy2(item, out_p / item.name)

    index_path = base_path / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx["weight_map"]
        all_base_keys = set(weight_map.keys())
        shard_files = sorted(set(weight_map.values()))
    else:
        single = base_path / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors or index found in {base_path}")
        shard_files = ["model.safetensors"]
        all_base_keys = set(load_file(str(single), device="cpu").keys())

    resolved_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for stem, ab in raw_pairs.items():
        bk = resolve_base_key(stem + ".lora_A.weight", all_base_keys)
        if bk is None:
            raise KeyError(f"Parameter not found in base checkpoint: {stem}")
        resolved_pairs[bk] = ab

    merged = 0
    for sf in shard_files:
        src_shard = base_path / sf
        dst_shard = out_p / sf
        tensors = load_file(str(src_shard), device="cpu")
        touched = False
        with torch.no_grad():
            for bk in list(tensors.keys()):
                if bk not in resolved_pairs:
                    continue
                ab = resolved_pairs[bk]
                w = tensors[bk]
                orig_dtype = w.dtype
                a_mat = ab["A"].to(torch.float32)
                b_mat = ab["B"].to(torch.float32)
                delta = (b_mat @ a_mat) * scale
                tensors[bk] = (w.to(torch.float32) + delta).to(orig_dtype)
                merged += 1
                touched = True
        if touched:
            save_file(tensors, str(dst_shard), metadata={"format": "pt"})
        else:
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            shutil.copy2(src_shard, dst_shard)
        del tensors

    if merged != len(resolved_pairs):
        raise RuntimeError(f"Expected to merge {len(resolved_pairs)} layers, merged {merged}")
    print(f"Merged {merged}/{len(resolved_pairs)} layers into {out_p} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
