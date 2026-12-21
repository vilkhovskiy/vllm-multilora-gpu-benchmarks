#!/usr/bin/env python3
"""Zero-dependency streaming auditor for PEFT LoRA `.safetensors` files.

Verifies 100% of `lora_A` and `lora_B` tensors in bounded memory without
requiring `torch`, `numpy`, or `safetensors`:
- Rejects truncated headers, zero-length paused-stub headers, and out-of-bounds `data_offsets`.
- Masks out the IEEE-754 sign bit so `-0.0` (e.g. `0x8000` in BF16) is treated as zero.
- Rejects `NaN` and `Inf` across `BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, and `F8_E5M2`.
- Fails if any `lora_A` or `lora_B` tensor is all-zero (detecting silent no-op checkpoints).
"""

from __future__ import annotations

import argparse
import array
import json
import math
import pathlib
import struct
import sys
import time
from collections import Counter
from typing import Any

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# dtype -> (array_code, itemsize, abs_mask, nonfinite_mask)
FLOAT_DTYPE_SPEC: dict[str, tuple[str, int, int, int]] = {
    "BF16": ("H", 2, 0x7FFF, 0x7F80),
    "F16": ("H", 2, 0x7FFF, 0x7C00),
    "F32": ("I", 4, 0x7FFFFFFF, 0x7F800000),
    "F64": ("Q", 8, 0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000),
    "F8_E4M3": ("B", 1, 0x7F, 0x7F),
    "F8_E5M2": ("B", 1, 0x7F, 0x7C),
}


def _tensor_stats(buf: bytes, dtype: str, max_elems: int = 0) -> tuple[int, int, float, float]:
    """Compute `(nonzero_count, total_count, sum_sq, max_abs)` for raw tensor bytes."""
    itemsize = DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None or len(buf) == 0:
        return 0, 0, 0.0, 0.0
    total = len(buf) // itemsize
    step_elems = total if max_elems <= 0 else min(total, max_elems)
    nz = 0
    sum_sq = 0.0
    max_abs = 0.0

    if dtype == "BF16":
        for i in range(0, step_elems * 2, 2):
            u16 = struct.unpack_from("<H", buf, i)[0]
            if (u16 & 0x7FFF) != 0:
                nz += 1
                f32 = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
                if math.isfinite(f32):
                    af = abs(f32)
                    sum_sq += f32 * f32
                    if af > max_abs:
                        max_abs = af
    elif dtype == "F16":
        for i in range(0, step_elems * 2, 2):
            f = struct.unpack_from("<e", buf, i)[0]
            if f != 0.0:
                nz += 1
                if math.isfinite(f):
                    af = abs(f)
                    sum_sq += f * f
                    if af > max_abs:
                        max_abs = af
    elif dtype == "F32":
        for i in range(0, step_elems * 4, 4):
            f = struct.unpack_from("<f", buf, i)[0]
            if f != 0.0:
                nz += 1
                if math.isfinite(f):
                    af = abs(f)
                    sum_sq += f * f
                    if af > max_abs:
                        max_abs = af
    elif dtype == "F64":
        for i in range(0, step_elems * 8, 8):
            f = struct.unpack_from("<d", buf, i)[0]
            if f != 0.0:
                nz += 1
                if math.isfinite(f):
                    af = abs(f)
                    sum_sq += f * f
                    if af > max_abs:
                        max_abs = af
    elif dtype in ("F8_E4M3", "F8_E5M2"):
        for i in range(step_elems):
            if (buf[i] & 0x7F) != 0:
                nz += 1
    else:
        for i in range(0, step_elems * itemsize, itemsize):
            chunk = buf[i : i + itemsize]
            if any(chunk):
                nz += 1

    return nz, step_elems, sum_sq, max_abs


def inspect_safetensors_bytes(raw: bytes, max_elems_per_tensor: int = 0) -> dict[str, Any]:
    """Inspect an in-memory `.safetensors` buffer and summarize `lora_A` / `lora_B` tensors."""
    if len(raw) < 8:
        raise ValueError("safetensors buffer too small (< 8 bytes)")
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    if 8 + header_len > len(raw):
        raise ValueError("safetensors header length exceeds buffer size")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len

    total_tensors = 0
    lora_a_tensors = 0
    lora_b_tensors = 0
    lora_b_nonzero_tensors = 0
    lora_b_total_elems = 0
    lora_b_nonzero_elems = 0
    lora_b_sq_norm_sum = 0.0
    lora_b_max_abs = 0.0
    has_language_model_prefix = False
    has_base_model_prefix = False
    has_3d_tensor = False
    has_2d_moe_expert = False
    dtypes: Counter[str] = Counter()
    sample_keys: list[str] = []

    for key, meta in header.items():
        if key == "__metadata__":
            continue
        total_tensors += 1
        if len(sample_keys) < 6:
            sample_keys.append(key)
        dtype = str(meta.get("dtype", ""))
        shape = meta.get("shape", [])
        offsets = meta.get("data_offsets", [0, 0])
        dtypes[dtype] += 1

        if "language_model." in key:
            has_language_model_prefix = True
        if key.startswith("base_model."):
            has_base_model_prefix = True
        if len(shape) >= 3:
            has_3d_tensor = True
        if any(tok in key for tok in ("experts.", "gate_up_proj", "mlp.experts")) and len(shape) == 2:
            has_2d_moe_expert = True

        if "lora_A" in key:
            lora_a_tensors += 1
        if "lora_B" in key:
            lora_b_tensors += 1
            start_off, end_off = int(offsets[0]), int(offsets[1])
            buf = raw[data_start + start_off : data_start + end_off]
            nz_count, tot_count, sq_norm, max_abs = _tensor_stats(buf, dtype, max_elems_per_tensor)
            lora_b_total_elems += tot_count
            lora_b_nonzero_elems += nz_count
            if nz_count > 0:
                lora_b_nonzero_tensors += 1
            lora_b_sq_norm_sum += sq_norm
            if max_abs > lora_b_max_abs:
                lora_b_max_abs = max_abs

    return {
        "total_tensors": total_tensors,
        "dtypes": dict(dtypes),
        "lora_a_tensors": lora_a_tensors,
        "lora_b_tensors": lora_b_tensors,
        "lora_b_nonzero_tensors": lora_b_nonzero_tensors,
        "lora_b_total_elems": lora_b_total_elems,
        "lora_b_nonzero_elems": lora_b_nonzero_elems,
        "lora_b_l2_norm": round(math.sqrt(lora_b_sq_norm_sum), 6),
        "lora_b_max_abs": round(lora_b_max_abs, 6),
        "has_language_model_prefix": has_language_model_prefix,
        "has_base_model_prefix": has_base_model_prefix,
        "has_3d_lora_weight": has_3d_tensor,
        "has_2d_moe_expert": has_2d_moe_expert,
        "sample_keys": sample_keys,
    }


def audit_lora_safetensors(
    path: str | pathlib.Path,
    chunk_bytes: int = 1 << 20,
) -> tuple[bool, str]:
    """Stream-audit 100% of `lora_A` and `lora_B` tensors in a `.safetensors` file.

    Returns `(ok, detail)`. Every `lora_A` and `lora_B` tensor must contain at least
    one finite non-zero element after masking off the IEEE-754 sign bit (`-0.0`), and
    zero `NaN`/`Inf` values anywhere across the scanned tensors.
    """
    if chunk_bytes <= 0:
        return False, "invalid_chunk_bytes"
    p = pathlib.Path(path)
    if not p.is_file():
        return False, "file_not_found"
    file_size = p.stat().st_size
    if file_size < 8:
        return False, "file_too_small"

    with p.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > 100_000_000 or 8 + header_len > file_size:
            return False, f"invalid_header_len:{header_len}"
        try:
            header = json.loads(f.read(header_len).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False, "invalid_json_header"
        if not isinstance(header, dict):
            return False, "invalid_header_type"

        data_start = 8 + header_len
        lora_a_keys = [k for k in header if k != "__metadata__" and "lora_A" in k]
        lora_b_keys = [k for k in header if k != "__metadata__" and "lora_B" in k]
        if not lora_a_keys or not lora_b_keys:
            return False, f"missing_lora_keys:a={len(lora_a_keys)},b={len(lora_b_keys)}"

        def _scan_keys(keys: list[str]) -> tuple[bool, int, str]:
            nonzero = 0
            for key in keys:
                meta = header[key]
                if not isinstance(meta, dict):
                    return False, nonzero, f"invalid_tensor_meta:{key}"
                dtype = str(meta.get("dtype", ""))
                spec = FLOAT_DTYPE_SPEC.get(dtype)
                if spec is None:
                    return False, nonzero, f"unsupported_dtype:{dtype}:{key}"
                arr_code, itemsize, abs_mask, nonfinite_mask = spec
                offsets = meta.get("data_offsets")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    return False, nonzero, f"invalid_offsets:{key}"
                try:
                    start, end = int(offsets[0]), int(offsets[1])
                except (TypeError, ValueError):
                    return False, nonzero, f"invalid_offsets:{key}"
                if start < 0 or end < start or data_start + end > file_size or (end - start) % itemsize != 0:
                    return False, nonzero, f"out_of_bounds_offsets:{key}"

                step = max(itemsize, (chunk_bytes // itemsize) * itemsize)
                f.seek(data_start + start)
                remaining = end - start
                tensor_has_nonzero = False
                while remaining > 0:
                    chunk = f.read(min(step, remaining))
                    if len(chunk) % itemsize != 0 or not chunk:
                        return False, nonzero, f"unexpected_eof:{key}"
                    remaining -= len(chunk)
                    if not any(chunk):
                        continue
                    vals = array.array(arr_code)
                    vals.frombytes(chunk)
                    if sys.byteorder != "little" and itemsize > 1:
                        vals.byteswap()
                    for v in vals:
                        if (v & nonfinite_mask) == nonfinite_mask:
                            return False, nonzero, f"nonfinite_value:{dtype}:{key}"
                        if (v & abs_mask) != 0:
                            tensor_has_nonzero = True
                if tensor_has_nonzero:
                    nonzero += 1
            return True, nonzero, "ok"

        ok_b, nonzero_b, msg_b = _scan_keys(lora_b_keys)
        if not ok_b:
            return False, msg_b
        if nonzero_b == 0:
            return False, f"all_zero_lora_b:0/{len(lora_b_keys)}"
        if nonzero_b != len(lora_b_keys):
            return False, f"partial_zero_lora_b:{nonzero_b}/{len(lora_b_keys)}"

        ok_a, nonzero_a, msg_a = _scan_keys(lora_a_keys)
        if not ok_a:
            return False, msg_a
        if nonzero_a != len(lora_a_keys):
            return False, f"zero_lora_a:{nonzero_a}/{len(lora_a_keys)}"

    return True, f"ok:a={nonzero_a}/{len(lora_a_keys)},b={nonzero_b}/{len(lora_b_keys)}"


def audit_adapter_config(config_path: pathlib.Path) -> list[str]:
    """Check `adapter_config.json` for common vLLM compatibility hazards."""
    warnings: list[str] = []
    if not config_path.is_file():
        return ["missing_adapter_config_json"]
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["invalid_adapter_config_json"]
    if cfg.get("r") == 1:
        warnings.append("rank_1_check_vllm_compatibility")
    if cfg.get("rank_pattern"):
        warnings.append("nonempty_rank_pattern_fold_before_vllm")
    if cfg.get("alpha_pattern"):
        warnings.append("nonempty_alpha_pattern_fold_before_vllm")
    return warnings


def _collect_targets(paths: list[str], max_depth: int = 3) -> list[pathlib.Path]:
    targets: list[pathlib.Path] = []
    for raw in paths:
        p = pathlib.Path(raw)
        if p.is_file():
            targets.append(p)
        elif p.is_dir():
            base_depth = len(p.resolve().parts)
            for candidate in sorted(p.rglob("*.safetensors")):
                if len(candidate.resolve().parts) - base_depth <= max_depth:
                    targets.append(candidate)
        else:
            targets.append(p)
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit-lora-safetensors",
        description="Zero-dependency streaming preflight auditor for PEFT LoRA .safetensors files.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Path(s) to .safetensors file(s) or directories containing LoRA adapters.",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=1 << 20,
        help="Streaming read buffer size in bytes (default: 1 MiB).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum directory recursion depth when a directory is passed (default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_out",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)
    if args.chunk_bytes <= 0:
        parser.error("--chunk-bytes must be a positive integer")

    targets = _collect_targets(args.paths, max_depth=args.max_depth)
    if not targets:
        print("No .safetensors files found.", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    failed = 0
    for target in targets:
        t0 = time.perf_counter()
        ok, detail = audit_lora_safetensors(target, chunk_bytes=args.chunk_bytes)
        elapsed_s = round(time.perf_counter() - t0, 4)
        cfg_warnings = audit_adapter_config(target.parent / "adapter_config.json") if target.is_file() else []
        if not ok:
            failed += 1
        rec = {
            "path": str(target),
            "ok": ok,
            "detail": detail,
            "elapsed_s": elapsed_s,
            "config_warnings": cfg_warnings,
        }
        records.append(rec)
        if not args.json_out:
            status = "PASS" if ok else "FAIL"
            warn_str = f" warnings={cfg_warnings}" if cfg_warnings else ""
            print(f"[{status}] {target} ({elapsed_s:.3f}s) {detail}{warn_str}")

    if args.json_out:
        print(json.dumps({"total": len(records), "failed": failed, "results": records}, indent=2))

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
