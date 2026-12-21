"""Unit tests for the zero-dependency streaming LoRA safetensors auditor."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from multilora_bench import audit_lora as al


def make_safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    header: dict[str, object] = {}
    payload = bytearray()
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload)


class TestAuditLoRA(unittest.TestCase):
    def test_inspect_bytes_nonzero_and_negative_zero(self) -> None:
        zeros = struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)
        nz = struct.pack("<4f", 0.0, 0.5, -0.25, 0.0)
        raw_zero = make_safetensors_bytes({"base_model.model.layers.0.lora_B.weight": ("F32", [2, 2], zeros)})
        raw_nz = make_safetensors_bytes({"base_model.model.language_model.layers.0.lora_B.weight": ("F32", [2, 2], nz)})

        st_zero = al.inspect_safetensors_bytes(raw_zero)
        self.assertEqual(st_zero["lora_b_nonzero_tensors"], 0)
        self.assertEqual(st_zero["lora_b_nonzero_elems"], 0)

        st_nz = al.inspect_safetensors_bytes(raw_nz)
        self.assertEqual(st_nz["lora_b_nonzero_tensors"], 1)
        self.assertEqual(st_nz["lora_b_nonzero_elems"], 2)
        self.assertTrue(st_nz["has_language_model_prefix"])
        self.assertAlmostEqual(st_nz["lora_b_max_abs"], 0.5, places=5)

        neg_zero_bf16 = struct.pack("<2H", 0x8000, 0x0000)
        raw_neg = make_safetensors_bytes({"model.layers.0.lora_B.weight": ("BF16", [1, 2], neg_zero_bf16)})
        self.assertEqual(al.inspect_safetensors_bytes(raw_neg)["lora_b_nonzero_elems"], 0)

        for dtype, neg_raw in (
            ("F64", struct.pack("<2d", -0.0, 0.0)),
            ("F8_E4M3", bytes([0x80, 0x00])),
            ("F8_E5M2", bytes([0x80, 0x00])),
        ):
            raw_nz0 = make_safetensors_bytes({"model.layers.0.lora_B.weight": (dtype, [1, 2], neg_raw)})
            self.assertEqual(al.inspect_safetensors_bytes(raw_nz0)["lora_b_nonzero_elems"], 0, dtype)

    def test_streaming_audit_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # 1. Valid BF16 lora_A and lora_B
            ok_p = d / "ok_bf16.safetensors"
            ok_p.write_bytes(
                make_safetensors_bytes(
                    {
                        "layers.0.lora_A.weight": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x0000)),
                        "layers.0.lora_B.weight": ("BF16", [2], struct.pack("<2H", 0x0000, 0xBF80)),
                    }
                )
            )
            ok, msg = al.audit_lora_safetensors(ok_p, chunk_bytes=2)
            self.assertTrue(ok, msg)
            self.assertEqual(msg, "ok:a=1/1,b=1/1")

            # 2. BF16 negative zero (-0.0 = 0x8000) rejected as all-zero no-op
            neg0_p = d / "neg0_bf16.safetensors"
            neg0_p.write_bytes(
                make_safetensors_bytes(
                    {
                        "layers.0.lora_A.weight": ("BF16", [2], struct.pack("<2H", 0x3F80, 0x3F80)),
                        "layers.0.lora_B.weight": ("BF16", [2], struct.pack("<2H", 0x8000, 0x0000)),
                    }
                )
            )
            ok2, msg2 = al.audit_lora_safetensors(neg0_p)
            self.assertFalse(ok2)
            self.assertIn("all_zero_lora_b", msg2)

            # 3. Partial zero lora_B (1 nonzero, 1 zero) rejected
            part_p = d / "partial_zero_b.safetensors"
            part_p.write_bytes(
                make_safetensors_bytes(
                    {
                        "layers.0.lora_A.weight": ("F32", [1], struct.pack("<f", 1.0)),
                        "layers.0.lora_B.weight": ("F32", [1], struct.pack("<f", 1.0)),
                        "layers.1.lora_B.weight": ("F32", [1], struct.pack("<f", -0.0)),
                    }
                )
            )
            ok3, msg3 = al.audit_lora_safetensors(part_p)
            self.assertFalse(ok3)
            self.assertIn("partial_zero_lora_b:1/2", msg3)

            # 4. Zero lora_A rejected even if lora_B is nonzero
            zero_a_p = d / "zero_a.safetensors"
            zero_a_p.write_bytes(
                make_safetensors_bytes(
                    {
                        "layers.0.lora_A.weight": ("F16", [2], struct.pack("<2H", 0x8000, 0x0000)),
                        "layers.0.lora_B.weight": ("F16", [2], struct.pack("<2H", 0x3C00, 0x0000)),
                    }
                )
            )
            ok4, msg4 = al.audit_lora_safetensors(zero_a_p)
            self.assertFalse(ok4)
            self.assertIn("zero_lora_a:0/1", msg4)

            # 5. NaN / Inf rejected across BF16, F32, F64, F8_E4M3, F8_E5M2
            for dtype, raw_bad in (
                ("BF16", struct.pack("<2H", 0x3F80, 0x7FC0)),
                ("F32", struct.pack("<f", float("inf"))),
                ("F64", struct.pack("<d", float("nan"))),
                ("F8_E4M3", bytes([0x38, 0x7F])),
                ("F8_E5M2", bytes([0x3C, 0x7C])),
            ):
                nan_p = d / f"nan_{dtype}.safetensors"
                nan_p.write_bytes(
                    make_safetensors_bytes(
                        {
                            "layers.0.lora_A.weight": (dtype, [1], raw_bad[: len(raw_bad)]),
                            "layers.0.lora_B.weight": (dtype, [1], raw_bad),
                        }
                    )
                )
                ok_nf, msg_nf = al.audit_lora_safetensors(nan_p)
                self.assertFalse(ok_nf, dtype)
                self.assertIn("nonfinite_value", msg_nf)

            # 6. Paused stub (header_len = 0) and truncated file rejected
            stub_p = d / "paused_stub.safetensors"
            stub_p.write_bytes(b"\x00" * 64)
            ok_stub, msg_stub = al.audit_lora_safetensors(stub_p)
            self.assertFalse(ok_stub)
            self.assertIn("invalid_header_len:0", msg_stub)

            tiny_p = d / "tiny.safetensors"
            tiny_p.write_bytes(b"123")
            self.assertEqual(al.audit_lora_safetensors(tiny_p), (False, "file_too_small"))

            # 7. Reject non-positive chunk_bytes and verify CLI exit codes
            self.assertEqual(al.audit_lora_safetensors(ok_p, chunk_bytes=0), (False, "invalid_chunk_bytes"))
            self.assertEqual(al.main(["--json", str(ok_p)]), 0)
            self.assertEqual(al.main(["--json", str(ok_p), str(neg0_p)]), 1)


if __name__ == "__main__":
    unittest.main()
