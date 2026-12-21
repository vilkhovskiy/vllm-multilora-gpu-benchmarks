"""Reproducibility integrity and repository sterility gate tests."""

from __future__ import annotations

import ast
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from multilora_bench import generate_figures, summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
R6_DIR = REPO_ROOT / "results" / "r6_rtx_pro_6000"
CROSS_DIR = REPO_ROOT / "results" / "r6_cross_gpu"
ARCH_DIR = REPO_ROOT / "results" / "archival_6gpu"
SUMMARY_PATH = REPO_ROOT / "results" / "SUMMARY.md"


class TestReproducibilityAndSterility(unittest.TestCase):
    def test_raw_json_artifacts_and_summary_sync(self) -> None:
        r6_jsons = sorted(R6_DIR.glob("*.json"))
        self.assertEqual(len(r6_jsons), 81, f"expected 81 Round 6 JSONs, found {len(r6_jsons)}")
        for p in r6_jsons:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, p.name)

        cross_jsons = sorted(CROSS_DIR.glob("*.json"))
        self.assertEqual(len(cross_jsons), 70, f"expected 70 cross-GPU Round 6 JSONs, found {len(cross_jsons)}")
        for p in cross_jsons:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, p.name)

        arch_jsons = sorted(ARCH_DIR.glob("*.json"))
        self.assertEqual(len(arch_jsons), 10, f"expected 10 archival 6-GPU JSONs, found {len(arch_jsons)}")
        for p in arch_jsons:
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, p.name)

        generated = summarize.build_report()
        self.assertTrue(SUMMARY_PATH.is_file(), "results/SUMMARY.md is missing")
        self.assertEqual(SUMMARY_PATH.read_text(encoding="utf-8"), generated)
        self.assertNotIn("in `scripts/reproduce_commands.sh` in `scripts/reproduce_commands.sh`", generated)

        fig_dir = REPO_ROOT / "figures"
        for fig_name in (
            "fig1_amdahl_inversion_5gpu.png",
            "fig2_token_cost_and_rf_tco.png",
            "fig3_exp2_3way_multilora_timeslice_mig.png",
            "fig4_exp3_prefix_cache_isolation.png",
            "fig5_exp4_engines_and_sglang_trap.png",
            "fig6_exp5_quality_and_determinism.png",
        ):
            fp = fig_dir / fig_name
            self.assertTrue(fp.is_file(), f"missing figure {fig_name}")
            self.assertTrue(fp.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"invalid PNG {fig_name}")

        # Spot-check key headline metrics directly in the dynamically generated report
        for token in (
            "2021.59",
            "1436.12",
            "+40.8%",
            "1209.35",
            "477.69",
            "1093.17",
            "0.0000",
            "NotImplementedError: get_hidden_dim not implemented for in_proj_z",
            "0.0213",
            "-30.31%",
            "-52.09%",
            "-54.46%",
            "-29.63%",
            "2618.82",
            "1.90x",
            "cyankiwi/Qwen3.5-9B-AWQ-4bit",
        ):
            self.assertIn(token, generated, f"missing headline metric {token}")

        # Guard against nested/broken backticks inside Markdown table cells
        self.assertIsNone(
            re.search(r"\| `[^`|]*`[^`|]*``", generated),
            "SUMMARY.md contains nested broken backticks in a Markdown table cell",
        )

    def test_repo_sterility_zero_secrets_or_internal_leaks(self) -> None:
        forbidden_patterns: list[tuple[str, re.Pattern[str]]] = [
            ("local_machine_paths", re.compile(r"(?:/Users/|/home/|/mnt/|/root/)[a-zA-Z0-9_.-]+")),
            ("rfc1918_192_ip", re.compile(r"\b192\.168\.\d+\.\d+\b")),
            ("rfc1918_10_ip", re.compile(r"(?<![\d.])10\.\d+\.\d+\.\d+\b")),
            ("rfc1918_172_ip", re.compile(r"(?<![\d.])172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+\b")),
            ("cgnat_ip", re.compile(r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b")),
            (
                "api_tokens",
                re.compile(
                    r"\b(?:sk-[A-Za-z0-9]{12,}|gh[opsu]_[A-Za-z0-9]+|glpat-[A-Za-z0-9_-]+"
                    r"|hf_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b"
                ),
            ),
            ("private_key_block", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
            ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
            ("raw_uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
        ]
        violations: list[str] = []
        skip_dirs = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", "build", "dist"}
        for path in sorted(REPO_ROOT.rglob("*")):
            if any(part in skip_dirs or part.endswith(".egg-info") for part in path.parts):
                continue
            if not path.is_file():
                continue
            if path.suffix in {".png", ".jpg", ".pyc"}:
                continue
            # Do not match our own regex definitions inside this sterility test file
            if path.resolve() == Path(__file__).resolve():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            for name, rx in forbidden_patterns:
                m = rx.search(txt)
                if m:
                    violations.append(f"{path.relative_to(REPO_ROOT)} matched {name}: {m.group(0)!r}")
        self.assertEqual(violations, [], "Sterility violations detected:\n" + "\n".join(violations))

    def test_cli_modules_keep_optional_dependencies_lazy(self) -> None:
        optional_third_party = {"matplotlib", "numpy", "torch", "safetensors", "huggingface_hub", "yaml"}
        src_dir = REPO_ROOT / "src" / "multilora_bench"
        for py_file in sorted(src_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(top, optional_third_party, f"{py_file.name} eagerly imports {top}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    self.assertNotIn(top, optional_third_party, f"{py_file.name} eagerly imports {top}")

        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                generate_figures.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("multilora-bench-figures", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
