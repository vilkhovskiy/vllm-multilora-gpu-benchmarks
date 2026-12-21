"""Unit tests for benchmark validators, statistics, determinism, merge guards, and worker client."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from multilora_bench import bench_suite as bs
from multilora_bench import merge_lora as ml
from multilora_bench import worker as wk


class TestBenchSuiteAndWorker(unittest.TestCase):
    def test_extract_json_strips_think_and_fences(self) -> None:
        raw = '<think>{"verdict":"WRONG"}</think>\n```json\n{"verdict": "T", "confidence": 0.9}\n```'
        obj = bs.extract_last_json_obj(raw)
        self.assertIsNotNone(obj)
        assert obj is not None
        self.assertEqual(obj["verdict"], "T")

    def test_trackc_validators(self) -> None:
        good = {
            "suricata_rule": 'alert tcp any any -> 198.51.100.0/24 22 (msg:"SSH scan"; sid:9001001; rev:1;)',
            "sigma_rule": "title: Test\nlogsource:\n  product: linux\ndetection:\n  sel:\n    cmd: whoami\n  condition: sel\n",
            "yara_x_rule": 'rule TestRule { strings: $a = "abc" condition: $a }',
            "protected_cidrs_preserved": ["198.51.100.0/24"],
        }
        chk = bs.validate_trackc_item(good, {"sid": 9001001, "cidrs": ["198.51.100.0/24"]})
        self.assertTrue(chk["all_ok"])

        bad = dict(good)
        bad["suricata_rule"] = 'alert tcp any any -> any any (msg:"bad"; sid:123; rev:1;)'
        chk_bad = bs.validate_trackc_item(bad, {"sid": 9001001, "cidrs": ["198.51.100.0/24"]})
        self.assertFalse(chk_bad["suricata_ok"])
        self.assertFalse(chk_bad["all_ok"])

        self.assertFalse(bs.validate_suricata("alert foo (msg:x sid:1;)"))
        self.assertFalse(bs.validate_sigma("not: yaml: [unclosed title: logsource: detection:"))
        self.assertFalse(bs.validate_yarax("my rule is broken { condition: none }"))
        self.assertFalse(bs.validate_yarax("rule EmptyCond { condition: }"))
        self.assertTrue(bs.validate_yarax('rule BracedStr { strings: $a = "{" condition: $a }'))

    def test_wilson_mcnemar_and_determinism(self) -> None:
        lo, hi = bs.wilson_ci_95(40, 40)
        self.assertGreater(lo, 0.90)
        self.assertAlmostEqual(hi, 1.0, places=4)

        mc_same = bs.mcnemar_exact_pvalue([True] * 20, [True] * 20)
        self.assertAlmostEqual(mc_same["p_value"], 1.0)
        mc_diff = bs.mcnemar_exact_pvalue([True] * 12 + [False] * 2, [False] * 12 + [False] * 2)
        self.assertLess(mc_diff["p_value"], 0.001)

        det = wk.analyze_determinism_clean(
            [
                ['{"verdict":"T"}', '{"verdict":"F"}'],
                ['{"verdict":"T"}', '{"verdict":"U"}'],
                ['{"verdict":"T"}', '{"verdict":"F"}'],
            ],
            has_verdict=True,
        )
        self.assertEqual(det["changed_items"], 1)
        self.assertEqual(det["verdict_flip_items"], 1)
        self.assertAlmostEqual(det["exact_match_rate"], 0.5)

        det_no_verdict = wk.analyze_determinism_clean(
            [
                ['{"suricata_rule":"alert tcp any any -> any any (msg:\\"a\\"; sid:1;)"}'],
                ['{"suricata_rule":"alert tcp any any -> any any (msg:\\"b\\"; sid:1;)"}'],
            ],
            has_verdict=False,
        )
        self.assertIsNone(det_no_verdict["verdict_flip_items"])
        self.assertEqual(det_no_verdict["structured_field_flip_items"], 1)

    def test_merge_lora_scale_and_key_resolution(self) -> None:
        self.assertAlmostEqual(ml.compute_lora_scale({"r": 8, "lora_alpha": 16}), 2.0)
        self.assertAlmostEqual(ml.compute_lora_scale({"r": 16, "lora_alpha": 32, "use_rslora": True}), 8.0)
        with self.assertRaises(ValueError):
            ml.compute_lora_scale({"r": 8, "lora_alpha": 16, "rank_pattern": {"q_proj": 4}})
        with self.assertRaises(ValueError):
            ml.compute_lora_scale({"r": 8, "lora_alpha": 16, "alpha_pattern": {"q_proj": 8}})
        self.assertEqual(
            ml.resolve_base_key(
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                {"model.language_model.layers.0.self_attn.q_proj.weight"},
            ),
            "model.language_model.layers.0.self_attn.q_proj.weight",
        )
        # CLI --help must succeed without importing torch/safetensors
        with self.assertRaises(SystemExit) as cm:
            ml.main(["--help"])
        self.assertEqual(cm.exception.code, 0)

    def test_balanced_episodes_and_cost(self) -> None:
        class _FakeTok:
            def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
                return list(range(len(txt.split())))

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(f"tok{i}" for i in ids)

        eps = wk.build_balanced_agent_episodes(
            context_tokens=512,
            shared_prefix_tokens=256,
            num_episodes=4,
            agents=("trackD", "trackC", "trackF", "trackG"),
            system_salt="unit-salt",
            tokenizer=_FakeTok(),
        )
        self.assertEqual(len(eps), 4)
        self.assertIn("[RUN_SALT=unit-salt]", eps[0]["messages"][0]["content"])
        self.assertIn("198.51.100.0/24", eps[1]["messages"][1]["content"])
        self.assertAlmostEqual(bs.cost_per_1m_tokens(4.50, 2021.59), 0.6183, places=4)
        # Distinct seeds must generate distinct synthetic blocks staying in RFC 5737 198.51.100.x
        b42 = bs.make_synthetic_context_block(400, seed_id=42)
        b100 = bs.make_synthetic_context_block(400, seed_id=100)
        self.assertNotEqual(b42, b100)
        self.assertIn("198.51.100.", b42)

    def test_worker_logprobs_ab_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ab.json"
            responses = [
                {
                    "choices": [
                        {
                            "message": {"content": '{"verdict":"benign"}'},
                            "logprobs": {"content": [{"top_logprobs": [{"token": "{", "logprob": -0.2}]}]},
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {"content": '{"verdict":"critical"}'},
                            "logprobs": {"content": [{"top_logprobs": [{"token": "{", "logprob": -4.5}]}]},
                        }
                    ]
                },
            ]
            args = argparse.Namespace(
                base_url="http://127.0.0.1:8000",
                base_model="Qwen/Qwen3.8-27B",
                lora_model="lora_trackD",
                lora_path="",
                out=str(out),
            )
            with mock.patch.object(wk, "_http_post_json", side_effect=responses):
                wk.cmd_logprobs_ab(args)
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(doc["logprobs_diff"])
            self.assertFalse(doc["is_silent_noop"])
            self.assertAlmostEqual(doc["max_shared_logprob_delta"], 4.3, places=3)


if __name__ == "__main__":
    unittest.main()
