"""Offline checks for the native / MLX comparison protocol."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inkling_kernels import score, validate_rows
from inkling_profiles import PROFILES, environment, variant


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(name="text", limit=6)]
        self.ref = {"text": [1, 3, 200006]}
        self.row = dict(
            name="text",
            mode="oscilla-hybrid",
            tokens=self.ref["text"],
            nativeBlocks=144,
            seconds=1.2,
            first=0.2,
            visible=0.6,
            peak=1024,
        )

    def check_row(self, key="control", **edits):
        validate_rows(self.tasks, [dict(self.row, **edits)], self.ref, key)

    def test_path_and_lookahead(self):
        self.check_row()
        self.check_row("mlx", mode="mlx", nativeBlocks=0)
        with self.assertRaisesRegex(ValueError, "wrong path"):
            self.check_row("mlx")
        with self.assertRaisesRegex(ValueError, "block count"):
            self.check_row(nativeBlocks=96)
        self.tasks[0]["limit"] = 2
        self.check_row(tokens=[1, 3], nativeBlocks=48)

    def test_reject_mismatch_and_early_stop(self):
        with self.assertRaisesRegex(ValueError, "divergence"):
            self.check_row(tokens=[1, 2, 200006])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check_row(tokens=[1])
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_rows(self.tasks, [], self.ref, "control")

    def test_profiles_isolated(self):
        with patch.dict(
            "os.environ",
            OSC_FUSE="wide",
            OSC_ROWS_q="8",
            OSC_DENSE="q",
            OSC_AUDIT="1",
            VMLX_INKLING2_FUSED_ROUTER="0",
            MLX_MAX_OPS_PER_BUFFER="128",
        ):
            env = environment(variant("mlx"))
            self.assertEqual(env["OSC_INKLING_NATIVE"], "0")
            self.assertEqual(env["OSC_FUSE"], "off")
            self.assertEqual(env["OSC_AUDIT"], "0")
            self.assertEqual(env["OSC_DENSE"], "")
            for key in ("OSC_ROWS_q", "MLX_MAX_OPS_PER_BUFFER", "VMLX_INKLING2_FUSED_ROUTER"):
                self.assertNotIn(key, env)
        self.assertEqual(variant(PROFILES["tuned"])["OSC_DENSE"], "q")
        self.assertNotIn("MLX_MAX_MB_PER_BUFFER", variant(PROFILES["tuned"]))
        trial = variant(PROFILES["large-buffer"])
        self.assertEqual(trial["OSC_ROWS_q"], "8")
        self.assertEqual(trial["OSC_SG_q"], "1")
        self.assertEqual(trial["MLX_MAX_MB_PER_BUFFER"], "1024")
        for invalid in ("control-paired", "mlx-route", "buffer0", "stride-1", "../test"):
            with self.assertRaises(ValueError):
                variant(invalid)

    def test_pooled_rate_skips_one_first_token_per_request(self):
        other = dict(self.row, seconds=3.2)
        stats = score([self.row, other])
        self.assertEqual(stats["tokens"], 6)
        self.assertAlmostEqual(stats["seconds"], 4.4)
        self.assertAlmostEqual(stats["decode_tps"], 1.0)


if __name__ == "__main__":
    unittest.main()
