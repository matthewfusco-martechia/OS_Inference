"""Offline checks for the native / MLX comparison protocol."""

from pathlib import Path
import sys
from io import BytesIO
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inkling_kernels import quiet_start, score, validate_rows, verify_features
from inkling_profiles import PROFILES, environment, variant
from inkling_trace import compute_intervals, windows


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
            OSC_STEP="compact,join",
            VMLX_INKLING2_FUSED_ROUTER="0",
            MLX_MAX_OPS_PER_BUFFER="128",
        ):
            env = environment(variant("mlx"))
            self.assertEqual(env["OSC_INKLING_NATIVE"], "0")
            self.assertEqual(env["OSC_FUSE"], "off")
            self.assertEqual(env["OSC_AUDIT"], "0")
            self.assertEqual(env["OSC_DENSE"], "")
            for key in (
                "OSC_ROWS_q",
                "MLX_MAX_OPS_PER_BUFFER",
                "VMLX_INKLING2_FUSED_ROUTER",
                "OSC_STEP",
            ):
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

    def test_earlier_tuned_profile_is_reproducible(self):
        prior = variant("tuned")
        self.assertEqual(prior, variant("paired-route-q-q81"))
        self.assertNotIn("OSC_STEP", prior)
        compact = variant(PROFILES["compact"])
        self.assertEqual(variant("compact"), compact)
        self.assertEqual(variant("standard"), variant("control"))
        self.assertEqual(variant("large-buffer"), variant(PROFILES["large-buffer"]))
        self.assertEqual(compact.pop("OSC_STEP"), "compact,depth")
        self.assertEqual(prior, compact)
        current = variant("paired-route-q-q81-compact-join")
        self.assertEqual(current.pop("OSC_STEP"), "compact,join")
        self.assertEqual(prior, current)

    def test_require_all_feature_checks(self):
        counts = dict(compact=48, join=84, split=144, mix=144, depth=285)
        verify_features(counts.keys(), counts, 144)
        for name in counts:
            with self.assertRaisesRegex(ValueError, "incomplete audit for " + name):
                verify_features(counts.keys(), {**counts, name: counts[name] - 1}, 144)

    def test_pooled_rate_skips_one_first_token_per_request(self):
        other = dict(self.row, seconds=3.2)
        stats = score([self.row, other])
        self.assertEqual(stats["tokens"], 6)
        self.assertAlmostEqual(stats["seconds"], 4.4)
        self.assertAlmostEqual(stats["decode_tps"], 1.0)

    @patch("inkling_kernels.time.sleep")
    @patch("inkling_kernels.other_workers", return_value=set())
    @patch("inkling_kernels.sample")
    def test_skip_busy_machine(self, sample, others, _sleep):
        idle = dict(gpu_pct=0, swapout_pages=1)
        sample.side_effect = [dict(idle, gpu_pct=98), idle, idle]
        self.assertEqual(quiet_start(), idle)
        for load in (91, None):
            sample.side_effect = [dict(idle, gpu_pct=load)] * 6
            with self.assertRaisesRegex(ValueError, "Skipping launch"):
                quiet_start()
        sample.side_effect = [dict(idle, swapout_pages=i) for i in range(6)]
        with self.assertRaisesRegex(ValueError, "Skipping launch"):
            quiet_start()
        sample.side_effect = [idle] * 6
        others.return_value = {"BaselineBench"}
        with self.assertRaisesRegex(ValueError, "Skipping launch"):
            quiet_start()

    def test_trace_uses_only_active_compute_and_resolves_references(self):
        trace = b"""<table>
        <row><start-time id="1">0</start-time><duration id="2">1000000000</duration>
        <gpu-channel-name id="3" fmt="Compute"/><gpu-state id="4" fmt="Active"/>
        <process id="5" fmt="Other (2)"/></row>
        <row><start-time ref="1"/><duration ref="2"/><gpu-channel-name ref="3"/>
        <gpu-state ref="4"/><process id="6" fmt="InklingBench (1)"/></row>
        <row><start-time ref="1"/><duration ref="2"/><gpu-channel-name ref="3"/>
        <gpu-state id="7" fmt="Idle"/><process ref="6"/></row></table>"""
        self.assertEqual(compute_intervals(BytesIO(trace)), [(0.0, 1.0)])

    def test_trace_unions_overlaps_and_counts_only_decode(self):
        intervals = [(0, 0.4), (0.25, 0.75), (0.9, 1.0)]
        timing = windows([self.row], intervals, trim=0)["text"]
        self.assertAlmostEqual(timing["gpu_compute_pct"], 85.0)
        self.assertAlmostEqual(timing["compute_ms_per_token"], 425.0)
        self.assertAlmostEqual(timing["gap_ms_per_token"], 75.0)
        with self.assertRaisesRegex(ValueError, "short"):
            windows([self.row], [(0.8, 1.0)])


if __name__ == "__main__":
    unittest.main()
