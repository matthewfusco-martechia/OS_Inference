"""Mutation checks for the published aggregate. These tests use no model or raw traces."""

import copy
from pathlib import Path
import runpy
import unittest


A = runpy.run_path(str(Path(__file__).with_name("audit.py")))


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.prior = A["evidence"]()

    def fails(self, path, value):
        d = copy.deepcopy(self.data)
        target = d
        for name in path[:-1]:
            target = target[name]
        target[path[-1]] = value
        with self.assertRaises(ValueError):
            A["audit"](d, self.prior)

    def test_published(self):
        r = A["audit"](self.data, self.prior)
        self.assertEqual(r["active_words"], 1886464)
        self.assertEqual(r["context_words"], 20971520)
        self.assertFalse(r["qualified"])

    def test_eligibility(self):
        for key in ("internal_mlx_trace", "model", "timing", "service", "qualified",
                    "independent_arithmetic_proof", "intermediate_approval"):
            self.fails([key], True)

    def test_different_exits(self):
        for key in self.data["exits"]:
            self.fails(["exits", key], 1)
            self.fails(["exits", key], False)

    def test_preserved_diagnostics(self):
        self.fails(["build", "first_empty_log_check"], 0)
        self.fails(["build", "reviewed_unused_constants"], 8)
        self.fails(["build", "other_log_bytes", 1], 1)

    def test_admission(self):
        for prefix in ([], ["build"]):
            self.fails(prefix + ["cpu", 3, 0], 64)
            self.fails(prefix + ["gpu", 0], 16)
            self.fails(prefix + ["swaps_delta", 0], 1)
        self.fails(["peak_bytes"], 12 << 30)
        self.fails(["events_ns", 1, 1], 1_500_000_001)
        self.fails(["events_ns", -2, 0], "exit")

    def test_fields(self):
        for name, n in self.data["trace"]["active_fields"].items():
            self.fails(["trace", "active_fields", name], n + 1)
            self.fails(["trace", "different", name], 1)
        self.fails(["trace", "first"], [0, 21, 1, "logits", 0])
        self.fails(["trace", "digests", 0], self.data["input"])
        self.fails(["trace", "total_words"], 1886464)

    def test_partial(self):
        self.fails(["unexplained_panels"], 0)
        self.fails(["active_panels"], 18)
        self.fails(["linked_stores"], 131071)
        self.fails(["same_sites"], False)
        self.fails(["different", 1, 0], 1)
        self.fails(["wire", 0], self.data["input"])

    def test_wrong_specialization(self):
        self.fails(["specialization", 3, 1], False)
        self.fails(["specialization", 3, 1], 1)
        self.fails(["heads"], [0, 4, 5, 39])
        self.fails(["params_bytes"], 144)
        self.fails(["shader"], self.prior["shader"])
        self.fails(["host"], self.prior["host"])
