"""Corruption tests for the public aggregates and host overlay."""
from hashlib import sha256
from pathlib import Path
import runpy
import unittest


D = Path(__file__).resolve().parent
A = runpy.run_path(str(D / "audit.py"))
L = runpy.run_path(str(D / "links.py"))


class Pairs(unittest.TestCase):
    def setUp(self):
        self.r, self.old, self.contexts = A["evidence"]()
        self.a, self.b = self.r["fresh"]
        self.n = self.r["native"]

    def verdict(self):
        return A["audit"](self.r, self.old, self.contexts)

    def reject(self):
        with self.assertRaises(ValueError):
            self.verdict()

    def test_replay(self):
        r = self.verdict()
        self.assertEqual(r["fresh_blocks"], 48)
        self.assertEqual(r["historical_blocks"], 22)
        self.assertEqual(r["context_words"], 41943040)
        self.assertEqual(r["logical_link_read_bytes"], 1358954496)
        self.assertFalse(r["promoted"])

    def test_original_is_still_a_hold(self):
        self.r["initial"]["decision"] = "exact_boundary"
        self.reject()

    def test_later_failure(self):
        self.b["exits"]["supervisor"] = 1
        self.reject()

    def test_boolean_exit(self):
        self.n["exits"]["reviewer"] = False
        self.reject()

    def test_missing_phase(self):
        self.a["events"].pop(-2)
        self.reject()

    def test_deadline(self):
        e = self.b["events"]
        e[-1][1] = dict(e)["E"] + 10**9 + 1
        self.reject()

    def test_sample_gap(self):
        self.n["sample_ns"][12] += 1500000001
        self.reject()

    def test_sample_ceiling(self):
        self.n["sample_bytes"][4] = 12 << 30
        self.reject()

    def test_swap_at_admission(self):
        self.b["swap_delta"] = [4, 0]
        self.reject()

    def test_unrelated_service(self):
        self.a["source"] = self.r["initial"]["source"]
        self.reject()

    def test_substituted_library(self):
        self.n["libraries"].reverse()
        self.reject()

    def test_crossed_layers(self):
        self.r["fresh"].reverse()
        self.reject()

    def test_crossed_context(self):
        self.b["blocks"][5] = self.a["blocks"][5]
        self.reject()

    def test_inactive_capacity(self):
        self.a["blocks"][23] = self.a["blocks"][11]
        self.reject()

    def test_operands(self):
        self.b["operands"].reverse()
        self.reject()

    def test_earlier_trace(self):
        self.contexts.reverse()
        self.reject()

    def test_false_match(self):
        self.b["changes"] = [dict(field="context")]
        self.reject()

    def test_link_count(self):
        self.r["checks"]["product"] -= 1
        self.reject()

    def test_overclaim(self):
        self.r["claims"]["hidden_truth"] = True
        self.reject()


class Links(unittest.TestCase):
    @staticmethod
    def ledger(values):
        head = "".join(values).encode()
        return head[:64] + sha256(head[128:]).hexdigest().encode() + head[128:]

    def setUp(self):
        self.before = [sha256(str(i).encode()).hexdigest() for i in range(88)]
        self.after = self.before.copy()
        self.targets = tuple(sha256(str(i).encode()).hexdigest() for i in (100, 101))
        self.after[15], self.after[36] = self.targets

    def check(self):
        old, new = map(self.ledger, (self.before, self.after))
        return L["compare"](old, new, old_sha=L["sha"](old), new_sha=L["sha"](new),
                            stock119=self.targets, plain131=self.targets)

    def test_same_chunk(self):
        d = self.check()
        ns = d["nodes"]
        self.assertFalse(d["independent_hidden"])
        self.assertEqual([len(n["roles"]) for n in ns], [7] * 4)
        for k in (0, 1):
            self.assertEqual(ns[k + 2]["source"], ns[k]["fields"]["hidden"])

    def test_operand_drift(self):
        self.after[14] = self.before[13]
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_immutable(self):
        self.after[0] = self.before[1]
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()
