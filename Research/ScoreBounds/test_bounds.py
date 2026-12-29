"""No temporary files, model, tokenizer or native libraries."""
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("bounds.py")))
score, read, audit = (M[x] for x in ("score", "read", "audit"))


def contender(word, token):
    return dict(bf16=word, score=score(word), id=token)


class Checks(unittest.TestCase):
    def test_thresholds_by_exhaustive_search(self):
        # Vary both endpoints independently across the 32.0 BF16 boundary.
        for lo, hi in ((16887, 16905), (16939, 16957), (16949, 16970), (16895, 16896)):
            for lower in (False, True):
                winner, target = contender(hi, 3), contender(lo, 1 if lower else 4)
                for strict in (False, True):
                    feasible = [(x, y) for x in range(lo, hi+1) for y in range(lo, hi+1)
                                if y > x or (y == x and lower and not strict)]
                    want = dict(steps=min(max(hi-x, y-lo) for x,y in feasible),
                                raw=min(max(score(hi)-score(x), score(y)-score(lo)) for x,y in feasible))
                    self.assertEqual(M["radius"](winner, target, strict), want)

    def test_published(self):
        d = audit(read())
        self.assertEqual((9, 10, 11), tuple(d[k] for k in (
            "necessary_steps_for_both", "necessary_steps_without_ties", "first_protected_flip_possible_at_steps")))
        self.assertEqual(d["value_width_43_raw_deltas"], {"birch":-2.25, "cedar":7.0})
        self.assertEqual(d["decisions"]["sham"][0]["challenger_rank"], 3)
        self.assertEqual(d["decisions"]["sham"][1],
                         dict(index=48, role="downstream", after=42, minimum=None))
        self.assertEqual(d["decisions"]["original"][2]["minimum"]["raw"], 1.75)
        self.assertEqual(d["decisions"]["original"][2]["strict_minimum"]["raw"], 1.875)
        self.assertEqual([sum(r[k] for r in d["official"].values()) for k in
                          ("correct","fields","strict_stopped")], [33,36,3])
        self.assertFalse(d["launch_allowed"])

    def test_cannot_relabel_wrong_history(self):
        doc = read()
        doc["choice-01"]["pairs"][0]["decisions"][1]["prefix"] = "correct"
        with self.assertRaisesRegex(ValueError, "history"):
            audit(doc)

    def test_drift(self):
        for mutate in (
            lambda x: x["choice-01"].update(parent_pin="0"*64),
            lambda x: x["choice-01"]["cases"][1]["state"].update(final_sha256="0"*64),
            lambda x: x["digit-01"]["cases"][0]["token_ids"].__setitem__(63, -1),
            lambda x: x["digit-01"]["cases"][1]["decision"]["cedar"].update(score=50.0),
            lambda x: x["order-01"]["cases"][1].update(correct_positions=8),
            lambda x: x["choice-01"]["pairs"][0]["decisions"][0].update(runner_up_bf16=0),
            lambda x: x["choice-01"].update(assisted=True),
            lambda x: x["k32-02"].update(complete=False),
        ):
            doc = read()
            mutate(doc)
            with self.assertRaises(ValueError):
                audit(doc)

    def test_domain(self):
        for invalid in (0, True, -1, 0x7f80, 0x7fc0, 0x8000):
            with self.assertRaises(ValueError):
                score(invalid)
        with self.assertRaisesRegex(ValueError, "pin"):
            M["pinned"](M["ROOT"]/"Sources/OscillaKernels/Metal/Argmax.metal.swift", "0"*64)

    def test_no_double_count(self):
        d = M["cost"]()
        self.assertEqual(d["extra_mapping"], 77856768)
        self.assertEqual(d["one_chunk"], 5373952)
        self.assertEqual(d["modeled_bytes"]+d["unallocated"], 2560 << 20)
        for n, delta in d["fewer_logical_operand_bytes"].items():
            self.assertEqual(delta, sum(5888*(32704+j+1) for j in range(int(n))))
        self.assertIsNone(d["measured_bytes"])
        self.assertIsNone(d["time_saved"])


if __name__ == "__main__":
    unittest.main()
