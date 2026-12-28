"""Read only the two registered packages. Mutations exist only in memory."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

s = runpy.run_path(str(Path(__file__).with_name("split.py")))


class Join(unittest.TestCase):
    def test_disjoint_gains(self):
        result = s["review"]()
        self.assertEqual(result["all"], dict(frozen=[4, 15, 11, 0], raw_slot=[10, 15, 5, 0],
                                             anywhere=[11, 15, 4, 0]))
        self.assertEqual(result["regions"]["middle"]["anywhere"], [2, 3, 1, 0])
        last = result["documents"]["logbook"]["facts"][-1]
        self.assertEqual((last["label"], last["slot"], last["k32"]), ("Elm", 8, [False] * 3))

    def test_ac_witness(self):
        ac, _, read = s["package"](s["BANK"], "ac-02", "records/plan.json")
        row = read("records/dictionary-original-32704-1.json")["row"]
        args = (ac["variants"]["32704"]["original"], "dictionary", row["seed"],
                row["prompt_sha256"], row["token_ids"], dict(frozen=0, exact=False),
                row["tokens_sha256"])
        for patch in (dict(prompt_sha256="f"*64), dict(cache_bits=8), dict(correct_positions=6),
                      dict(token_ids=row["token_ids"][:-1] + [0])):
            with self.subTest(field=next(iter(patch))), self.assertRaises(ValueError):
                s["witness"](dict(row, **patch), *args)

    def test_first_stop_and_digits(self):
        ac, _, _ = s["package"](s["BANK"], "ac-02", "records/plan.json")
        ns, rr = s["scorers"](ac)
        _, scores, read = s["package"](s["BANK"], "k32-02", "plan.json")
        ids = read("12.result.json")["token_ids"]
        pair = scores["pairs"][6]
        for offset, token, error in ((0, 151645, "first stop"), (0, 24 if ids[0] != 24 else 23, "digits")):
            changed = ids.copy()
            changed[offset] = token
            digest = sha256(json.dumps(changed, separators=(",", ":")).encode()).hexdigest()
            with self.assertRaisesRegex(ValueError, error):
                s["grade"](ns, rr, pair["name"], dict(pair["candidate"], predictions_sha256=digest), changed)


if __name__ == "__main__":
    unittest.main()
