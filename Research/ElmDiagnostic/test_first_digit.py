"""Separate the published single-code miss from multi-field transfer."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT/"Review/docs/prefill/project-cycle2/evidence/diag-k32-02/verified.json"
PIN = "26c99130ebdf163786e5d279752b4ad837b798d54f521be41635cfe2d1e008cc"


class FirstDigit(unittest.TestCase):
    def setUp(self):
        raw = RESULT.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PIN)
        self.pairs = json.loads(raw)["pairs"]

    def test_original_credit(self):
        self.assertEqual(len(self.pairs), 16)
        for arm, expected in (("control", 12), ("candidate", 15)):
            self.assertEqual(sum(p[arm]["exact"] for p in self.pairs), expected)
        self.assertFalse(any(p["control"]["exact"] and not p["candidate"]["exact"]
                             for p in self.pairs))

    def test_common_opening_error(self):
        pair, = [p for p in self.pairs if not p["candidate"]["exact"]]
        base, candidate = pair["control"], pair["candidate"]
        self.assertEqual(pair["first_changed_index"], 1)
        self.assertEqual(candidate["visible_text"][0], base["visible_text"][0])
        for answer, group, wrong in ((base,"g64",list(range(6))), (candidate,"k32",[0])):
            self.assertEqual(answer["group"], group)
            self.assertEqual(answer["stop_id"], 151645)
            self.assertEqual(answer["visible_ids"], 6)
            self.assertRegex(answer["visible_text"], r"^[0-9]{6}$")
            zipped = zip(answer["visible_text"], answer["expected"]["Elm"], strict=True)
            self.assertEqual([i for i,(x,y) in enumerate(zipped) if x != y], wrong)

    def test_name_and_position(self):
        rows = [p["candidate"] for p in self.pairs if p["candidate"]["document"] == 1]
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({next(iter(row["expected"].values())) for row in rows}), 1)
        self.assertEqual({(r["details"]["station"],r["details"]["position"]):r["exact"]
                          for r in rows}, {("Ash",14050):True, ("Ash",18138):True,
                                          ("Elm",14050):False, ("Elm",18138):True})


if __name__ == "__main__":
    unittest.main()
