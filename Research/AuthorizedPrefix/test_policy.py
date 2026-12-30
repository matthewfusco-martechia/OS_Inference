import json
import sys
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import Binding, Checkpoint, Pool

KEY = Binding("project", 1, "model", "tokenizer", "G64", 4)
DOC = tuple(range(13))
PIN = Checkpoint(KEY, DOC[:12], sha256(b"state").hexdigest(), 16)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.pool = Pool(48, 8)
        self.pool.restore(PIN, KEY, DOC, 12, b"state")

    def hit(self, key=KEY, prompt=DOC, allowed=12):
        ticket, count = self.pool.begin(key, prompt, allowed, 8)
        self.pool.retire(ticket)
        return count

    def test_edits(self):
        for i in range(13):
            edit = DOC[:i] + (99,) + DOC[i+1:]
            for allowed in range(14):
                self.assertEqual(self.hit(prompt=edit, allowed=allowed), min(i, allowed)//4*4)
        self.assertEqual(self.hit(prompt=DOC[:12]), 8)

    def test_no_reuse_control(self):
        for length, width, share in [(8192, 2048, 6144), (32704, 2044, 30660)]:
            key = replace(KEY, width=width)
            ids = tuple(range(length))
            pin = replace(PIN, key=key, ids=ids[:share])
            self.pool.restore(pin, key, ids, share, b"state")
            self.assertEqual(self.hit(key, ids, 0), 0)
            self.assertEqual(self.hit(key, ids, share), share)
            edit = ids[:share-1] + (0,) + ids[share:]
            self.assertEqual(self.hit(key, edit, share), share-width)

    def test_prefer_longest(self):
        short = replace(PIN, ids=DOC[:8], state_digest=sha256(b"short").hexdigest())
        self.pool.restore(short, KEY, DOC, 8, b"short")
        self.assertEqual(self.hit(), 12)
        self.assertEqual(self.pool.charged, 32)
        self.pool.begin(KEY, DOC, 12, 9)
        self.assertEqual(list(self.pool.entries), [PIN])

    def test_isolation(self):
        for field, value in dict(scope="other", generation=2, writer="K32",
                                 width=2, model="other", tokenizer="other").items():
            key = replace(KEY, **{field: value})
            self.assertEqual(self.hit(key), 0)
            with self.assertRaises(ValueError):
                self.pool.restore(PIN, key, DOC, 12, b"state")
        for ids, allowed, state in [(DOC, 11, b"state"), (DOC, 12, b"other"),
                                    ((99,)+DOC[1:], 12, b"state")]:
            with self.assertRaises(ValueError):
                self.pool.restore(PIN, KEY, ids, allowed, state)

    def test_cancel_revoke(self):
        a, _ = self.pool.begin(KEY, DOC, 12, 16)
        b, _ = self.pool.begin(KEY, DOC, 12, 8)
        with self.assertRaises(MemoryError):
            self.pool.begin(KEY, DOC, 0, 1)
        self.pool.revoke(KEY)
        self.assertEqual(self.pool.charged, 40)
        with self.assertRaises(ValueError):
            self.hit()
        self.pool.retire(a)
        self.assertEqual(self.pool.charged, 24)
        with self.assertRaises(KeyError):
            self.pool.retire(a)
        self.pool.retire(b)
        self.assertEqual(self.pool.charged, 0)

    def test_background_regressions(self):
        root = Path(__file__).resolve().parents[2]/"Review/docs/prefill/project-cycle2/evidence"
        for run, failure in [("8192-02", 24), ("32704-01", 15)]:
            data = json.loads((root/f"c-screen-{run}/verified.json").read_text())
            self.assertTrue(data["verified"] and data["complete"])
            runs = data["runs"]
            failures = []
            for i, r in enumerate(runs):
                if r["switches"] != "11":
                    continue
                control, = [x for x in runs if x["switches"] == "10"
                            and x["command"][5:] == r["command"][5:]]
                if 10*r["finish_ns"] > 11*control["finish_ns"]:
                    failures.append(i)
            self.assertEqual(sum(r["switches"] == "11" for r in runs), 8)
            self.assertEqual(failures, [failure])
            if run == "32704-01":
                self.assertEqual(sum(r["tasks"]["agent_a"]["score"]["exact"]
                                     for r in runs if r["loaded"]), 0)


if __name__ == "__main__":
    unittest.main()
