"""Model-free public fixture joins and deliberate mutations, with no device entry point."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

Q = runpy.run_path(str(Path(__file__).with_name("quality.py")))
PIN = "4"*64


class Digits:
    """Only the public pre-stop decimal tokens and spaces have meaning in these tests."""
    def decode(self, ids, skip_special_tokens=True):
        return "".join(str(x-15) if 15 <= x <= 24 else " " if x == 220 else "!" for x in ids)


def stream(words, stop=True):
    data = [220 if c == " " else int(c)+15 for c in " ".join(words)]
    return (data + ([151645] if stop else []) + [220]*64)[:64]


def set_state(row, digest):
    t = row["turns"][0]
    t["usage"]["cache_sha256"] = digest
    row["snapshots"][1][str(t["slot"])] = digest


def synthetic(refs):
    """Reprice the released five G64 layouts independently. No measured K32 edits are implied."""
    _, read, _ = Q["_index"](Q["CAP"])
    rows = []
    for i, key in enumerate(Q["KEYS"]):
        row = read(f"{i:02}.json")["row"]
        row["plan"] = PIN
        t, call = row["turns"][0], row["admissions"][0]
        for ledger in (t["usage"], call):
            for name, value in ledger.items():
                if name.endswith("_bytes") and name not in ("ceiling_bytes", "page_bytes"):
                    assert value % 46080 == 0
                    ledger[name] = value // 46080 * 48640
        if i < 2:
            anchor = refs["k32"][t["role"]]
            t["ids"] = anchor["ids"][:]
            set_state(row, anchor["cache_sha256"])
        else:
            if i < 4:
                t["ids"] = stream(refs["fixtures"][key]["expected"])
            set_state(row, str(i)*64)
        rows.append(row)
    return rows


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = (Digits(), {})
        cls.refs = Q["controls"](cls.ctx)
        cls.fx = cls.refs["fixtures"]

    def setUp(self):
        self.rows = synthetic(self.refs)

    def review(self, rows=None):
        return Q["review"](self.rows if rows is None else rows, PIN, self.fx, self.ctx, self.refs)

    def test_fresh_ledger_and_parent_joins(self):
        for i, row in enumerate(self.rows):
            result = Q["response"](i, PIN, row, self.fx, self.ctx, self.refs)
            self.assertEqual(set(result), {"served", "scores", "deferred", "forced_ids",
                                           "max_accepted_bytes", "deferred_bytes"})
            self.assertEqual(result["max_accepted_bytes"], (2560 if i == 4 else 32768+2560)*48640)
            self.assertEqual(result["forced_ids"], 256 if i == 4 else 64)
            if i == 4:
                self.assertEqual(result["scores"], {})
        r = self.review()
        self.assertTrue(r["eligible"])
        self.assertEqual(r["forced_ids"], 512)
        self.assertFalse(r["ticket_scored"])
        self.assertEqual(r["strict_stopped"], {"g64": 1, "k32": 4})
        for name, positions, anywhere in (("fresh-a", 0, 2), ("fresh-edited-a", 1, 2), ("fresh-edited-b", 3, 3)):
            old = r["cases"][name]["g64"]
            self.assertFalse(any(old["score"]["correct"].values()))
            self.assertEqual(sum(old["run_position"].values()), positions)
            self.assertEqual(sum(old["anywhere"].values()), anywhere)

    def test_unedited_anchor_rejects_after_stop_and_wrong_cache(self):
        for i in (0, 1):
            row = deepcopy(self.rows[i])
            row["turns"][0]["ids"][63] ^= 1
            with self.assertRaisesRegex(ValueError, "K32 forced"):
                Q["response"](i, PIN, row, self.fx, self.ctx, self.refs)
            row = deepcopy(self.rows[i])
            set_state(row, "7"*64)
            with self.assertRaisesRegex(ValueError, "K32 forced"):
                Q["response"](i, PIN, row, self.fx, self.ctx, self.refs)

    def test_both_edit_misses_are_reported(self):
        for i in (2, 3):
            self.rows[i]["turns"][0]["ids"] = self.refs["g64"][Q["KEYS"][i]]["ids"][:]
        r = self.review()
        self.assertTrue(r["complete"])
        self.assertFalse(r["eligible"])
        self.assertEqual(r["misses"], ["fresh-edited-a", "fresh-edited-b"])
        self.assertEqual(r["agents_measured"], 4)

    def test_no_substring_stale_or_post_stop_credit(self):
        words = self.fx["a1"]["expected"][:]
        words[0] += "0"
        words[1] = self.fx["a0"]["expected"][1]
        ids = stream(words)
        ids[29:35] = stream([self.fx["a1"]["expected"][1]])[:6]
        self.rows[2]["turns"][0]["ids"] = ids
        r = self.review()
        self.assertFalse(r["eligible"])
        k = r["cases"]["fresh-edited-a"]["k32"]
        self.assertTrue(k["obsolete_middle"])
        self.assertFalse(k["anywhere"]["early"])
        self.assertFalse(k["anywhere"]["middle"])

    def test_exact_without_stop_is_a_miss(self):
        self.rows[3]["turns"][0]["ids"] = stream(self.fx["b1"]["expected"], False)
        r = self.review()
        self.assertTrue(r["cases"]["fresh-edited-b"]["k32"]["score"]["exact"])
        self.assertFalse(r["eligible"])
        self.assertEqual(r["misses"], ["fresh-edited-b"])

    def test_foreign_after_stop_or_private_ticket(self):
        for i in (2, 4):
            rows = deepcopy(self.rows)
            rows[i]["turns"][0]["ids"][-6:] = stream([self.fx["b1"]["expected"][3]])[:6]
            with self.assertRaisesRegex(ValueError, "foreign"):
                self.review(rows)

    def test_pending_or_out_of_order(self):
        for n in range(5):
            r = self.review(self.rows[:n])
            self.assertFalse(r["eligible"])
            self.assertEqual(len(r["pending"]), 5-n)
            self.assertEqual(r["agents_measured"], min(n, 4))
        for rows in (self.rows[::-1], self.rows[:2]+self.rows[3:], self.rows+[self.rows[0]]):
            with self.assertRaises(ValueError):
                self.review(rows)

    def test_admission_identity_and_state(self):
        for change in (
            lambda r: r.update(plan="6"*64),
            lambda r: r["admissions"][0].update(chat_reserve_bytes=2560*46080),
            lambda r: r["turns"][0]["usage"].update(reused=16352),
            lambda r: r["turns"][0]["usage"].update(private_bytes=32767*46080),
            lambda r: r["turns"][0].update(prompt_sha256=self.fx["a0"]["prompt_sha256"]),
            lambda r: set_state(r, self.refs["k32"]["a"]["cache_sha256"]),
            lambda r: set_state(r, self.rows[3]["turns"][0]["usage"]["cache_sha256"]),
        ):
            rows = deepcopy(self.rows)
            change(rows[2])
            with self.assertRaises(ValueError):
                self.review(rows)

    def test_immutable_references(self):
        with patch.dict(Q["INDEX"], {Q["CAP"]: "0"*64}):
            with self.assertRaises(ValueError):
                Q["controls"](self.ctx)
        bad = deepcopy(self.refs)
        bad["k32"]["a"]["ids"][63] ^= 1
        with self.assertRaises(ValueError):
            Q["review"](self.rows, PIN, self.fx, self.ctx, bad)
        with self.assertRaises(ValueError):
            Q["review"](self.rows, PIN, dict(self.fx, a1=self.fx["a0"]), self.ctx, self.refs)


if __name__ == "__main__":
    unittest.main()
