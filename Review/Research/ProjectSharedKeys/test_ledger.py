"""CPU tests. The archived G64 events supply only a receipt-format oracle.

Numerically reprice their row counts in memory. These are never K32 results,
and no assumption about the natural K32 output IDs enters the planner.
"""

import hashlib
import json
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "docs/prefill/project-cycle2/evidence/c-smoke-32704-01"
L = runpy.run_path(str(HERE / "ledger.py"))
plan, verify = L["plan"], L["verify"]


def pinned(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("changed synthetic control")
    return json.loads(raw)


FILES = pinned(ARCHIVE / "index.json",
               "0cae81aa6162869a3478fff980ad5a325dc470c0fc80a8b48adc1f2b714762cf")["files"]


def control(name):
    return pinned(ARCHIVE / "data" / name, FILES[name])


def synthetic(index):
    def reprice(old):
        rows, rem = divmod(old, 46080)
        if rem:
            raise ValueError("non-row control allocation")
        return rows * 48640

    events = control(f"{index:02d}.json")["events"]
    for event in events:
        event["run"] = event["run"].replace("-smoke-", "-sharedk32-")
        event["allocated_bytes"] = reprice(event["allocated_bytes"])
        for part in (event, event["contract"], event["deferral"]):
            if part is not None:
                admission = part["admission"]
                for key in ("held", "candidate", "chunk", "tail", "extra", "peak",
                            "required", "reserve", "paused"):
                    admission[key] = reprice(admission[key])
    return events


class Ledger(unittest.TestCase):
    def test_identical_commands(self):
        expected = control("plan.json")["commands"]
        for command in expected:
            command[1] = command[1].replace("-smoke-", "-sharedk32-")
        self.assertEqual(L["commands"](), expected)

    def test_geometry(self):
        self.assertEqual(L["PLANES"], (64, 8, 8, 64, 4, 4))
        self.assertEqual(L["ROW"], 48640)
        self.assertEqual((L["WIDTH"], L["PUBLIC"], L["MAP_ROWS"]), (2044, 30660, 30720))
        self.assertEqual(L["RESERVE"], 124518400)
        for b in L["PLANES"]:
            self.assertEqual((L["MAP_ROWS"] * 8 * b) % 16384, 0)
        self.assertNotEqual(((L["MAP_ROWS"] - 256) * 8 * 4) % 16384, 0)

    def test_all_charges_and_receipts(self):
        # (retained capacity, highest accepted requirement, denied requirement)
        # in rows. A denied B does not contribute to high-water allocation.
        single, chat = (32768, 35328, 0), (512, 512, 0)
        both = (36352, 38912, 0)
        expected = [single, single, chat] * 2 + [
            both, both, both, (33280, 35328, 68096), both, (36352, 38400, 0),
            (33280, 35840, 68608), both]
        for index, (rows, required, denied) in enumerate(expected):
            with self.subTest(index=index):
                r = verify(index, synthetic(index))
                self.assertEqual(r["peak_rows"], rows)
                self.assertEqual(r["peak_bytes"], rows * 48640)
                self.assertEqual(r["retained_rows"], rows)
                self.assertEqual(r["retained_bytes"], rows * 48640)
                self.assertEqual(r["max_required_bytes"], required * 48640)
                self.assertEqual(r["max_required_rows"], required)
                self.assertLessEqual(required * 48640, 2560 << 20)
                self.assertEqual(r["revoked_after_audit"], index == 8)
                if denied:
                    self.assertEqual(r["denied"]["required"], denied * 48640)
                    self.assertGreater(denied * 48640, 2560 << 20)
                    self.assertEqual(r["retained_slots"], [1, 2])
                else:
                    self.assertIsNone(r["denied"])

    def test_pause_and_resume(self):
        r = plan(7)
        a, b, t = (turn["admission"] for turn in r["turns"])
        self.assertEqual(a["candidate"], 30720 * 48640)
        self.assertEqual(a["chunk"], 2048 * 48640)
        self.assertEqual(a["tail"], 2560 * 48640)
        self.assertEqual(a["extra"], a["candidate"] + a["tail"])
        self.assertEqual(t["paused"], a["extra"])
        self.assertEqual(t["required"], a["extra"] + 512 * 48640)
        self.assertEqual(b["held"], t["required"])
        self.assertEqual(b["candidate"], 0)
        self.assertEqual(r["active_rows"], 35097)
        self.assertEqual(r["active_bytes"], 35097 * 48640)
        # Seven writes follow the first of eight delivered IDs. Resuming at
        # local row 2051 covers the next 56, no extra row for ID 64.
        self.assertEqual(r["resume_private_row"], 2051)
        cursor = 32704 - a["shared_rows"]
        cut = r["resume_private_row"]
        writes = list(range(cursor, cursor + 7)) + list(range(cut, cut + 56))
        self.assertEqual(writes, list(range(2044, 2107)))
        self.assertLess(writes[-1], a["tail"] // 48640)

    def test_natural_is_not_predicted(self):
        self.assertIsNone(plan(10)["active_rows"])
        self.assertEqual(plan(10, [1, 1, 1])["active_rows"], 2 * 32704 - 30660 + 160)
        self.assertEqual(plan(12, [64, 1, 1])["active_rows"], 32704 + 160)
        for index, counts in ((-1, None), (True, None), (14, None), (2, [63]),
                              (3, [True]), (4, [65]), (5, [0]), (6, [64]),
                              (8, [1, 3, 1]), (13, [8, 1, 1])):
            with self.assertRaises(ValueError):
                plan(index, counts)

    def test_corruption(self):
        for i, seq, path, changed in (
            (0, 0, "allocated_bytes", 32768 * 46080),
            (1, 0, "owner_denied", 1),
            (2, 0, "admission.reserve", 0),
            (3, 0, "active_tokens", 32704),
            (4, 0, "ids", [151645, 151645]),
            (5, 0, "prompt_sha256", "f" * 64),
            (6, 0, "admission.candidate", 30660 * 48640),
            (7, 2, "admission.paused", 0),
            (8, None, "contract.revoked_calls", 2),
            (8, None, "contract.after", {}),
            (8, None, "contract.ids", [1, 2, 3, 4]),
            (9, None, "deferral.callbacks", 1),
            (9, None, "deferral.admission.limit", 4096 << 20),
            (10, 1, "reused", 30720),
            (11, 2, "reuse_enabled", True),
            (12, None, "deferral.retained", {}),
            (12, None, "final.0", {}),
            (13, 1, "admission.held", 0),
        ):
            with self.subTest(i=i, path=path):
                events = synthetic(i)
                for e in events if seq is None else [events[seq]]:
                    *parts, field = path.split(".")
                    for k in parts:
                        e = e[k]
                    e[field] = changed
                with self.assertRaises(ValueError):
                    verify(i, events)


if __name__ == "__main__":
    unittest.main()
