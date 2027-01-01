"""Validate the redacted refusal without a device or original file paths."""
from hashlib import sha256
from pathlib import Path
import json
import unittest


class Record(unittest.TestCase):
    def test_rejection(self):
        raw = Path(__file__).with_name("observed.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "671189f7eee262b00cec7258713d0492469c2b98e9f0d50cf916d7b39d6b12fc")
        row = json.loads(raw)
        self.assertEqual(row["decision"], "hold_tmp_inventory")
        self.assertEqual(row["roles"], ["untouched", "sham", "cap"])
        self.assertEqual(row["registered_commands"], 3)
        self.assertEqual(row["compiler"], [0, None, None])
        self.assertEqual(row["unrun"], row["roles"][1:])
        self.assertEqual(row["module_check"], "post_hoc_only")
        self.assertEqual(row["module_files"], [sum(row["module_types"].values()), 0, 0])
        self.assertEqual([row[k] for k in ("command_bytes","tmp_markers","tmp_bytes")], [0,1,0])
        self.assertEqual([row[k] for k in ("wrapper","supervisor","offline_review")], [1,1,0])
        self.assertIsNone(row["acceptance_exit"])
        self.assertEqual(row["guards"], 8)
        self.assertEqual(row["swaps_delta"], [0, 0])
        self.assertEqual(len(row["cpu"]), len(row["gpu"]))
        self.assertTrue(all(len(pair)==2 and min(pair)>=65 for pair in row["cpu"]))
        self.assertTrue(all(0<=g<=15 for g in row["gpu"]))
        for k in ("accepted","qualified","launch","link","model","timing"):
            self.assertIs(row[k],False)
