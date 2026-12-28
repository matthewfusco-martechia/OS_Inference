from copy import deepcopy
from pathlib import Path
import runpy
import unittest


R = runpy.run_path(str(Path(__file__).with_name("review.py")))
MIB = R["MIB"]


class Admission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.checked = R["evidence"](32704)
        cls.reviews = {n: R["review"](n) for n in (8192, 32704)}

    def test_matched_retention(self):
        small, large = self.reviews.values()
        self.assertEqual(small["same_slots_saving_mib"], {"fifo": 270, "priority": 270})
        self.assertEqual(large["same_slots_saving_mib"], {"fifo": None, "priority": None})
        for report, unique, capacity in ((small, 458.26171875, 517.5), (large, 1536.3720703125, 1597.5)):
            shared = report["loaded"][4]
            self.assertEqual(shared["audited_slots"], ["0", "1", "2"])
            self.assertEqual(shared["capacity_at_audit_mib"], capacity)
            self.assertEqual(shared["active_unique_mib"], unique)
            self.assertEqual(shared["max_admitted_with_reserve_mib"], capacity + 112.5)

    def test_pause_and_rounding(self):
        self.assertEqual(R["ROW"], 46080)
        q = R["claim"](32704, 0, 30660, create=True)
        self.assertEqual((q["candidate"], q["chunk"], q["tail"], q["extra"]),
                         tuple(v*MIB for v in (1350, 90, 112.5, 1462.5)))
        for item in self.reviews[32704]["loaded"]:
            if item["priority"]:
                self.assertEqual(item["paused_for_chat_mib"], 1462.5 if item["sharing"] else 1440)
                self.assertEqual(item["chat_required_mib"], item["paused_for_chat_mib"]+22.5)
            else:
                self.assertEqual(item["paused_for_chat_mib"], 0)

    def test_release_gap(self):
        items = self.reviews[32704]["loaded"]
        for i, refused, held in ((3, 2992.5, 0), (6, 3015, 22.5)):
            item, d = items[i], items[i]["refusal"]
            self.assertEqual(item["audited_slots"], ["1", "2"])
            self.assertEqual((d["required_mib"], d["callbacks"], d["released_capacity_mib"],
                              d["still_held_mib"]), (refused, 0, 1440, held))
            self.assertEqual(d["samples_during_release"] + d["samples_after_release_before_retry"], 0)
            before, after = d["neighboring_samples"]
            self.assertEqual(after["phase"], "agent_b")
            self.assertGreater(after["mapped_wired_gib"], before["mapped_wired_gib"])
        self.assertEqual(items[4]["chat_samples"], 0)
        self.assertTrue(items[2]["revoked_after_audit"])

    def test_reject_loss_replay_or_wrong_charge(self):
        for key in ("callbacks", "retained", "admission", "after"):
            rows = deepcopy(self.raw)
            for event in rows[12]["events"]:
                event["deferral"][key] = 1
            with self.assertRaises(ValueError):
                R["analyze"](32704, rows, self.checked, 12)
        for slot, key in ((0, "allocated_bytes"), (1, "reused"), (2, "admission"), (2, "cache_sha256")):
            rows = deepcopy(self.raw)
            rows[10]["events"][slot][key] = 0
            with self.assertRaises(ValueError):
                R["analyze"](32704, rows, self.checked, 10)
        rows = deepcopy(self.raw)
        rows[10]["trace"]["sampled_peak_bytes"] += 1
        with self.assertRaises(ValueError):
            R["analyze"](32704, rows, self.checked, 10)

    def test_hypothetical_third_agent(self):
        for n, add, replace, old_chat, miss in ((8192,742.5,855,945,1012.5),(32704,1822.5,1935,2025,3150)):
            report = self.reviews[n]
            t = report["third_agent_plan_only"]
            self.assertEqual([t[k] for k in ("matching_add_mib","replacing_one_mib",
                "replacement_with_max_old_chat_mib","unmatched_add_mib")], [add,replace,old_chat,miss])
            self.assertFalse(t["host_supports_three_agents"] or t["process_peak_known"])
            self.assertGreaterEqual(report["limit_mib"], old_chat)
            self.assertEqual(miss > report["limit_mib"], n == 32704)
            with self.assertRaises(ValueError):
                R["third"](n, report["loaded"][2])


if __name__ == "__main__":
    unittest.main()
