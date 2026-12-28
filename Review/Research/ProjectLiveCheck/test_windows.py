from copy import deepcopy
from pathlib import Path
import runpy
import unittest

W = runpy.run_path(str(Path(__file__).with_name("windows.py")))


def example(n,p):
    out = []
    for command in W["schedule"](n,p):
        mode,value = command[2],int(command[3])
        direct = mode=="alone"
        actual = 100_000_000 if direct else 109_000_000
        delay = 0 if direct else 1_000_000
        out.append(dict(n=n,command=command,mode=mode,value=value,overshoot_ns=delay,submit_ns=actual,
                        queued_at_ns=1000,intended_ns=actual+delay,visible_at_ns=1000+actual,
                        queue_ns=10,route="alone" if direct else "agent_a",all_visible=True,
                        sampled_below_12_gib=True,sampled_peak_bytes=9<<30,missed_polls=0,swapouts=0,
                        disposition="direct" if direct else "served",trigger=mode,
                        tokens=7 if direct else 63,native_resumed=mode=="decode" and value!=64,
                        jobs=1 if direct else 3,exact=1 if direct else (2 if n==32704 else 3),
                        ticket_correct=True,background_ns=None if direct else 15_000_000_000,
                        on_time_service=not direct and not (mode=='decode' and value==64)))
    return out


class Windows(unittest.TestCase):
    def test_balanced(self):
        for n in W["N"]:
            for profile in W["PROFILES"][1:]:
                data = example(n,profile)
                s = W["summarize"](data,n,profile)
                self.assertEqual(s["matched_active_states"],400)
                self.assertTrue(s["target_met"])
                self.assertEqual(s["exact_loaded_all"],300 if n==8192 else 200)
                self.assertEqual(s["from_intended_arrival"]["ratio"],1.10)
                self.assertEqual(s["from_submit"]["ratio"],1.09)
                loaded = [r for r in data if r["mode"]!="alone"]
                self.assertEqual(len({r["value"] for r in loaded}),100 if profile=="prompt" else 2)
                for start in (0,1):
                    half = [r["value"] for r in loaded[start::2]]
                    if profile=="generation":
                        self.assertEqual(half.count(8),25)
                        self.assertEqual(half.count(16),25)
                    else:
                        self.assertEqual(sum(v<750 for v in half),25)

    def test_boundary(self):
        rows = example(8192,"pilot")
        m = W["summarize"](rows,8192,"pilot")
        self.assertEqual(m["ordinary_delivered_to_a"],4)
        self.assertTrue(m["ready_for_matched_pairs"])
        self.assertFalse(m["paired_p95_established"])
        rows[4]["on_time_service"] = False
        self.assertFalse(W["summarize"](rows,8192,"pilot")["ready_for_matched_pairs"])
        partial = W["summarize"](rows[:3],8192,"pilot")
        self.assertFalse(partial["complete"])
        self.assertNotIn("ready_for_matched_pairs",partial)

    def test_schedule_delay(self):
        data = example(8192,"prompt")
        for k in range(6):
            r = data[4*k+1]
            r["intended_ns"] += 100_000_000
            r["overshoot_ns"] += 100_000_000
            self.assertEqual(W["summarize"](data,8192,"prompt")["target_met"],k<5)
        self.assertEqual(W["summarize"](data,8192,"prompt")["from_submit"]["ratio"],1.09)

    def test_no_cherry_picking(self):
        data = example(8192,"generation")
        for mistake in (dict(command=["other"]),dict(visible_at_ns=123),dict(intended_ns=35),dict(n=32704)):
            rows = deepcopy(data)
            rows[1].update(mistake)
            with self.assertRaises(ValueError):
                W["summarize"](rows,8192,"generation")
        for mistake in (dict(missed_polls=1),dict(sampled_below_12_gib=False),dict(swapouts=1),
                        dict(ticket_correct=False),dict(on_time_service=False)):
            rows = deepcopy(data)
            rows[1].update(mistake)
            x = W["summarize"](rows,8192,"generation")
            self.assertFalse(x["target_met"])
            self.assertEqual(x["processes"],200)


if __name__=="__main__":
    unittest.main()
