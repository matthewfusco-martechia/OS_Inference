import json
from pathlib import Path
import unittest

EXPECTED = dict(ok=True, passes=3, coefficients=8192, prefixes=62976,
                final_fp32=15744, final_bf16=23616)


def exact(observation, outer):
    """Numerical and exit check only. Caller separately verifies resource coverage."""
    if type(outer) is not int or outer != 0 or len(observation)<5:
        return False
    result, status, end = observation[-3:]
    return (type(status.get("sampled_peak")) is int and 0 < status["sampled_peak"] < 12 << 30
            and type(status.get("exit")) is int and status["exit"] == 0
            and type(end.get("reaped")) is int and end["reaped"] == 0
            and end.get("contained") is True and
            json.dumps(result,sort_keys=True)==json.dumps({"result":EXPECTED},sort_keys=True))


class Admission(unittest.TestCase):
    def test_refusal(self):
        row = json.loads(Path(__file__).with_name("refusal.json").read_bytes())
        self.assertEqual(row["phase"], "before_registration_or_launch")
        self.assertEqual(row["outer_exit"], 1)
        causes = [f"cpu_idle_{i}" for i,n in enumerate(row["cpu_idle_pct"]) if n < 65]
        self.assertEqual(causes, ["cpu_idle_0","cpu_idle_1"])
        self.assertEqual(row["causes"], causes)
        self.assertLessEqual(row["gpu_busy_pct"], 15)
        self.assertEqual(row["swap_page_deltas"], [0,0])
        for k in ("launch_record","child_error_stream_created","slot_claimed"):
            self.assertIs(row[k],False)
        for k in ("arithmetic_result","peak_bytes","latency_ns"):
            self.assertIsNone(row[k])

    def test_terminal(self):
        rows = [{}, {}, dict(result=EXPECTED), dict(exit=0,sampled_peak=1024),
                dict(reaped=0,contained=True)]
        self.assertTrue(exact(rows,0))
        for code in (1,False,None):
            self.assertFalse(exact(rows, code))
        self.assertFalse(exact(rows[:-1],0))
        for k in EXPECTED:
            changed = rows.copy()
            changed[-3] = dict(result={**EXPECTED,k:0})
            self.assertFalse(exact(changed,0))


if __name__=="__main__":
    unittest.main()
