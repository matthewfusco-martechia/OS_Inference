"""Avoid double-counting periods or scoring unrecorded time as a busy GPU."""
from pathlib import Path
import runpy
import unittest

M=runpy.run_path(str(Path(__file__).resolve().with_name("occupancy.py")))
def capture(kind,files):
    result=M["summarize"](kind,files,files.__getitem__)
    return kind,dict(occupancy=result),{}


class Occupancy(unittest.TestCase):
    def test_counts(self):
        bank={
            "a":capture("live",{"trace.json":dict(started_ns=1,ended_ns=6,elapsed_ns=5)}),
            "b":capture("ac",{"records/card.json":dict(clock=dict(start_unix=1.,end_unix=2.,
                                             start_uptime_s=300.5,end_uptime_s=301.5))}),
            "c":capture("selective",{"00.trace.json":dict(spawn_ns=6,elapsed_s=0.25,wall_s=0.25),
                                     "01.trace.json":dict(failed_phase="startup")}),
            "d":capture("device",{"records/clock.json":dict(elapsed_ns=2)}),
            "e":capture("warm",{"104.json":dict(started_ns=2_000_000_000,ended_ns=2_000_000_010,elapsed_ns=10)})
        }
        d=M["combine"](bank)
        self.assertEqual((d["dated"],d["undated"],d["total_ns"]),(4,1,1250000017))
        self.assertEqual(sum(v[1] for v in d["groups"].values()),d["total_ns"])

    def test_overlap(self):
        x=capture("combined",{"00.json":dict(started_ns=200,ended_ns=400,elapsed_ns=200)})
        with self.assertRaisesRegex(ValueError,"overlapping"):
            M["combine"]({"a":x,"b":x})

    def test_invalid(self):
        for value in (0,False,-4,2.5):
            with self.assertRaises(ValueError):
                capture("query",{"trace.json":dict(started_ns=1,ended_ns=20,elapsed_ns=value)})
        with self.assertRaises(ValueError):
            capture("device",{})


if __name__=="__main__":
    unittest.main()
