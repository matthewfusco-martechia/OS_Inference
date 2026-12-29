"""Avoid double-counting periods or scoring unrecorded time as a busy GPU."""
from pathlib import Path
import runpy
import unittest

M=runpy.run_path(str(Path(__file__).resolve().with_name("occupancy.py")))
def capture(kind,files):
    result=M["summarize"](kind,files,files.__getitem__)
    return kind,dict(occupancy=result),{}


class Occupancy(unittest.TestCase):
    def test_state_receipts_and_missing_times(self):
        for kind in ("timed-state","launch-footprint","tight-cache"):
            files={"00.json":{"event":{"process":{"spawn_ns":1,"wall_s":.53,"elapsed_s":.52}}},
                   "01.json":{"failure":{"phase":"spawn"}}}
            check=M["combine"]({"first":capture(kind,files)})
            self.assertEqual(check["groups"],{"Prompt and projection tests":[1,520000000]})
            files["01.json"]["event"]={}
            with self.assertRaisesRegex(ValueError,"failed launch"):
                capture(kind,files)

    def test_backend_exclusions_do_not_launch_a_process(self):
        files={"01.json":dict(clock=dict(elapsed_ns=20,status="ok")),
               "02.json":dict(reason="over_budget"),"03.started":{},
               "04.json":dict(clock=dict(elapsed_ns=17,status="timeout")),
               "05.json":dict(clock=dict(elapsed_ns=1,status="spawn"))}
        data=M["combine"]({"a":capture("backend-clocks",files)})
        self.assertEqual(data["groups"],{"Backend observations":[2,37]})
        self.assertEqual(data["undated"],2)
        files["02.json"]["clock"]={}
        with self.assertRaisesRegex(ValueError,"excluded request"):
            capture("backend-clocks",files)

    def test_decode_and_rolling_are_different_costs(self):
        panel={k:capture(k,{"records/clock.json":dict(elapsed_ns=42)}) for k in ("rolling","g5")}
        self.assertEqual(M["combine"](panel)["groups"],{"Matrix probes":[1,42],"Standard decode probes":[1,42]})
        for k in panel:
            with self.assertRaisesRegex(ValueError,"missing block"):
                capture(k,{})

    def test_count_and_layout_clocks_keep_their_workload(self):
        bank={"a":capture("activation-counts",{"00.json":dict(process=dict(
                  wall_s=.61,elapsed_s=.60,spawn_ns=1)),"01.failure.json":dict(phase="busy")}),
              "b":capture("locality",{"records/clock.json":dict(elapsed_ns=750)}),
              "c":capture("cross-history",{"00.trace.json":dict(
                  wall_s=1.01,elapsed_s=1.0,spawn_ns=1000000000)})}
        d=M["combine"](bank)
        self.assertEqual(d["total_ns"],1600000750)
        self.assertEqual(d["groups"],{"Prompt and projection tests":[1,600000000],
                                      "Matrix probes":[1,750],"Retrieval and cache tests":[1,1000000000]})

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

    def test_dictionary_uses_only_verified_clocks(self):
        evidence={"00.capture.json":dict(trace=dict(spawn_ns=200,elapsed_s=0.5,wall_s=0.5)),
                  "01.capture.json":dict(trace=dict(spawn_ns=201,elapsed_s=-2,wall_s=-2)),
                  "00.review.json":dict(outcome=dict(phase="observed")),
                  "01.review.json":dict(outcome=dict(phase="verify"))}
        entry=capture("dictionary",evidence)
        self.assertEqual(entry[1]["occupancy"]["windows"],[(200,500000200,500000000)])
        self.assertEqual(M["combine"]({"a":entry})["groups"]["Retrieval and cache tests"],[1,500000000])
        del evidence["00.review.json"]
        self.assertEqual(capture("dictionary",evidence)[1]["occupancy"]["windows"],[])

    def test_synthetic_clocks_do_not_count_as_new_requests(self):
        paths={"records/clock.json":dict(elapsed_ns=9)}
        kinds=["short-rows","word-decode"]
        output=M["combine"]({k:capture(k,paths) for k in kinds})
        self.assertEqual((output["dated"],output["undated"],output["total_ns"]),(0,2,18))
        self.assertEqual(output["groups"],{"Short attention probes":[1,9],"Matrix probes":[1,9]})
        for k in kinds:
            with self.assertRaises(ValueError):
                capture(k,{})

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
