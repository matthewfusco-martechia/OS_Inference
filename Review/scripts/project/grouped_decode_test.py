"""CPU checks for grouped decode geometry, controls and replay. No compilation."""
from argparse import ArgumentParser
import copy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
run = runpy.run_path(str(HERE/"grouped_decode_run.py"))
stage,digest,encode = run["stage"],run["digest"],run["encode"]
cases = stage["fixtures"]()


def fixture():
    records = []
    for case in cases:
        name,s = case["name"],case["sessions"]
        route = run["route"](case)
        use = route=="grouped"
        records.append(dict(name=name,source=run["SOURCE"],device=run["DEVICE"],ram=48<<30,
                            **{"class":"s"},blocks=256,route=route,denials=7 if case["prefix"] else 6,
                            independent_oracles=s+2,verified_batches=20,
                            grouped_dispatches=10 if use else 0,fallback_dispatches=0 if use else 10,
                            fallback_sessions=0 if use else 10*s,
                            oracle=digest(name.encode()),output=digest((name+"output").encode()),
                            private_change=digest((name+"change").encode()),
                            times=[[m,150000-15000*m,180000] for m in stage["ORDER"]]))
    return records


def capture(records,**bad):
    data = b"".join((json.dumps(row)+"\n").encode() for row in records)
    clock = dict(elapsed_s=2,wall_s=2.01,start_power="AC Power",end_power="AC Power",
                 swapouts=0,samples_sha256=digest(data))
    clock.update(bad)
    return data,clock


class Groups(unittest.TestCase):
    def test_shapes_and_exact_partition_order(self):
        # An independent scalar reconstruction of which source rows each
        # private accumulator sees. Includes every partition and seam.
        self.assertEqual(len(cases),24)
        for case in cases:
            width,cap,pitch = case["sessions"],case["capacity"],case["pitch"]
            p = case["prefix"]
            if run["route"](case)!="grouped":
                continue
            for count in (64,128,256):
                total = 0
                for b in range(count):
                    shared = []
                    for base in range(b,p,count*width):
                        producers = [base+i*count for i in range(width) if base+i*count<p]
                        self.assertTrue(all(0<=v<pitch for v in producers))
                        shared.extend(producers)
                    total += len(shared)
                    first = b+((p-b+count-1)//count)*count if b<p else b
                    for who,length in enumerate(case["lengths"]):
                        rows = list(range(first,length,count))
                        self.assertEqual(shared+rows,list(range(b,length,count)))
                        if rows:
                            self.assertGreaterEqual(rows[0]-p,0)
                            self.assertLess(rows[-1]-p,cap)
                            h = 7
                            last = (who*8+h)*cap + rows[-1]-p
                            self.assertLess(last,(who+1)*8*cap)
                self.assertEqual(total,p)

    def test_bad_shapes(self):
        case = cases[-2]
        for values in (dict(sessions=5),dict(prefix=30661),dict(pitch=30659),dict(capacity=2044),
                       dict(lengths=[32768]*8),dict(lengths=[30660]*8),dict(lengths=[32705]*7),
                       dict(prefix=0),dict(scenario="unrelated")):
            with self.assertRaises(ValueError):
                run["route"](dict(case,**values))

    def test_counts_and_cost(self):
        self.assertEqual(stage["ORDER"],[0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0])
        report = run["summary"](*capture(fixture()))
        self.assertEqual(report["timed_commands"],384)
        self.assertEqual(report["counts"],dict(denials=160,independent_oracles=138,verified_batches=480,
                                                grouped_dispatches=120,fallback_dispatches=120,
                                                fallback_sessions=340))
        self.assertEqual(report["verified_words"]["output_bf16_words"],90*20*40*128)
        for r in report["rows"]:
            if r["route"]!="grouped":
                self.assertIsNone(r["median_duration_saving"])
                self.assertFalse(r["local_signal"])
                self.assertEqual(r["cost"]["avoided_kv_payload_bytes"],0)
        self.assertEqual(len(report["next_tests"]),6)
        large = report["rows"][-3]["cost"]
        self.assertEqual(large["avoided_kv_payload_bytes"],7*30660*1152)
        self.assertEqual(large["candidate_kv_payload_bytes"],(30660+8*2045)*1152)
        self.assertEqual(large["group_scratch_bytes"],8192)
        self.assertEqual(large["expanded_shared_write_and_read_bytes"],30660*8192*9)
        self.assertEqual(large["group_barriers"],61440)

    def test_malformed_cases(self):
        rows = fixture()
        for change in (dict(denials=0),dict(grouped_dispatches=0),dict(route="singleton"),
                       dict(fallback_sessions=True),dict(source="d"*64),dict(independent_oracles=1),
                       dict(verified_batches=19),dict(blocks=128),dict(output=rows[0]["output"]),
                       dict(private_change=rows[-2]["output"]),dict(unknown=1)):
            data = copy.deepcopy(rows)
            data[-2].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                run["summary"](*capture(data))
        for change in (dict(swapouts=1),dict(start_power="Battery Power"),dict(wall_s=3),
                       dict(samples_sha256="e"*64),dict(wall_s=.01,elapsed_s=.01)):
            with self.assertRaises(ValueError):
                run["summary"](*capture(rows,**change))
        for values in (rows[:-1],rows[::-1]):
            with self.assertRaises(ValueError):
                run["summary"](*capture(values))

    def test_order_and_signal(self):
        rows = fixture()
        first = rows[0]["times"][0]
        for bad in ([True,1,2],[1,1,2],[0,0,1],[0,3,2]):
            rows[0]["times"][0] = bad
            with self.assertRaises(ValueError):
                run["summary"](*capture(rows))
        rows[0]["times"][0] = first
        for value in rows[-2]["times"][:6]:
            if value[0]==1:
                value[1]=151000
        report = run["summary"](*capture(rows))
        self.assertNotIn("32704-8",report["next_tests"])
        self.assertEqual(report["rows"][-2]["paired_wins"],5)

    def test_pin_chain_and_guard(self):
        with patch.dict(run["os"].environ,{"OS_CORE_QUEUE":"1","OS_LOCAL_M5_QUEUE":"0"}):
            with self.assertRaisesRegex(ValueError,"exclusive"):
                run["run"](None,None)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            records = root/"records"
            records.mkdir()
            raw,clock = capture(fixture())
            plan = encode(run["layout"]("5"*64))
            pin = digest(plan)
            for name,data in (("samples.jsonl",raw),("clock.json",encode(clock)),("plan.json",plan)):
                (records/name).write_bytes(data)
            out = run["replay"](root,pin)
            self.assertFalse(out["eligible_for_release"])
            self.assertEqual(out,run["replay"](root,pin,out["evidence_sha256"]))
            with self.assertRaises(ValueError):
                run["replay"](root,pin,"a"*64)
            with self.assertRaises(ValueError):
                run["replay"](root,"a"*64)
            (records/"samples.jsonl").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError):
                run["replay"](root,pin)


def check_sources(engine):
    src = stage["read"](engine)
    metal = stage["shaders"](src)
    files = {"decode.metal":metal,"cases.h":stage["config"](src["MetalBackend.mm"]),
             "host.mm":(HERE/"grouped_decode.mm").read_bytes(),"build.sh":stage["BUILD"].encode()}
    run["check"](digest(encode(stage["manifest"](files)))==run["STAGE"]
                 and digest(metal)==run["SOURCE"],"wrong stage or shader")
    run["check"](metal.count(b"for (uint t = first; t < length; t += count)")==3 and
                 metal.count(b"threadgroup float4 sharedK[32 * ")==3 and
                 metal.count(b"if (source < prefix)")==3,"missing tail or prefix checks")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=HERE.parents[1])
    check_sources(p.parse_args().engine)
    unittest.main(argv=["grouped_decode_test"])
