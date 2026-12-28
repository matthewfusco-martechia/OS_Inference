"""Dependency-free CPU checks of trace accounting and all replay gates."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import tempfile
import unittest

p = runpy.run_path(str(Path(__file__).with_name("probe.py")))
STAGE = "01e797f3de4c955e03043090e678dcbd680b099e54ce09c8626b3da21bb997bf"


def samples(gain=10):
    out = []
    for case in p["CASES"]:
        oracle = p["digest"](str(case[1:]).encode())
        series = [[s,100 if s==1 else 100-gain,120000000] for s in p["ORDER"]]
        out.append(dict(p["expected"](case),attention=oracle,samples=series))
    return out


def packet(root,rows):
    r = root/"records"
    r.mkdir()
    plan = p["encode"](p["layout"]("a"*64))
    pin = p["digest"](plan)
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    clock = dict(samples_sha256=p["digest"](raw),registration=pin,wall_ns=1000000,elapsed_ns=1000000,
                 start_power="AC Power",end_power="AC Power",swapouts=0)
    for name,blob in (("clock.json",p["encode"](clock)),("samples.jsonl",raw),("plan.json",plan)):
        (r/name).write_bytes(blob)
    return pin


def result(rows):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        return p["replay"](root,packet(root,rows))


class Dual(unittest.TestCase):
    def test_source_and_guard(self):
        self.assertEqual(STAGE,p["digest"](p["encode"](p["manifest"]())))
        self.assertEqual(p["run"].__globals__["PROBE"],"dualstreamprobe")
        self.assertEqual(p["base"]["PROBE"],"devicematrix")
        self.assertIn(b"bin=dualstreamprobe",p["BUILD"])
        s = p["bench"]()
        self.assertEqual(s.count(b"asyncEval(earlier)"),1)
        self.assertEqual(s.count(b"MLX.Stream.withNewDefaultStream"),2)
        self.assertNotIn(b"@HISTORY_INPUT",s)
        self.assertNotIn(b"AttentionFailure",s)
        self.assertEqual(s.count(b"@main"),1)

    def test_pair_dependencies(self):
        # Layer l needs rows of both chunks from l-1 and all earlier cache
        # writes at l. Only the first FFN and later attention can overlap.
        for n,width in p["SHAPES"].items():
            layer_cache = [0]*39
            finished = [-1]*(n//width)
            covered = []
            for j in range(1,n//width,2):
                for layer in range(39):
                    for chunk in (j-1,j):
                        start = width*chunk
                        self.assertEqual(layer_cache[layer],start)
                        self.assertEqual(finished[chunk],layer-1)
                        layer_cache[layer] += min(width,n-1-start)
                    self.assertEqual(layer_cache[layer],min(n-1,width*(j+1)))
                    covered.append((layer,j))
                    finished[j-1] = finished[j] = layer
            self.assertEqual(layer_cache,[n-1]*39)
            self.assertEqual(len(covered),p["BUDGET"][str(n)]["pairs"])
            self.assertEqual(p["CASES"].count((19,n,n//width-1)),1)

    def test_trace_bounds(self):
        for n,plan in p["BUDGET"].items():
            self.assertLessEqual(plan["selected_exclusive_ns"],plan["selected_union_ns"])
            self.assertLessEqual(plan["selected_union_ns"],plan["window_ns"])
            self.assertFalse(any(plan["historical_target_reachable"].values()))
            self.assertGreater(plan["required_pair_tops"],30)
            self.assertGreater(plan["rate_sensitivity"][-1]["exclusive_wait_saved_pct"],3)
            self.assertLess(plan["rate_sensitivity"][1]["exclusive_wait_saved_pct"],3)
            self.assertGreater(plan["max_mlx_growth_bytes"],plan["live_bf16_dense_pair_max_bytes"])
            self.assertEqual(sum(p["budget"]["ops"](c[1],c[2]) for c in p["CASES"]
                                 if str(c[1])==n)*13,plan["work_ops"])

    def test_gate(self):
        r = result(samples())
        self.assertTrue(r["advance"] and r["exact"])
        self.assertFalse(r["eligible_for_release"])
        self.assertEqual(r["measured_pairs"],240)
        self.assertEqual(r["lengths"]["32704"]["pairs_won"],192)
        self.assertEqual(r["lengths"]["8192"]["pairs_won"],48)
        self.assertFalse(result(samples(2))["advance"])
        partial = result(samples(7))
        self.assertTrue(partial["lengths"]["32704"]["passed"])
        self.assertFalse(partial["lengths"]["8192"]["passed"])
        self.assertFalse(partial["advance"])

    def test_both_orders_and_memory(self):
        rows = samples(30)
        for r in rows:
            for a,t,b in r["samples"]:
                self.assertTrue(a in (1,2))
            for i in range(2,18,2):
                if r["samples"][i][0]==2:
                    r["samples"][i][1]=105
        result0 = result(rows)
        self.assertGreater(result0["lengths"]["8192"]["saved_pct"],10)
        self.assertFalse(result0["advance"])
        rows = samples()
        rows[-1]["samples"][2][2]=500000000
        self.assertFalse(result(rows)["advance"])

    def test_bad_records(self):
        for edit in (lambda r:r["samples"][2].__setitem__(0,2),
                     lambda r:r["samples"][1].__setitem__(1,False),
                     lambda r:r["samples"].pop(),
                     lambda r:r.__setitem__("word_errors",1),
                     lambda r:r.__setitem__("m",2047),
                     lambda r:r.__setitem__("layer",False),
                     lambda r:r.__setitem__("ffn","a"*64),
                     lambda r:r.__setitem__("start",0),
                     lambda r:r.__setitem__("attention","a"*64),
                     lambda r:r["weights"].reverse()):
            rows = samples()
            edit(rows[0])
            with self.assertRaises(ValueError):
                result(rows)
        with self.assertRaises(ValueError):
            result(samples()[:-1])

    def test_receipt_and_clock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pin = packet(root,samples())
            r = p["replay"](root,pin)
            self.assertTrue(p["replay"](root,pin,r["evidence_sha256"])["advance"])
            with self.assertRaises(ValueError):
                p["replay"](root,pin,"e"*64)
            clock = root/"records"/"clock.json"
            settings = json.loads(clock.read_bytes())
            for name,bad in [("elapsed_ns",1),("wall_ns",10**10),("swapouts",1),("end_power","Battery Power")]:
                clock.write_bytes(p["encode"](dict(settings,**{name:bad})))
                with self.assertRaises(ValueError):
                    p["replay"](root,pin)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    args = parser.parse_args()
    if args.parent:
        files = p["generated"](args.parent)
        p["check"](p["digest"](files["manifest.json"])==STAGE,"In-memory stage")
        print("Matched controls and generated source",STAGE)
    unittest.main(argv=["test_probe.py"])
