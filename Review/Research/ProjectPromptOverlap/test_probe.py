"""CPU-only symbolic schedule, stage pin and adversarial replay checks."""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE/"probe.py"))
cost = runpy.run_path(str(HERE/"budget.py"))
CONTROL = p["base"]
STAGE = "3ce653a5d3b49fbc865f5f8b8f8232a658243dcde8166ae20decce43fbea245a"
PARENT = None


def records():
    refs = p["prior"]["anchors"]()
    result = [dict(device=CONTROL["DEVICE"],ram_bytes=48<<30)]
    for shape in CONTROL["CASES"]:
        times = {s:[[i,9000000 if i else 10000000,300000000] for i in CONTROL["ORDER"]]
                 for s in ("all","ffn")}
        result.append(dict(refs[shape],times=times))
    return result


def samples(data,pin="a"*64):
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in data)
    clock = dict(start_power="AC Power",end_power="AC Power",swapouts=0,
                 elapsed_ns=4*10**9,wall_ns=4*10**9,registration=pin,samples_sha256=p["digest"](raw))
    return raw,clock,pin


def summary(data):
    return p["summarize"](*samples(data))["lengths"]


class Schedule(unittest.TestCase):
    def test_roll_after_both(self):
        for k in (5120,17408):
            self.assertEqual(cost["walk"](k),k//8)
            for bad in (0,1,3):
                self.assertRaisesRegex(ValueError,"Overwrote",cost["walk"],k,bad)
            self.assertRaisesRegex(ValueError,"past K",cost["walk"],k,2,True)
        self.assertRaises(ValueError,cost["walk"],5119)
        for m in (2048,2047,2044,2043):
            self.assertEqual(cost["coverage"](m),16*(2048-m))
        self.assertRaises(ValueError,cost["coverage"],2045)

    def test_bound(self):
        limits = cost["report"]()
        self.assertAlmostEqual(limits["source_read_reduction_pct"],100*816/(80640+816))
        for n,goal in (("8192",2.62),("32704",7.28)):
            result = limits["lengths"][n]
            self.assertEqual(result["groups"]*8192,result["logical_final_load_bytes"])
            s = result["scenarios"]["exclusive"]
            self.assertLess(s["read_only_max_pct_if_uniform"],1)
            self.assertAlmostEqual(s["targets"]["60"]["speedup"],goal,places=2)
            self.assertLess(s["prior_hot_proxy_saved_pct"],3)

    def test_pinned_contract(self):
        self.assertEqual(p["digest"](p["encode"](p["manifest"]())),STAGE)
        staged = p["local_files"]()
        b = staged["Bench.swift"]
        for text in (b"OverlapFusion.run(",b"M5UnifiedFusion.run(",b"OverlapPacked.run(",b"M5Packed.run(",
                     b"compiledSiluProduct(gate,up)",b"for first in [false,false,true,true,false]"):
            self.assertEqual(b.count(text),1)
        self.assertNotIn(b"Panel.encode(",b)
        self.assertEqual(b.count(b"!Panel."),8)
        self.assertIn(b"bin=promptoverlap",staged["build.sh"])
        self.assertEqual(p["run"].__globals__["inputs"],p["inputs"])
        self.assertEqual(p["inputs"].__globals__["PROBE"],"promptoverlap")
        self.assertRaises(ValueError,p["rolling"],"")
        self.assertRaises(ValueError,p["layout"],"0"*64)

    def test_frozen_private_sources(self):
        if PARENT is None:
            self.skipTest("Optional pure in-memory comparison with original headers")
        f = p["generated"](PARENT)
        self.assertEqual(p["digest"](f["manifest.json"]),STAGE)
        for file,pin in CONTROL["CONTROL"].items():
            self.assertEqual(p["digest"](f[file]),pin)
        for name in ("header","vector","helper"):
            fused = name=="helper"
            a = p["literal"](f["M5UnifiedFusionSource.swift" if fused else "M5PackedSource.swift"],name)
            b = p["literal"](f["OverlapSource.swift"],name)
            self.assertEqual(p["rolling"](a,fused),b)
            self.assertEqual(a.count("threadgroup_barrier("),b.count("threadgroup_barrier("))
            self.assertEqual(a.count("::mma("),b.count("::mma("))
            self.assertEqual(b.count("x1[m] + k + BK + s * 16"),1)
            self.assertNotIn("a_next[",b)
            # The K16 loop has not changed through the second j consumer.
            original = p["span"](a,"      const threadgroup T* ws =\n          Ws + (it & 1)",
                                  "      }\n      STEEL_PRAGMA_UNROLL\n      for (short s =")
            self.assertIn(original+"        if (more) {",b)
            self.assertEqual(a[a.rindex("loader_w.store("):],b[b.rindex("loader_w.store("):])
            self.assertNotIn("gateCheck",b)
            self.assertRaises(ValueError,p["rolling"],b,fused)
        self.assertIn("gateAudit.store_rows",p["literal"](f["OverlapSource.swift"],"audit"))
        self.assertIn(b"OverlapSource.audit",f["Overlap32Fusion.swift"])
        self.assertIn(b"M5PackedSource.vector",f["Original32Packed.swift"])
        self.assertIn(b"OverlapSource.vector",f["Overlap32Packed.swift"])


class Gates(unittest.TestCase):
    def test_sealed_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            folder = root/"records"
            folder.mkdir()
            plan = p["encode"](p["layout"]("1"*64))
            raw,clock,pin = samples(records(),p["digest"](plan))
            (folder/"plan.json").write_bytes(plan)
            (folder/"samples.jsonl").write_bytes(raw)
            self.assertRaises(ValueError,p["replay"],root,pin)
            (folder/"clock.json").write_bytes(p["encode"](clock))
            r = p["replay"](root,pin)
            self.assertEqual(r["checked_bf16_outputs"],1200)
            self.assertEqual(r["fp32_products"],84)
            self.assertFalse(r["eligible_for_release"] or r["reader_test_authorized"])
            self.assertTrue(all(x["screen_pass"] for x in r["lengths"].values()))
            self.assertEqual(p["replay"](root,pin,r["evidence_sha256"]),r)
            self.assertRaises(ValueError,p["replay"],root,pin,"1"*64)
            self.assertRaises(ValueError,p["replay"],root,"0"*64)
            (folder/"samples.jsonl").write_bytes(raw+b"\n")
            self.assertRaises(ValueError,p["replay"],root,pin)

    def test_bad_evidence(self):
        for bad in (lambda r:r.pop(),lambda r:r[0].update(device="Apple M4"),
                    lambda r:r[2].update(errors=False),lambda r:r[1].update(guards=7),
                    lambda r:r[2].update(fp32_products=6),lambda r:r[-1].update(checked_bf16=79),
                    lambda r:r[1]["refs"].__setitem__(4,"1"*64),
                    lambda r:r[-1]["weights"].__setitem__(5,"1"*64),
                    lambda r:r[4]["times"]["all"][3].__setitem__(0,False),
                    lambda r:r[1]["times"]["ffn"][2].__setitem__(1,0),
                    lambda r:r[1]["times"]["all"][0].__setitem__(2,285212671),
                    lambda r:r[1]["times"]["all"].pop()):
            rows = records()
            bad(rows)
            self.assertRaises(ValueError,summary,rows)
        raw,clock,pin = samples(records())
        for update in (dict(end_power="Battery"),dict(swapouts=1),dict(swapouts=False),
                       dict(elapsed_ns=2000000000,wall_ns=2000000000),dict(wall_ns=6000000000)):
            self.assertRaises(ValueError,p["summarize"],raw,dict(clock,**update),pin)

    def test_predeclared_gate(self):
        for mode in ("peak","order","wins","full","below","exact"):
            rows = records()
            for r in rows[1:]:
                short = r["m"]>=2047
                for i,t in enumerate(r["times"]["all"]):
                    if t[0]==0:
                        continue
                    if mode=="peak" and i==1:
                        t[2] += 1
                    if mode=="order" and i in (4,6):
                        t[1] = 10000001
                    if mode=="full" and r["layer"]!=0 and r["m"] in (2044,2048):
                        t[1] = 10000000
                    if mode=="wins" and r["m"] in (2043,2047):
                        t[1] = 10000000
                    if mode in ("below","exact"):
                        t[1] = (9628000 if short else 9501000)+int(mode=="below")
            out = summary(rows)
            for n in out:
                self.assertEqual(out[n]["screen_pass"],mode=="exact",(mode,n))
        rows = records()
        rows[1]["times"]["all"][1][2] += 1
        out = summary(rows)
        self.assertFalse(out["8192"]["screen_pass"])
        self.assertTrue(out["32704"]["screen_pass"])


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--parent",type=Path)
    PARENT = parser.parse_args().parent
    unittest.main(argv=["test_probe.py"])
