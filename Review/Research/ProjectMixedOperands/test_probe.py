"""Synthetic CPU-only oracle, geometry, source differential and replay tests."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE/"probe.py"))
G,T,B = (p[k] for k in ("G","previous","base"))
stage_pin = "81b9d35ca66d1b2f2ca9221006e980009e28d7d2c9504b25d6abe882ba8dcba7"
PARENT = None


def rows():
    prior = T["prior"]["anchors"]()
    lines = [dict(device=B["DEVICE"],ram_bytes=48<<30,mixed_basis_sha256=p["ABI"])]
    for case in B["CASES"]:
        times = {role:[[i,9000000 if i else 10000000,300000000] for i in B["ORDER"]]
                 for role in ("all","ffn")}
        lines.append(dict(prior[case],times=times))
    return lines


def trial(lines,pin="2"*64):
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in lines)
    clock = dict(samples_sha256=p["digest"](raw),registration=pin,elapsed_ns=4*10**9,
                 wall_ns=4*10**9,start_power="AC Power",end_power="AC Power",swapouts=0)
    return raw,clock,pin


def summary(lines):
    return p["summarize"](*trial(lines))["lengths"]


class Mapping(unittest.TestCase):
    def test_four_prefixes(self):
        # Build full logical panels and multiply by each explicitly. The
        # second shared bank starts at 4608. Poison all unused words.
        right = [-5]*4608+[-7]*4608
        for j in range(64):
            for k in range(64):
                right[4608+j*72+k] = (1+k//16)*512**(j//16) if j%16==k%16 else 0
        words = [None]*16384
        for g in range(4):
            acc = [[0]*64 for _ in range(16)]
            for step in range(4):
                for r in range(16):
                    left = [(r*16+k+1)*256**g*(2**step) for k in range(16)]
                    for j in range(64):
                        start = 4608+72*j+step*16
                        acc[r][j] += sum(a*b for a,b in zip(left,right[start:start+16]))
                        # Invert the original lane map directly from (r,j).
                        lane = (r%4)*2 + ((r//4)%2)*16 + (j//4)%2 + ((j//8)%2)*8
                        element = 8*(j//16)+4*(r//8)+j%4
                        dst = (g*32+lane)*128+32*step+element
                        self.assertIsNone(words[dst])
                        words[dst] = acc[r][j]
        self.assertEqual(len(words),16384)
        packed = struct.pack("<16384f",*words)
        self.assertEqual(tuple(words),struct.unpack("<16384f",packed))
        self.assertEqual(p["digest"](packed),p["ABI"])
        self.assertNotEqual(p["digest"](packed[128:]+packed[:128]),p["ABI"])

    def test_pitch_order_clamp(self):
        for k in (5120,17408):
            self.assertEqual(G["verify"](k),k//16)
            for bad in ((1,0,2,3),(0,0,2,3),(0,1,2),(0,2,3,4)):
                self.assertRaises(ValueError,G["verify"],k,bad)
        self.assertRaises(ValueError,G["verify"],5120,stride=64)
        self.assertRaises(ValueError,G["verify"],5120,bank=4096)
        self.assertRaises(ValueError,G["verify"],5119)
        for m in (2048,2047,2044,2043):
            for start in range(0,m,64):
                self.assertGreater(m-start,48)
                for sg in range(4):
                    seen=set()
                    for lane in range(32):
                        for i in range(8):
                            r,c=G["operand"](lane,i)
                            a=start+16*sg+r
                            self.assertTrue(0<=min(a,m-1)<m)
                            if a<m:
                                seen.add((a,c))
                    self.assertEqual(len(seen),16*min(16,m-start-16*sg))

    def test_calls(self):
        roles=T["prior"]["budget"]["roles"]()
        for n,expected in ((8192,6440878080),(32704,25763512320)):
            m,full=B["SPECS"][n]
            old=sum(32*(output//64)*4*(k//16)*2 for k,output in roles.values())*39*(1+full)
            self.assertEqual(old,2*expected)
            arithmetic=sum(2048*output*k*2 for k,output in roles.values())*39*(1+full)
            self.assertEqual(2*16*64*16*expected,arithmetic)
            self.assertEqual((1+full)*m,n)


class Sources(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(p["digest"](p["encode"](p["manifest"]())),stage_pin)
        installed = p["local_files"]()
        bench=installed["Bench.swift"]
        self.assertIn(b"bin=mixedoperands",installed["build.sh"])
        self.assertIn(b"mixed_basis_sha256",bench)
        self.assertLess(bench.index(p["ABI"].encode()),bench.index(b"try Checkpoint(path)"))
        self.assertEqual(bench.count(b"!Panel."),8)
        self.assertNotIn(b"Overlap",bench+installed["Panel.swift"])
        for piece in (b"MixedPacked.run(",b"M5Packed.run(",b"M5UnifiedFusion.run(",b"MixedFusion.run(",
                      b"compiledSiluProduct(gate,up)",b"for first in [false,false,true,true,false]"):
            self.assertEqual(bench.count(piece),1)
        self.assertIn(b"Mixed32Fusion.run",installed["Panel.swift"])
        self.assertEqual(p["inputs"].__globals__["PROBE"],"mixedoperands")
        self.assertIs(p["run"].__globals__["inputs"],p["inputs"])
        self.assertIs(p["inputs"].__globals__["generated"],p["generated"])
        self.assertEqual(p["layout"]("a"*64)["minimum_saved_basis_points"],{"8192":372,"32704":499})
        self.assertRaises(ValueError,p["layout"],"0"*64)
        self.assertRaises(ValueError,p["mixed"],"")

    def test_frozen_sources(self):
        if PARENT is None:
            self.skipTest("Optional frozen Swift parents, read only")
        files = p["generated"](PARENT)
        self.assertEqual(p["digest"](files["manifest.json"]),stage_pin)
        for k,h in B["CONTROL"].items():
            self.assertEqual(p["digest"](files[k]),h)
        for name in ("header","vector","helper"):
            pair = name=="helper"
            file = "M5UnifiedFusionSource.swift" if pair else "M5PackedSource.swift"
            entry = "m5_gate_up_swiglu" if pair else "qmm_t_nax_staged_impl"
            a = p["literal"](files[file],name)
            b = p["literal"](files["MixedSource.swift"],name)
            self.assertEqual(p["mixed"](a,pair),b)
            self.assertRaises(ValueError,p["mixed"],b,pair)
            f,g = (p["span"](x,"METAL_FUNC void "+entry+"(","\n}") for x in (a,b))
            self.assertEqual(f[:f.index("  Dtile.clear();")],g[:g.rindex("  static_assert(BM == 64 && SM == 16 && BK")])
            self.assertEqual(f[f.index("  if (rows <= 0)"):],g[g.index("  if (rows <= 0)"):])
            self.assertEqual(p["span"](f,"  vec<T, 4> a_cur","      const threadgroup T* ws ="),
                             p["span"](g,"  vec<T, 4> a_cur","      if (mixedOK)"))
            tail = "        for (short m = 0; m < TM; m++) {\n          a_cur[s][m][0] = a_next"
            self.assertEqual(p["span"](f,tail,"  if (rows <= 0)"),p["span"](g,tail,"  // Invalid layout"))
            self.assertEqual(g.count("mixedOp.run("),1)
            self.assertEqual(g.count("threadgroup_barrier("),2)
            self.assertNotIn("BaseNAXFrag::mma(",g)
        self.assertIn("gateAudit.store_rows",p["literal"](files["MixedSource.swift"],"audit"))
        for name in ("MixedPacked.swift","Mixed32Packed.swift"):
            self.assertIn(b'precondition(mode == "nax64" || mode == "naxlocal64")',files[name])
            self.assertIn(b'MixedSource.vector',files[name])


class Replay(unittest.TestCase):
    def test_seal(self):
        with TemporaryDirectory(dir=HERE) as d:
            root=Path(d)
            target=root/"records"
            target.mkdir()
            plan=p["encode"](p["layout"]("a"*64))
            raw,clock,pin=trial(rows(),p["digest"](plan))
            (target/"plan.json").write_bytes(plan)
            (target/"samples.jsonl").write_bytes(raw)
            self.assertRaises(ValueError,p["replay"],root,pin)
            (target/"clock.json").write_bytes(p["encode"](clock))
            report=p["replay"](root,pin)
            self.assertEqual(report["mixed_basis_sha256"],p["ABI"])
            self.assertEqual((report["fp32_products"],report["checked_bf16_outputs"]),(84,1200))
            self.assertFalse(report["reader_test_authorized"] or report["eligible_for_release"])
            self.assertEqual(p["replay"](root,pin,report["evidence_sha256"]),report)
            self.assertRaises(ValueError,p["replay"],root,pin,"0"*64)
            self.assertRaises(ValueError,p["replay"],root,"0"*64)
            (target/"samples.jsonl").write_bytes(raw+b" ")
            self.assertRaises(ValueError,p["replay"],root,pin)

    def test_reject(self):
        for edit in (lambda r:r[0].update(mixed_basis_sha256="a"*64),
                     lambda r:r[0].pop("mixed_basis_sha256"), lambda r:r[0].update(device="Apple M4"),
                     lambda r:r.pop(),lambda r:r[5].update(guards=7), lambda r:r[1].update(errors=False),
                     lambda r:r[2].update(fp32_products=6), lambda r:r[-1].update(checked_bf16=79),
                     lambda r:r[4]["refs"].__setitem__(0,"3"*64),lambda r:r[5]["weights"].__setitem__(2,"6"*64),
                     lambda r:r[-1]["times"]["all"][3].__setitem__(0,False),
                     lambda r:r[4]["times"]["all"][0].__setitem__(2,1),
                     lambda r:r[-1]["times"]["ffn"].pop()):
            data=rows()
            edit(data)
            self.assertRaises(ValueError,summary,data)
        raw,clock,pin=trial(rows())
        for bad in (dict(start_power="Battery"),dict(swapouts=1),dict(elapsed_ns=360*10**9+1),
                    dict(wall_ns=6*10**9),dict(samples_sha256="0"*64)):
            self.assertRaises(ValueError,p["summarize"],raw,dict(clock,**bad),pin)

    def test_gates(self):
        for mode in ("peak","order","wins","full","miss","boundary"):
            data=rows()
            for row in data[1:]:
                short=row["m"]>=2047
                for i,t in enumerate(row["times"]["all"]):
                    if t[0]==0:
                        continue
                    if mode=="peak" and i==1:
                        t[2]+=1
                    if mode=="order" and i in (4,6):
                        t[1]=10000001
                    if mode=="full" and row["layer"] and row["m"] in (2044,2048):
                        t[1]=10000000
                    if mode=="wins" and row["m"] in (2043,2047):
                        t[1]=10000000
                    if mode in ("miss","boundary"):
                        t[1]=(9628000 if short else 9501000)+int(mode=="miss")
            for item in summary(data).values():
                self.assertEqual(item["screen_pass"],mode=="boundary")
        data=rows()
        data[1]["times"]["all"][1][2]+=1
        result=summary(data)
        self.assertFalse(result["8192"]["screen_pass"])
        self.assertTrue(result["32704"]["screen_pass"])


if __name__=="__main__":
    args=ArgumentParser()
    args.add_argument("--parent",type=Path)
    a,extra=args.parse_known_args()
    PARENT=a.parent
    unittest.main(argv=["test_probe.py",*extra])
