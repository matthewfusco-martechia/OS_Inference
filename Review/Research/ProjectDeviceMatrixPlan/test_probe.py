"""CPU-only geometry, arithmetic, stage and adverse-evidence regressions."""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"probe.py"))
B,G,T = (P[k] for k in ("base","G","rolling"))
stage_pin = "522ed978ec042b61a602fe6a388ba5ce7088fde9d4d9e71e368ea4604256be86"
PARENT = None


def rows(saved=600):
    def fixture(h):
        return dict(k16=h,k64=h,fp32=0,bf16=0,finite=True)
    result = [dict(device=B["DEVICE"],ram_bytes=48<<30,
                   prefixes=[fixture(P["BASIS"]),fixture("c"*64)])]
    anchors = T["prior"]["anchors"]()
    for key in B["CASES"]:
        times = {k:[[a,10_000_000-1000*a*saved,300_000_000] for a in B["ORDER"]]
                 for k in ("all","ffn")}
        result.append(dict(anchors[key],times=times))
    return result


def records(inp,pin="1"*64):
    raw = b"".join(json.dumps(x).encode()+b"\n" for x in inp)
    clock = dict(samples_sha256=B["digest"](raw),registration=pin,elapsed_ns=4*10**9,
                 wall_ns=4*10**9,start_power="AC Power",end_power="AC Power",swapouts=0)
    return raw,clock,pin


def summary(data):
    return P["summarize"](*records(data))


class Geometry(unittest.TestCase):
    def test_affine_byte_counterexample(self):
        def bf(v):
            word = struct.unpack("<I",struct.pack("<f",v))[0]
            bits = (word+32767+((word>>16)&1)) & 0xffff0000
            return struct.unpack("<f",struct.pack("<I",bits))[0]
        scale = bf(-1/15)
        a,b = (bf(1+scale*c)*2048 for c in (1,15))
        proof = G["byte_veto"]()
        self.assertEqual([a,b],proof["numerators"])
        self.assertEqual(a/8,239)
        self.assertLess(a*a*a*b,0)
        self.assertFalse(proof["signed_possible"] or proof["unsigned_possible"])

    def test_three_k_prefixes(self):
        left = [[1+(13*r+17*c+(r*c)%23)%31 for c in range(192)] for r in range(64)]
        old = [0]*4096
        h = bytearray()
        for step in range(3):
            right = [None]*(2*4608)
            offset = (step&1)*4608
            for j in range(64):
                for k in range(64):
                    right[offset+j*72+k]=(step+1)*(j+1) if (17*j+3+step)%64==k else 0
            for k in range(64):
                for j in range(64):
                    coeff = right[offset+j*72+k]
                    if coeff:
                        for r in range(64):
                            old[r*64+j] += coeff*left[r][step*64+k]
            h.extend(struct.pack("<4096f",*old))
        self.assertEqual(P["digest"](h),P["BASIS"])
        self.assertNotEqual(P["digest"](h[::-1]),P["BASIS"])
        f32 = lambda x: struct.unpack("<f",struct.pack("<f",x))[0]
        x,y,z,w = (1<<26,1,-1<<26,1)
        self.assertEqual(f32(f32(f32(x+y)+z)+w),1)
        self.assertEqual(f32(f32(x+y)+f32(z+w)),0)

    def test_active_rows_and_bank(self):
        # Read-only overlapping tail, no duplicate writes. Padded pitch
        # covers each 64x64 element, final bank reuse covers both halves.
        for m in (2043,2044,2047,2048):
            tiles = list(G["tile_rows"](m))
            self.assertEqual(len(tiles),32)
            self.assertEqual([base+r for base,active in tiles for r in active],list(range(m)))
            for first,(base,active) in enumerate(tiles):
                self.assertTrue(0<=base<=m-64 and base<=64*first)
                self.assertEqual(active[0]+base,64*first)
        for bad in (0,63,64,2042,2048.0):
            self.assertRaises(ValueError,G["tile_rows"](bad).__next__)
        slots = [2*(lane+128*f)//64*64+(lane+128*f)%32+offset
                 for lane in range(128) for f in range(16) for offset in (0,32)]
        self.assertEqual(sorted(slots),list(range(4096)))
        for k in (5120,17408):
            panels = [64*i+j for i in range(k//64) for j in range(64)]
            self.assertEqual(panels,list(range(k)))
            self.assertLess(4608+63*72+63,2*64*72)

    def test_actual_work(self):
        for n,blocks in [(8192,4),(32704,16)]:
            v=G["volume"](n)
            self.assertEqual(v["k16_group_calls"]*2*16*32*16,v["panel_collectives"]*2*64**3)
            self.assertEqual(v["nominal_padded_ops"],211054692925440*blocks//4)
            self.assertEqual(v["extra_shared_fences"],0 if blocks==4 else 10862592)
            self.assertEqual(v["useful_ops"],2*39*(n-1)*5120*(17408*3+5120*2+1024*2))


class Composition(unittest.TestCase):
    def test_registration(self):
        self.assertEqual(P["digest"](P["encode"](P["manifest"]())),stage_pin)
        self.assertEqual(P["layout"]("b"*64)["minimum_saved_basis_points"],{"8192":372,"32704":499})
        self.assertIs(P["run"].__globals__["inputs"],P["inputs"])
        self.assertIs(P["inputs"].__globals__["generated"],P["generated"])
        self.assertEqual(P["inputs"].__globals__["PROBE"],"matrixplan")
        files=P["local_files"]()
        bench = files["Bench.swift"]
        self.assertIn(b"bin=matrixplan",files["build.sh"])
        self.assertLess(bench.index(b"try panelPreflight()"),bench.index(b"try Checkpoint(path)"))
        self.assertIn(b"try emit([",bench)
        for needle in (b"PlannedPacked.run(",b"M5Packed.run(",b"M5UnifiedFusion.run(",
                       b"PlannedFusion.run(",b"compiledSiluProduct(gate,up)",
                       b"for first in [false,false,true,true,false]"):
            self.assertEqual(bench.count(needle),1)
        self.assertIn(b"Planned32Fusion.run",files["Panel.swift"])
        self.assertRaises(ValueError,P["metal"],{"M5PackedSource.swift":b"substitution"})

    def test_collective_and_witness(self):
        decl,step,store,pair,audit=P["sections"]()
        kernels=P["witness"]()
        self.assertIn(decl,kernels["k64"])
        self.assertIn(step,kernels["k64"])
        self.assertIn("BaseNAXFrag::mma(",kernels["k16"])
        self.assertNotIn("panelOp",kernels["k16"])
        self.assertNotIn("BaseNAXFrag::mma",kernels["k64"])
        self.assertIn("activated * u",pair)
        self.assertEqual(pair.count("threadgroup_barrier("),1)
        self.assertNotIn("threadgroup_barrier(",store)
        self.assertIn("gateCheck[dest]",audit)

    def test_optional_original_sources(self):
        if PARENT is None:
            self.skipTest("optional --parent reads four approved source files only")
        root = PARENT.resolve()/"sourcem5attnl"
        files = {key:B["read"](root/key,B["CONTROL"][key]) for key in
                 ("M5PackedSource.swift","M5UnifiedFusionSource.swift","M5Packed.swift","M5UnifiedFusion.swift")}
        data = P["derived"](files)
        self.assertEqual({key:P["digest"](v) for key,v in data.items()},P["DERIVED"])
        src = data["PlannedSource.swift"]
        self.assertEqual(src.count(b"panelOp.run("),5)
        self.assertEqual(src.count(b"gateCheck[dest]"),1)
        self.assertEqual(src.count(b"const int base = min(y_row, M - 64);"),4)
        for name,text in data.items():
            if name.startswith("Planned") and name!="PlannedSource.swift":
                self.assertIn(b"oscilla_Planned",text)


class Replay(unittest.TestCase):
    def test_dual_threshold_and_nonpromotion(self):
        a = summary(rows(372))
        self.assertTrue(a["lengths"]["8192"]["screen_pass"])
        self.assertFalse(a["lengths"]["32704"]["screen_pass"])
        self.assertFalse(a["review_only_if_both_pass"])
        self.assertFalse(summary(rows(371))["lengths"]["8192"]["screen_pass"])
        self.assertFalse(summary(rows(498))["review_only_if_both_pass"])
        b = summary(rows(499))
        self.assertTrue(b["review_only_if_both_pass"])
        self.assertFalse(b["eligible_for_release"] or b["reader_test_authorized"])

    def test_order_growth_and_clocks(self):
        data=rows()
        for r in data[1:]:
            for j in (4,6):
                r["times"]["all"][j][1]=10_000_000
        self.assertFalse(summary(data)["review_only_if_both_pass"])
        data=rows()
        data[1]["times"]["all"][1][2]+=1
        self.assertFalse(summary(data)["review_only_if_both_pass"])
        raw,clock,pin=records(rows())
        self.assertRaises(ValueError,P["summarize"],raw,dict(clock,swapouts=1),pin)
        self.assertRaises(ValueError,P["summarize"],raw,dict(clock,elapsed_ns=0),pin)
        data[1]["times"]["all"][1][0]=0
        self.assertRaises(ValueError,summary,data)

    def test_anchor_and_witness_fail_closed(self):
        for field,value in (("bf16",1),("finite",0),("fp32",False),("k16","0"*64)):
            data=rows()
            data[0]["prefixes"][0][field]=value
            self.assertRaises(ValueError,summary,data)
        data=rows()
        data[0]["prefixes"][1].update(k64="1"*64,fp32=1)
        self.assertRaises(ValueError,summary,data)
        data=rows()
        data[1]["input"]="3"*64
        self.assertRaises(ValueError,summary,data)
        self.assertRaises(ValueError,summary,rows()[:-1])

    def test_stopped_never_qualifies(self):
        with TemporaryDirectory(dir=HERE) as folder:
            records_path=Path(folder)/"records"
            records_path.mkdir()
            plan=P["encode"](P["layout"]("a"*64))
            pin=P["digest"](plan)
            (records_path/"plan.json").write_bytes(plan)
            sample = records_path/"samples.jsonl"
            failed=rows()
            failed[0]["prefixes"][1].update(fp32=234,k64="1"*64)
            for raw,kind in [(b"","missing"),(b"broken","unverified"),
                             (records(failed[:1])[0],"mismatch"),(records(rows()[:1])[0],"matched")]:
                sample.write_bytes(raw)
                adverse=P["stopped"](folder,pin)
                self.assertEqual(adverse["prefix"],kind)
                self.assertFalse(adverse["complete"] or adverse["timings_eligible"])
                self.assertRaises(ValueError,P["replay"],folder,pin)
                self.assertRaises(ValueError,P["stopped"],folder,pin,"1"*64)
            raw,clock,_=records(rows(),pin)
            sample.write_bytes(raw)
            (records_path/"clock.json").write_bytes(P["encode"](clock))
            self.assertRaises(ValueError,P["stopped"],folder,pin)
            report=P["replay"](folder,pin)
            self.assertTrue(report["all_exact"])
            self.assertRaises(ValueError,P["replay"],folder,pin,"1"*64)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--parent",type=Path)
    options,rest=cli.parse_known_args()
    PARENT = options.parent
    unittest.main(argv=["tests",*rest])
