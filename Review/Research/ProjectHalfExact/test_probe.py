"""Portable arithmetic witnesses, schedule and adversarial replay checks. No device use."""
from copy import deepcopy
import math
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"probe.py"))
S=P["S"]
F=S.F
sha=S.sha
enc=S.enc


def sealed(a):
    return "a"*64 if a else "b"*64


def events(charged=51):
    """Fabricated times and digests for validation tests only."""
    rows=[P["START"]]
    for i,(_,_,n,k,_) in enumerate(S.SHAPES):
        for j in range(5):
            src,route=P["routes"](i,j)
            tail=S.archive()[0][i][j-1] if j in (1,2) else sealed(1)
            rows.extend([dict(audit=i,fixture=j),
                         dict(input=src,words=8*n*k,first_step=0,bad32=0,bad16=0,
                              nonfinite=0,fp32=[sealed(1)]*2,bf16=[sealed(0)]*2,
                              reference_tail=tail,bad_route=0,route=route)])
    rows.append(dict(arithmetic_exact=True))
    for i in S.TIMED:
        _,_,n,k,tiles=S.SHAPES[i]
        data=sha(F.fixture(n,2)[0])
        rows.append(dict(timing=i,input=[data,sha(F.preconverted(n)),data]))
        for t,(mode,arm) in enumerate(S.ORDER):
            rate=[[32,55],[29,charged]][mode][arm]
            ns=2*16*n*k*tiles//(1000*rate)
            rows.append(dict(trial=t,arm=arm,mode=mode,words=16*n*tiles,gpu_ns=ns,host_ns=ns+10,
                             bad32=0,bad_route=0))
    return rows+[dict(complete=True)]


class Arithmetic(unittest.TestCase):
    def test_normal_or_zero(self):
        # For every BF16 encoding, validate the unshifted domain. Check extreme,
        # adjacent and interior significands for each exponent and allowed shift.
        for x in range(1<<16):
            lo,hi=F.bounds([x],True)
            e=(x>>7)&255
            self.assertEqual(lo<=0<=hi, (x&32767)==0 or 113<=e<=142)
            if x&127 not in (0,1,63,126,127):
                continue
            for d in range(-8,9):
                supported=(x&32767)==0 or 113<=e+d<=142
                self.assertEqual(lo<=d<=hi,supported)
                if supported:
                    actual=F.recode(x,d)
                    self.assertEqual(struct.pack("<H",actual),struct.pack("<e",math.ldexp(F.value(x),d)))
        self.assertEqual(F.recode(0x8000,8),0x8000)
        for x in (1,0x0080,0x7f80,0x7fff,0xff80,0x7f7f):
            self.assertIsNone(F.choose([x],[0x3f80]))
            with self.assertRaises(ValueError): F.recode(x,0)

    def test_full_panel_intersection(self):
        left=[0x3f80]*256
        right=[0xbf80]*1024
        right[-1]=109<<7
        self.assertEqual(F.choose(left,right),-4)
        left[0]=109<<7
        self.assertIsNone(F.choose(left,right))
        for x in [0x7f800000,0xffc00000,1,78<<23,176<<23]:
            self.assertIsNone(F.choose([x],[0x3f80],True))
        self.assertEqual(F.choose([0x80000000,79<<23,175<<23],[113<<7],True),0)
        self.assertIsNone(F.choose([0],[112<<7],True))
        for a,b in [(109,146),(146,109),(115,140)]:
            for sign in (0,32768):
                x=(a<<7)|91|sign
                w=(b<<7)|127
                d=F.choose([x],[w])
                def h(word):
                    return struct.unpack("<e",struct.pack("<H",word))[0]
                self.assertEqual(F.value(x)*F.value(w), h(F.recode(x,d))*h(F.recode(w,-d)))

    def test_fixtures(self):
        for i in range(3):
            self.assertEqual(F.fixture(64,i)[0], b"".join(S.D.S["fixture"](i,left)
                                                          for left in (True,False)))
        for n in (32,64,128):
            a=F.fixture(n,2)[0]
            b=F.preconverted(n)
            offset=16384 if n==128 else 0
            self.assertEqual(a[:offset],b[:offset])
            self.assertEqual(a[offset:],b"".join(struct.pack("<f",x)[2:] for x, in
                                                   struct.iter_unpack("<e",b[offset:])))
            self.assertEqual(F.fixture(n,3)[1],[16,16] if n==128 else [20,12])
            self.assertEqual(F.fixture(n,4)[1],[1,16])

    def test_archived_dyadic_answers(self):
        # Recreate all six FP32 output hashes with integer dots.
        for i,(_,_,n,k,_) in enumerate(S.SHAPES):
            blob=F.fixture(n,1)[0]
            width=4 if n==128 else 2
            at=8*16*32*width
            a=([round(x*8) for x, in struct.iter_unpack("<f",blob[:at])] if n==128
               else [round(F.value(x)*8) for x, in struct.iter_unpack("<H",blob[:at])])
            w=[round(F.value(x)*8) for x, in struct.iter_unpack("<H",blob[at:])]
            answer=bytearray()
            for r in range(8*16):
                for col in range(n):
                    idx=(r//16*n+col)*32
                    dot=sum(a[r*32+t]*w[idx+t] for t in range(32))
                    answer.extend(struct.pack("<f",dot*(k//32)/64))
            self.assertEqual(sha(answer),S.archive()[0][i][0])

    def test_dry(self):
        if not S.DEP.exists():
            self.skipTest("pinned public MLX checkout optional for replay")
        program=S.shader(S.DEP)
        self.assertEqual(sha(program),S.PROGRAM)
        self.assertEqual(program.count(b"simd_min(hi)"),6)
        self.assertEqual(program.count(b"hx_recode(a[s]"),4)
        self.assertIn(b"const device float* lhs",program)
        self.assertNotIn(b"simdgroup_multiply_accumulate",program)


class Replay(unittest.TestCase):
    def test_costs(self):
        x=P["analyze"](events(),0)
        self.assertTrue(x["complete"])
        self.assertFalse(x["promotion"])
        self.assertEqual(x["checked_trace_words"],84213760)
        self.assertEqual(x["timing_commands_including_warmups"],144)
        for n,s in x["sensitivity"].items():
            self.assertTrue(s["eligible_for_weight_test"])
            self.assertAlmostEqual(s["charged"]["weighted_tops"][1],51,places=3)
            self.assertGreater(s["required60_tops"],65)
            self.assertLess(s["required30_tops"],36)
        x=P["analyze"](events(36),0)
        s=x["sensitivity"]["8192"]
        self.assertTrue(s["hot"]["threshold_pass"])
        self.assertFalse(s["charged"]["threshold_pass"])
        self.assertFalse(s["eligible_for_weight_test"])

    def test_imbalance(self):
        data=events()
        # Three lost pairs balanced against a very fast median.
        j=data.index({"arithmetic_exact":True})+2
        for slot in range(j+4,j+16):
            row=data[slot]
            if row["mode"]==0 and row["arm"]:
                row["gpu_ns"]=row["host_ns"]=10**7
        result=P["analyze"](data,0)
        hot=result["results"][0]["hot"]
        self.assertEqual(hot["wins"],5)
        self.assertFalse(hot["direction_pass"])

    def test_exact_stop(self):
        a=events()[:3]
        a[-1].update(first_step=1,bad16=1,bad32=2,bf16=[sealed(1),sealed(0)],fp32=[sealed(1),sealed(0)])
        result=P["analyze"](a,0)
        self.assertEqual(result["failure"],"arithmetic_rejected")
        self.assertFalse(result["arithmetic_exact"])
        self.assertFalse(result["results"])
        with self.assertRaises(ValueError): P["analyze"](a+[{}],0)
        b=events()[:3]
        b[-1].update(bad_route=1,route=sealed(1))
        self.assertEqual(P["analyze"](b,0)["failure"],"route_rejected")
        c=events()[:-1]
        c[-1]["bad32"]=1
        x=P["analyze"](c,0)
        self.assertEqual(x["failure"],"timing_word_or_route_difference")
        self.assertFalse(x["results"])

    def test_mutations(self):
        original=events()
        for pos,name,value in [(0,"device","other"),(1,"fixture",2),(2,"words",True),
                               (2,"route",sealed(0)),(4,"reference_tail",sealed(1)),(4,"input",sealed(0)),
                               (2,"bad16",1),(-2,"trial",1),(-2,"arm",0),(-2,"mode",1),
                               (-2,"gpu_ns",0),(-2,"host_ns",1),(-2,"extra",1)]:
            changed=deepcopy(original)
            if changed[pos].get(name)==value:
                value=1-value
            changed[pos][name]=value
            with self.subTest(pos=pos,name=name), self.assertRaises(ValueError):
                P["analyze"](changed,0)
        for end in (0,2,10,len(original)-1):
            self.assertFalse(P["analyze"](original[:end],11)["complete"])
            with self.assertRaises(ValueError): P["analyze"](original[:end],0)
        self.assertFalse(P["analyze"](original,0,False)["complete"])

    def test_archive(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder=Path(tmp)
            records=folder/"records"
            records.mkdir()
            plan=P["plan"](sealed(1))
            pin=sha(plan)
            (records/"plan.json").write_bytes(plan)
            payload=b"".join(enc(row) for row in events())
            path=records/"events.jsonl"
            path.write_bytes(payload)
            with self.assertRaises(ValueError): P["replay"](folder,pin)
            self.assertFalse(P["replay"](folder,pin,partial=True)["complete"])
            c=dict(pin=pin,events=sha(payload),elapsed_ns=10**10,wall_ns=10**10,
                   power=["AC Power"]*2,swapouts=0,exit=0)
            (records/"clock.json").write_bytes(enc(c))
            got=P["replay"](folder,pin)
            self.assertTrue(got["complete"])
            with self.assertRaises(ValueError): P["replay"](folder,pin,sealed(1))
            for key,v in [("power",["AC Power","battery"]),("wall_ns",10**11),("swapouts",1)]:
                (records/"clock.json").write_bytes(enc(dict(c,**{key:v})))
                self.assertFalse(P["replay"](folder,pin)["complete"])
            path.write_bytes(payload+b"{}")
            with self.assertRaises(ValueError): P["replay"](folder,pin)


if __name__=="__main__":
    unittest.main()
