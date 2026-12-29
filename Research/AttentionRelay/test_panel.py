"""Inert synthetic parser records. These never represent measurements."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest


P=runpy.run_path(str(Path(__file__).with_name("panel.py")))
digest=lambda b:sha256(b).hexdigest()
AB=(0,1)
BA=(1,0)
ORDER=(AB,BA,BA,AB,BA,AB,AB,BA)


def fixture(paired):
    rows=[]
    def emit(kind,**fields):
        rows.append(dict(event=kind,**fields))
    emit("hello",operator=P["OPERATOR"],device="Apple M5 Pro",ram=48<<30,pairs=paired)
    for mode in ("audit","pairs") if paired else ("audit",):
        for n,w in ((8192,2048),(32704,2044)):
            if n==8192 and mode=="pairs":
                continue
            for i in range(1,n//w):
                start=i*w
                m=w-int(start+w==n)
                words=5120*m
                hashes=dict(input_sha256=digest(f"fixture-{n}-{i}".encode()),
                            ref_sha256=digest(f"oracle-{n}-{i}".encode()))
                emit("shape",n=n,start=start,m=m,capacity=512*((n+1599)//512),
                     seed=27+start+n,phase=mode)
                emit("dense",words=2048*(start+m),diff=0,bad=0,guards=12)
                emit("oracle",words=words,**hashes,peak=100)
                if n==8192:
                    emit("fallback",words=words,diff=0,bad=0)
                else:
                    if mode=="audit":
                        slabs=(start+m+31)//32
                        emit("trace",head=7*i%40,slabs=slabs,visible=(start+1984)//32,
                             fp32_words=128*(378*slabs+66),route_words=256*slabs,
                             tile_bf16=(m-1984)*128,resident_diff=0,relay_diff=0,
                             bad32=0,nonfinite=0,bad_route=0,peak=100)
                    for name in ("resident","relay"):
                        emit("warm",method=name,words=words,bad=0,diff=0,peak=100)
                    if mode=="pairs":
                        for j,pair in enumerate(ORDER):
                            for k,ix in enumerate(pair):
                                emit("sample",index=2*j+k,method=("resident","relay")[ix],
                                     words=words,bad=0,diff=0,peak=100,before=50,ns=1000-100*ix)
                emit("drained",peak=100,**hashes)
        if mode=="audit":
            emit("audit_end",shapes=18,traces=15)
    emit("done",samples=240 if paired else 0)
    return rows


def stream(rows):
    return b"".join((json.dumps(x,sort_keys=True)+"\n").encode() for x in rows)


def replay(rows,paired=True):
    data=stream(rows)
    return P["replay"](data,digest(data),paired=paired)


class Panel(unittest.TestCase):
    def test_source_ownership(self):
        raw=P["bench"]()
        self.assertEqual((len(raw),digest(raw)),(12197,P["DRIVER"]))
        self.assertEqual(P["ROUNDS"],ORDER)
        self.assertLess(raw.index(b'let ns = '),raw.index(b'let peak = Memory.peakMemory'))
        self.assertLess(raw.index(b'"audit_end"'),raw.index(b'measure(32704,start,ids)'))
        self.assertEqual(raw.count(b"threadgroup"),0)
        self.assertIn(b"OS_RELAY_ATTENTION",raw)
        self.assertNotIn(b"--pairs-only",raw)

    def test_audit_only(self):
        out=replay(fixture(False),False)
        self.assertFalse(out["operator_math_pass_only"])
        self.assertIsNone(out["totals"])
        self.assertEqual(out["audit_dense_words"],602869760)
        self.assertEqual(out["trace"]["sampled_words"],417680640)
        with self.assertRaises(ValueError):
            replay(fixture(False),True)

    def test_timing_gate_without_permission(self):
        out=replay(fixture(True))
        self.assertTrue(out["operator_math_pass_only"])
        self.assertEqual(out["totals"]["all"]["saved_pct"],10)
        self.assertEqual(out["checked_timed_words"],2511585280)
        self.assertFalse(out["dispatch"] or out["outer_guard_verified"] or out["reader_authorized"])

    def test_one_ns_and_order_effects(self):
        rows=fixture(True)
        for r in rows:
            if r["event"]=="sample" and r["method"]=="relay":
                r["ns"]=901
        self.assertFalse(replay(rows)["operator_math_pass_only"])
        for r in rows:
            if r["event"]=="sample" and r["method"]=="relay":
                r["ns"]=1000 if r["index"]%2==0 else 600
        out=replay(rows)
        self.assertTrue(out["totals"]["all"]["minimum"])
        self.assertFalse(out["operator_math_pass_only"])
        self.assertFalse(out["totals"]["relay_first"]["faster"])

    def test_growth_gate(self):
        rows=fixture(True)
        next(r for r in rows if r["event"]=="sample" and r["method"]=="relay")["peak"]+=1
        out=replay(rows)
        self.assertFalse(out["operator_math_pass_only"])
        self.assertEqual(out["extra_growth_starts"],[2044])

    def test_truncation(self):
        rows=fixture(True)
        for name in ("fallback","trace","audit_end","sample","done"):
            i=next(i for i,row in enumerate(rows) if row["event"]==name)
            for wrong in (rows[:i],rows[:i]+rows[i+1:],rows[:i]+rows[i:i+1]+rows[i:]):
                with self.assertRaises(ValueError):
                    replay(wrong)
        with self.assertRaises(ValueError):
            replay(rows+[rows[-1]])

    def test_raw_rejections(self):
        data=stream(fixture(True))
        with self.assertRaisesRegex(ValueError,"digest"):
            P["replay"](data,"a"*64,paired=True)
        for broken in (data[:-1],data+b"\n",data.replace(b'"ram":',b'"ram":1,"ram":',1),
                       *(data.replace(b'"ns": 1000',b'"ns": '+x,1)
                         for x in (b"NaN",b"-Infinity",b"1e999",b"true",b"-1",b"0"))):
            with self.assertRaises(ValueError):
                P["replay"](broken,digest(broken),paired=True)

    def test_mismatches(self):
        for event,k,bad in (("hello","pairs",1),("hello","device","Apple M4"),
                            ("hello","operator","a"*64),("shape","start",0),
                            ("oracle","input_sha256","a"*64),("oracle","ref_sha256","12345"),
                            ("drained","ref_sha256",digest(b"tamper")),("dense","diff",1),
                            ("fallback","bad",1),("trace","route_words",0),
                            ("trace","bad32",False),("trace","nonfinite",1),
                            ("warm","diff",1),("sample","bad",1),("sample","index",1),
                            ("sample","method","relay"),("sample","peak",12<<30),
                            ("sample","before",101),("sample","words",0)):
            rows=fixture(True)
            next(r for r in rows if r["event"]==event)[k]=bad
            with self.assertRaises(ValueError,msg=(event,k)):
                replay(rows)
        rows=fixture(True)
        for contact in [r for r in rows if r["event"] in ("oracle","drained")][-2:]:
            contact["input_sha256"]=digest(b"changed_reseed")
        with self.assertRaisesRegex(ValueError,"fixture changed"):
            replay(rows)


if __name__=="__main__":
    unittest.main()
