"""No device, compiler, checkpoint or private observations required."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy
import unittest


HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"schedule.py"))
G=S["gen"]
PARENT=None
PIN="a"*64


def events():
    events=[]
    for pos,geo in S["CASES"]:
        end=pos["start"]+pos["m"]
        short=pos["n"]==8192
        events.extend((
          dict(event="start",phase="full",device="Apple M5 Pro",ram_bytes=48<<30,
               source=S["SOURCE"],methods=["resident","scheduled"],**pos,**geo),
          dict(event="dense",words=2048*end,diff=0,ns=10),
          dict(event="guards",short=geo["values"] if short else 0,unsupported=18),
          dict(event="trace",**S["trace_shape"](pos),resident_diff=0,scheduled_diff=0,
               bad_route=0,bad32=0,nonfinite=0,peak=1<<30)))
        for method in ("resident","scheduled"):
            events.append(dict(event="warm",method=method,bad=0,diff=0,peak=1<<30))
        for i,j in enumerate((0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0)):
            ns=(1000 if short else 90) if j else 100
            events.append(dict(event="sample",trial=i,method=("resident","scheduled")[j],
                          bad=0,diff=0,ns=ns,before=128,peak=128+geo["values"]*2))
    return events+[dict(event="done")]


def frame(rows,pin=PIN,**kwargs):
    raw=b"".join((json.dumps(e)+"\n").encode() for e in rows)
    clock=dict(registration=pin,samples_sha256=S["digest"](raw),unchanged=True,
               elapsed_ns=1_000_000,wall_ns=1_000_001,start_power="AC Power",end_power="AC Power",
               exit=0,swapouts=0)
    clock.update(kwargs)
    return raw,clock,pin


def analyze(data,**kwargs):
    return S["analyze"](*frame(data,**kwargs))


class Schedule(unittest.TestCase):
    def test_ordinary_operands(self):
        # Original 16x16 register map for a single row panel. Mixed
        # descriptor ownership itself must be tested on silicon.
        for width in (32,64,128):
            seen=set()
            for lane in range(32):
                for i in range(width//2):
                    frag,e=divmod(i,8)
                    row=((lane>>2)&4)+((lane>>1)&3)+8*(e>>2)
                    col=16*frag+4*(((lane>>2)&2)+(lane&1))+e%4
                    seen.add((row,col))
            self.assertEqual(seen,{(r,c) for r in range(16) for c in range(width)})
        for head in range(8):
            base=head*128
            k16={base+1024*r+16*p+i for p in range(8) for r in range(32) for i in range(16)}
            v16={base+1024*(16*step+r)+32*p+i for p in range(4)
                 for step in range(2) for r in range(16) for i in range(32)}
            keys={base+1024*r+c for r in range(32) for c in range(128)}
            vals={base+1024*r+64*j+c for j in range(2) for r in range(32) for c in range(64)}
            self.assertEqual(k16,keys)
            self.assertEqual(v16,vals)
            self.assertLess(max(keys|vals),32*1024)
        self.assertEqual([sum(i//5==h for i in range(40)) for h in range(8)],[5]*8)

    def test_shape_and_seams(self):
        direct=remaining=0
        for p,_ in S["CASES"]:
            start,m=p["start"],p["m"]
            end=start+m
            for q in range(0,m,64):
                visible=(start+q)//32
                stop=min((end+31)//32,(start+q+95)//32)
                self.assertLessEqual(visible*32,start+q)
                self.assertLessEqual(visible*32,end)
                self.assertEqual(stop,(start+min(m,q+64)+31)//32)
                self.assertIn(stop-visible,(2,3))
                if p["n"]==32704:
                    direct+=visible
                    remaining+=stop-visible
            shape=S["trace_shape"](p)
            self.assertEqual(shape["slabs"],stop)
            self.assertEqual(shape["visible"],visible)
        self.assertGreater(direct,100*remaining)
        self.assertEqual(sum(S["trace_shape"](p)["fp32_words"] for p,_ in S["CASES"]),216971776)

    def test_registration(self):
        layout=S["layout"](S["meta"],"b"*64,S["OBJECTS"])
        self.assertEqual(layout["driver"],S["digest"]((HERE/"schedule.py").read_bytes()))
        self.assertEqual(layout["gate"]["fp32_trace_words"],216971776)
        self.assertEqual(layout["gate"]["minimum_pct"],10)
        self.assertEqual(layout["methods"],["resident","scheduled"])
        self.assertFalse(layout["gate"]["allow_promotion"])
        self.assertRaises(ValueError,S["layout"],S["meta"],"0"*64,S["OBJECTS"])
        self.assertRaises(ValueError,S["layout"],dict(S["meta"],score=[16,32,16]),"a"*64,S["OBJECTS"])
        self.assertIs(S["run"].__globals__["inputs"],S["inputs"])
        self.assertIs(S["inputs"].__globals__["_inputs"],S["_inputs"])
        self.assertIs(S["_inputs"].__globals__["generated"],S["generated"])
        self.assertEqual(layout["mpp"],S["MPP"])
        self.assertEqual(S["run"].__globals__["PROBE"],"slabschedule")

    def test_optional_parent(self):
        if PARENT is None:
            self.skipTest("optional --parent reads two pinned original Swift source files")
        files=S["generated"](PARENT.resolve()/"sourcem5attnl")
        for file,pin in S["meta"]["staged"].items():
            self.assertEqual(S["digest"](files[file]),pin)
        old=files[G["HEADER"]].decode()
        all_src=files["M5ScheduledSource.swift"].decode()
        section=G["section"]
        def source(text,key):
            return section(text,'    static let '+key+' = ###"""\n','\n"""###').split('\n',1)[1]
        a=source(old,"resident")
        b=source(all_src,"resident")
        first,end=G["FIRST"],G["EDGE"]
        self.assertEqual(a[a.index(end):],b[b.index(end):])
        self.assertEqual(section(a,"    // Scale S","    // Do O"),
                         section(b,"    // Scale S","    if (layoutOK) {\n      STEEL_PRAGMA_UNROLL\n"
                                 "      for (short i = 0; i < 16; ++i) cp[i]"))
        for s in (b,source(all_src,"auditB")):
            wide=section(s,first,end)
            self.assertEqual((wide.count("qkOp.run("),wide.count("pvOp.run(")),(1,1))
            self.assertEqual(wide.count("threadgroup_barrier("),1)
            self.assertEqual(wide.count("simdgroup_barrier("),1)
            self.assertNotIn("::mma(",wide)
            self.assertIn("side == 1",wide)
            self.assertNotIn("threadgroup ",wide)
        self.assertNotIn("auditPtr",b)
        for k in ("auditA","auditB","auditShort"):
            src=source(all_src,k)
            self.assertEqual(src.count("auditPtr[184]"),2)
            self.assertEqual(src.count("auditPtr[120 + auditJ]"),2)
            self.assertEqual(src.count("qkOp.run("),int(k=="auditB"))
        self.assertRaises(ValueError,G["scheduled"],a.replace("row_reduce<MaxOp>","other"))
        bridge=files["M5Scheduled.swift"].decode()
        self.assertIn("m > 2044 ? unchanged : changed",bridge)
        self.assertIn("q.dim(2) < 2047",bridge)
        self.assertIn('M5AttentionNext.convert(mode, state, keys, values, start)',bridge)
        bench=files[G["BENCH"]].decode()
        self.assertIn(': M5AttentionNext.run("resident", q, state, k, v, start, scale)',bench)
        self.assertIn('guard M5Scheduled.selected(n, q, state, k, v, start, scale) == nil',bench)
        timed=section(bench,"let before = Memory.activeMemory","let peak = Memory.peakMemory")
        self.assertLess(timed.index("let begin"),timed.index("try output(method)"))
        self.assertLess(timed.index("eval(y)"),timed.index("synchronize()"))
        self.assertLess(timed.index("synchronize()"),timed.index("let ns"))


class Replay(unittest.TestCase):
    def test_gate_and_exclusion(self):
        result=analyze(events())
        self.assertTrue(result["advance_to_first_reads"])
        self.assertFalse(result["reader_authorized"] or result["promotion"] or result["eligible_for_release"])
        self.assertEqual(result["long_totals"]["saved_pct"],10)
        self.assertEqual(result["long_totals"]["scheduled_x2_ns"],2700)
        self.assertEqual(result["long_totals"]["useful_ops"]*39,425453755883520)
        p=result["progress"]
        self.assertEqual((p["kv_words"],p["output_words"]),(602869760,188426240))
        self.assertEqual((p["fp32_words"],p["route_words"]),(216971776,1178368))
        self.assertEqual(p["completed_timed_samples"],288)
        data=events()
        for x in data[-17:-1]:
            if x["method"]=="scheduled":
                x["ns"]+=1
        self.assertFalse(analyze(data)["advance_to_first_reads"])

    def test_both_orders_and_memory(self):
        for first in (0,1):
            rows=events()
            # Amplify one order across every 32K shape. Other direction
            # improves enough to clear the pooled threshold.
            for x in rows:
                if x["event"]=="sample" and x["method"]=="scheduled":
                    x["ns"]=101 if S["ROUNDS"][x["trial"]//2][0]==first else 70
            result=analyze(rows)
            self.assertTrue(result["long_totals"]["at_least_ten_percent"])
            self.assertFalse(result["advance_to_first_reads"])
        data=events()
        self.assertEqual(data[-3]["method"],"scheduled")
        data[-3]["peak"]+=1
        self.assertFalse(analyze(data)["advance_to_first_reads"])
        for issue in ({"exit":"timeout"},{"unchanged":False},{"swapouts":1},{"end_power":"other"}):
            self.assertFalse(analyze(events(),**issue)["complete"])

    def test_trace_failure_and_no_partial_credit(self):
        rows=events()
        i=3*22+3
        for field in ("scheduled_diff","bad32","bad_route","nonfinite","peak"):
            rows=events()[:i+1]
            rows[-1][field]=1 if field!="peak" else 12<<30
            report=analyze(rows,exit=1)
            self.assertIn("mismatch_or_memory_at_trace",report["failures"])
            self.assertEqual(report["first_failure"]["observed"][field],rows[-1][field])
            self.assertNotIn("long_totals",report)
            self.assertFalse(report["advance_to_first_reads"])
            self.assertRaises(ValueError,analyze,rows)
        data=events()
        data[i]["staggered_diff"]=data[i].pop("scheduled_diff")
        self.assertRaises(ValueError,analyze,data)
        data=events()
        data[i]["fp32_words"]+=1
        self.assertRaises(ValueError,analyze,data)
        data=events()
        data[6],data[7]=data[7],data[6]
        self.assertRaises(ValueError,analyze,data)

    def test_partial_archive_and_binding(self):
        with TemporaryDirectory(dir=HERE) as temp:
            root=Path(temp)
            rec=root/"records"
            rec.mkdir()
            raw=S["gen"]["encode"](S["layout"](S["meta"],"1"*64,S["OBJECTS"]))
            (rec/"plan.json").write_bytes(raw)
            pin=S["digest"](raw)
            sample=rec/"samples.jsonl"
            sample.write_bytes(b'{"unterminated"')
            result=S["replay"](root,pin,partial=True)
            self.assertFalse(result["complete"])
            self.assertRaises(ValueError,S["replay"],root,pin)
            self.assertRaises(ValueError,S["replay"],root,pin,"2"*64,True)
            raw,clock,_=frame(events(),pin)
            sample.write_bytes(raw)
            (rec/"clock.json").write_bytes(S["gen"]["encode"](clock))
            complete=S["replay"](root,pin)
            self.assertTrue(complete["complete"])
            self.assertRaises(ValueError,S["replay"],root,"2"*64)
            self.assertRaises(ValueError,S["replay"],root,pin,result["evidence_sha256"])


if __name__=="__main__":
    cli=ArgumentParser(add_help=False)
    cli.add_argument("--parent",type=Path)
    args,rest=cli.parse_known_args()
    PARENT=args.parent
    unittest.main(argv=["tests",*rest])
