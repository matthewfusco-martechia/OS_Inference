"""Synthetic offline replay, geometry and source checks. No SDK or device calls."""
from pathlib import Path
from argparse import ArgumentParser
import json
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
s=runpy.run_path(str(HERE/"stagger.py"))
gen=s["gen"]
PARENT=None
PIN="d"*64


def events():
    for p,g in s["CASES"]:
        end=p["start"]+p["m"]
        short=p["n"]==8192
        yield dict(p,**g,event="start",device="Apple M5 Pro",ram_bytes=48<<30,
                   source=s["SOURCE"],phase="full",methods=["resident","staggered"])
        yield dict(event="dense",words=2048*end,ns=10,diff=0)
        yield dict(event="guards",unsupported=18,short=g["values"] if short else 0)
        yield dict(event="trace",**s["trace_shape"](p),bad32=0,nonfinite=0,bad_route=0,
                   resident_diff=0,staggered_diff=0,peak=1<<30)
        for method in s["METHODS"]:
            yield dict(event="warm",method=method,diff=0,bad=0,peak=1<<30)
        for i,j in enumerate((0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0)):
            yield dict(event="sample",trial=i,method=s["METHODS"][j],diff=0,bad=0,
                       ns=(999 if short else 90) if j else 100,before=30,peak=30+2*g["values"])
    yield dict(event="done")


def frame(rows, pin=PIN, **fields):
    raw=b"".join(json.dumps(r).encode()+b"\n" for r in rows)
    clock=dict(registration=pin,samples_sha256=s["digest"](raw),exit=0,start_power="AC Power",
               end_power="AC Power",swapouts=0,unchanged=True,elapsed_ns=1_000_000,wall_ns=1_000_001)
    clock.update(fields)
    return raw,clock


def analyze(rows, **fields):
    return s["analyze"](*frame(rows,**fields),PIN)


class Schedule(unittest.TestCase):
    def test_same_work_and_rendezvous(self):
        # Explicit lane groups, actual bounds and unchanged partial rows.
        qk=[("qk",i) for i in range(8)]
        soft=["scale","max","exp","factor","sum","rescale"]
        pv=[("pv",j,i) for j in range(0,8,2) for i in (0,1)]
        expected=qk+soft+pv
        for sg in range(4):
            tasks=qk+(soft if sg%2==0 else [])+["sync"]+([] if sg%2==0 else soft)+pv
            self.assertEqual(tasks.count("sync"),1)
            self.assertEqual([u for u in tasks if u!="sync"],expected)
        total=0
        for p,g in s["CASES"]:
            begin,m=p["start"],p["m"]
            end=begin+m
            for row in range(0,m,64):
                visible=(begin+row)//32
                limit=min((begin+row+95)//32,(end+31)//32)
                self.assertIn(limit-visible,(2,3))
                self.assertEqual(limit,(begin+min(row+64,m)+31)//32)
                self.assertLessEqual(visible*32,begin+row)
                for sg in range(4):
                    self.assertGreaterEqual(min(16,m-row-16*sg),11)
                if p["n"]==32704:
                    total+=visible*40*39
            audit=s["trace_shape"](p)
            self.assertEqual((audit["visible"],audit["slabs"]),(visible,limit))
            self.assertLessEqual(4*(audit["fp32_words"]+audit["route_words"]),188932096)
        self.assertEqual(total,405500160)

    def test_address_bijection(self):
        ranges=[(16*i,16) for i in range(8)]+[(128,16),(144,2),(146,16),(162,2),
                (164,2),(166,2),(168,64)]
        ranges.extend((232+16*(j+i),16) for j in range(0,8,2) for i in (0,1))
        self.assertEqual([k for off,n in ranges for k in range(off,off+n)],list(range(360)))
        for slab in (0,1021):
            for sg in range(4):
                for lane in range(32):
                    i=slab*128+sg*32+lane
                    self.assertEqual(i//32%2,sg%2)
                    self.assertLess(i*361+360,1022*128*361)

    def test_journal(self):
        self.assertEqual(s["meta"]["group"],[32,4,1])
        self.assertEqual(s["meta"]["shared_bytes"],0)
        self.assertEqual(s["layout"](s["meta"],PIN,s["OBJECTS"])["gate"]["fp32_trace_words"],424364544)
        with self.assertRaises(ValueError):
            s["layout"](s["meta"],PIN,{})
        with self.assertRaises(ValueError):
            s["layout"](dict(s["meta"],group=[32,2,1]),PIN,s["OBJECTS"])

    def test_source(self):
        if not PARENT:
            self.skipTest("Optional --parent sourcem5attnl")
        files=s["generated"](PARENT)
        base=files[gen["HEADER"]].decode()
        swift=files["M5StaggerSource.swift"].decode()
        timed=swift.split("    static let auditA")[0]
        section=gen["section"]
        plain=section(base,gen["FIRST"],gen["EDGE"])
        new=section(timed,gen["FIRST"],gen["EDGE"])
        suffix=section(base,gen["EDGE"],"  // Normalize output")
        self.assertEqual(section(timed,gen["EDGE"],"  // Normalize output"),suffix)
        soft=section(plain,"    // Scale S",gen["SIMD"])
        mid=section(plain,"        if constexpr (BV == 128)","        STEEL_PRAGMA_UNROLL")
        self.assertEqual(new.count("threadgroup_barrier("),1)
        self.assertEqual(new.count(gen["SIMD"]),1)
        self.assertNotIn("auditPtr",timed)
        x,y=new.split(gen["RENDEZVOUS"])
        self.assertTrue(x.endswith("    }\n") and y.startswith(gen["POST"]))
        q,early=x.split(gen["PRE"])
        late,rest=y[len(gen["POST"]):].split(gen["SIMD"])
        self.assertEqual(early,late)
        clean="".join(l[2:] if l.strip() else l for l in early[:-6].splitlines(True))
        self.assertEqual(clean,soft)
        self.assertEqual(q+clean+gen["SIMD"]+rest,plain.replace(mid,""))
        self.assertEqual(swift.count("auditPtr[360]"),5)
        self.assertEqual(swift.count("auditSlot * 4u + 3u;"),2)
        self.assertNotIn("@PHASE@",swift)
        self.assertEqual(swift.count("uint auditLane"),2)
        self.assertEqual(swift.count("O += tm * int(128);"),2)
        self.assertEqual(swift.count("O += tm * int(5120);"),1)
        bench=files[gen["BENCH"]].decode()
        self.assertIn("try StaggerAudit.observe",bench)
        sample=section(bench,"let before = Memory.activeMemory","let peak = Memory.peakMemory")
        self.assertTrue(sample.index("let begin")<sample.index("try output(method)")<
                        sample.index("eval(y)")<sample.index("synchronize()")<sample.index("let ns"))
        wrapper=files["M5Stagger.swift"].decode()
        self.assertIn('M5AttentionNext.convert(mode, state, keys, values, start)',wrapper)
        self.assertEqual(wrapper.count("threadGroup: (32, 4, 1)"),2)
        with self.assertRaises(ValueError):
            gen["stagger"](plain.replace("row_reduce<SumOp>","row_reduce<Other>"))


class Gate(unittest.TestCase):
    def test_exact_boundary_and_short_exclusion(self):
        out=analyze(events())
        self.assertTrue(out["complete"] and out["advance_to_first_reads"])
        self.assertFalse(out["promotion"] or out["eligible_for_release"])
        self.assertEqual(out["long_totals"]["saved_pct"],10)
        self.assertEqual(out["long_totals"]["useful_ops"]*39,425453755883520)
        p=out["progress"]
        self.assertEqual((p["kv_words"],p["output_words"]),(602869760,188426240))
        self.assertEqual((p["fp32_words"],p["route_words"]),(424364544,1178368))
        self.assertEqual((p["completed_timed_samples"],p["unsupported_checks"]),(288,324))
        rows=list(events())
        for r in rows[-17:-1]:
            if r["method"]=="staggered":
                r["ns"]+=1
        self.assertFalse(analyze(rows)["advance_to_first_reads"])

    def test_order_and_growth(self):
        for arm in (0,1):
            rows=list(events())
            for r in rows:
                if r["event"]=="sample" and r["method"]=="staggered":
                    r["ns"]=100 if s["ORDER"][r["trial"]//2*2]==arm else 60
            report=analyze(rows)
            self.assertEqual(report["long_totals"]["saved_pct"],20)
            self.assertFalse(report["advance_to_first_reads"])
        rows=list(events())
        rows[7]["peak"]+=1
        self.assertFalse(analyze(rows)["advance_to_first_reads"])

    def test_invalid(self):
        for idx,key,bad in [(0,"n",32704),(0,"source",PIN),(1,"ns",False),(2,"short",0),
                            (3,"visible",1),(3,"fp32_words",1),(3,"head",20),(3,"peak",1),
                            (4,"method","staggered"),(7,"before",True),(7,"trial",0),(7,"ns",0)]:
            rows=list(events())
            rows[idx][key]=bad
            with self.assertRaises(ValueError):
                analyze(rows)
        for rows in (list(events())+[None],list(events())[:-1],list(events())[1:]):
            with self.assertRaises(ValueError):
                analyze(rows)
        with self.assertRaises(ValueError):
            analyze(events(),elapsed_ns=2)
        with self.assertRaises(ValueError):
            analyze(events(),samples_sha256=PIN)

    def test_replay_rejections(self):
        for idx,key in [(1,"diff"),(3,"bad_route"),(3,"nonfinite"),(3,"staggered_diff"),
                        (3,"bad32"),(4,"bad"),(7,"diff"),(8,"peak")]:
            rows=list(events())[:idx+1]
            rows[idx][key]=1 if key!="peak" else 12<<30
            out=analyze(rows,exit=1)
            self.assertFalse(out["complete"] or out["advance_to_first_reads"])
            self.assertEqual(out["first_failure"]["observed"][key],rows[idx][key])
            self.assertNotIn("long_totals",out)
            with self.assertRaises(ValueError):
                analyze(rows,exit=0)
        for args in (dict(exit=-9),dict(exit="timeout"),dict(end_power="other"),dict(swapouts=1),
                     dict(unchanged=False),dict(elapsed_ns=s["LIMIT"]+1),dict(wall_ns=600_000_000)):
            self.assertFalse(analyze(events(),**args)["advance_to_first_reads"])

    def test_archive_and_partial(self):
        raw=s["encode"](s["layout"](s["meta"],PIN,s["OBJECTS"]))
        pin=s["digest"](raw)
        trials,clock=frame(events(),pin)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            box=Path(tmp)/"records"
            box.mkdir()
            (box/"plan.json").write_bytes(raw)
            (box/"samples.jsonl").write_bytes(trials)
            (box/"clock.json").write_bytes(s["encode"](clock))
            out=s["replay"](tmp,pin)
            s["replay"](tmp,pin,out["evidence_sha256"])
            for args in ((tmp,PIN),(tmp,pin,PIN)):
                with self.assertRaises(ValueError):
                    s["replay"](*args)
            (box/"clock.json").unlink()
            (box/"samples.jsonl").write_bytes(trials[:trials.index(b"\n")+1]+b"{")
            with self.assertRaises(ValueError):
                s["replay"](tmp,pin)
            out=s["replay"](tmp,pin,partial=True)
            self.assertFalse(out["complete"] or out["advance_to_first_reads"])
            self.assertEqual(out["trailing_bytes"],1)
            self.assertEqual(out["progress"]["started"],1)
            self.assertIn("interrupted_at_dense",out["failures"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--parent",type=Path)
    args,other=p.parse_known_args()
    PARENT=args.parent
    unittest.main(argv=[__file__,*other])
