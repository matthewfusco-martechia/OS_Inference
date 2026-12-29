"""CPU-only, synthetic event streams plus reviewed source. No kit or actual evidence."""
import json
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))
T = C["T"]
digest,encode = C["digest"],C["encode"]
A,B,D,E,H = (str(i)*64 for i in range(1,6))


def upstream():
    nr = dict(decision="synthetic_chain_match",stage=T["BAND"],sha256=H,failures=[],
              checked_events=39,expected_events=39,bf16=509524992,fp32=276779008,
              fp32_extra=[120,140,160,220],child=0,outer=0,timing=False,reader_allowed=False)
    return dict(plan=D,terminal=E,outer_code=0,short_plan=A,short_terminal=B,
                verified=True,spent=True,phase="checked",exit_code=0,status=0,interrupt=False,
                reason=None,timing=False,reader_allowed=False,events_sha256=H,samples=1,
                sampled_peak=800,numerical=nr)


class Long(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = C["plan"]()
        cls.files = T["render"]()
        cls.host = cls.files["Probe.swift"].decode()

    def rows(self):
        rows = list(C["expected"](self.plan["source"]))
        for i,r in enumerate(rows):
            if "peak" in r:
                r["peak"] = 1500000000+i
            if "fp32_extra" in r:
                r["fp32_extra"] = [r["rows"]*j for j in (4,5,6,7)]
            if "extra" in r:
                r["extra"] = [88,88]
        return rows

    def replay(self,rows,child=0,outer=0,stage=None,sha=None,tail=b""):
        data = b"".join(map(encode,rows))+tail
        return C["replay"](data,stage or self.plan["stage"],sha or digest(data),child,outer)

    def test_sources(self):
        meta = json.loads(self.files["manifest.json"])
        self.assertEqual(meta["parent"],T["BAND"])
        self.assertEqual(meta["origin"],"original-pbench")
        self.assertEqual(meta["external"],{"sourcem5fused/"+k:h for k,h in T["EXT"].items()})
        self.assertEqual(set(meta["sources"])-self.files.keys(),set(T["EXT"]))
        for key,pin in meta["sources"].items():
            if key not in T["EXT"]:
                self.assertEqual(digest(self.files[key]),pin)
            if key.endswith(".swift"):
                self.assertIn((pin+"  "+key).encode(),self.files["build.sh"])
        for key in ("M5AttentionNext.swift","M5AttentionNextSource.swift","M5Packed.swift",
                    "M5UnifiedPair.swift","M5UnifiedFusion.swift"):
            plan = json.loads((T["REVIEW"]/T["PLAN"]).read_bytes())
            self.assertEqual(digest(self.files[key]),plan["hashes"]["sourcem5attnl/"+key])
        for token in ('M5AttentionNext.run("resident",q,state,k,v,start,scale)',
                      'LongBand.run(q, token, start, band, scale)',
                      'q_shape[2], keyDense_shape[1]','x.shape == [1,start+m,8,128]',
                      'Array(x.asData(access: .noCopy).strides.suffix(3)) == [1024,128,1]',
                      'let mode = role == 0 ? "nax64" : "naxlocal64"',
                      'LongFusion.run(post,g,u) : M5UnifiedFusion.run(post,g,u)',
                      'x.shape == [1,8,cap,pitch]', 'cap == 33792', 'OS_LONG_BAND_GATE'):
            self.assertIn(token,self.host)
        self.assertLess(self.host.index("eval(out)"),self.host.index("let gate = project"))
        self.assertIn("let down = project(3,active)",self.host)
        self.assertNotIn("ShortBand",self.host)
        self.assertNotIn("OSCILLA_MODEL_DIR",self.host)
        self.assertEqual(self.host.count("M5AttentionNext.convert("),1)

    def test_fusion_capture_scope(self):
        full = self.files["M5UnifiedFusion.swift"].decode()
        band = self.files["LongFusion.swift"].decode()
        audit = self.files["LongCapture.swift"].decode()
        def body(t):
            return t.split('source: """')[1].split('"""')[0]
        self.assertEqual(body(full),body(band))
        self.assertEqual(body(full),body(audit).replace("gateCheck, upCheck, ",""))
        self.assertIn("[512, 508, 507].contains",band)
        self.assertIn("guard !capture.isEmpty",audit)
        self.assertIn("(.float32",self.host)
        self.assertIn("gateAudit.store_rows",audit)
        self.assertIn("upAudit.store_rows",audit)
        self.assertIn("guard let audit = LongCapture.run(values[3]",self.host)
        self.assertIn("let sums = [o,audit[1],audit[2],d]",self.host)
        edits = T["edits"]()
        anchor = T["ARG"]+"\n"+T["ACTIVE"]
        self.assertIn("device float* gateCheck",T["change"](anchor,edits))
        for invalid in (anchor*2,T["ARG"],T["ACTIVE"]):
            with self.assertRaises(ValueError):
                T["change"](invalid,edits)
        with self.assertRaises(ValueError):
            T["fusion"](full.replace("activeRows","unexpected"),True)

    def test_signed_offsets_and_tail(self):
        self.assertEqual((self.plan["primary_projection_groups"],self.plan["paired_gate_up_groups"],
                          self.plan["attention_groups"]),(337920,261120,19200))
        for n,local in ((80,False),(80,True),(544,True)):
            for tail in (507,508):
                rows = list(C["dispatch"](tail,1536,n,local))
                self.assertEqual(sum(v-u for u,v,_ in rows),n*tail)
                self.assertEqual(sum(1 for a,b,c in rows if b-a==tail-448),n)
        self.assertEqual(list(C["dispatch"](507,1536,80,False))[1],(1536,1600,1))
        self.assertEqual(list(C["dispatch"](507,1536,80,True))[1],(1600,1664,0))
        for bad in ((511,1536,544,True),(508,512,544,True),(508,1536,544,False),
                    (2048,0,80,False),(507,1536,272,True),(512,1536,80,True)):
            with self.assertRaises(ValueError):
                list(C["dispatch"](*bad))

    def test_history_and_mask(self):
        self.assertEqual(self.plan["visible_pairs_per_head"],sum(range(2045,32704)))
        self.assertEqual(self.plan["masked_slabs_per_head"],1406)
        self.assertEqual(sum(s%32!=0 for s,m in C["CASES"]),14)
        addr = C["address"]
        for s,m in C["CASES"]:
            dest,history = addr(s,m,s-1,7,127)
            self.assertEqual(history,("packed",(7*33792+s)*16-1,(7*33792+s)*2-1,28))
            self.assertNotEqual(history[1],(7*(s+m)+s)*16-1)
            self.assertEqual(dest,s*1024-1)
            self.assertEqual(addr(s,m,s,0,0),(s*1024,("live",0)))
            self.assertEqual(addr(s,m,s+m-1,7,127),((s+m)*1024-1,("live",m*1024-1)))
            with self.assertRaises(ValueError):
                addr(s,m,s+m,0,0)
        raw = self.files["LongSources.swift"].decode()
        self.assertIn("((tid.x - baseTile) * BQ * 40 + tid.y)",raw)
        self.assertIn("denseK + kb * BK * 1024 + head * BD",raw)
        self.assertNotIn("head * kL + kb * BK",raw)
        # Shortening qL at fixed kL makes invisible positions visible.
        self.assertEqual(4088-512-(2044+512),1020)

    def test_separate_stages(self):
        T["approve_band"](D,E,0,lambda *_:upstream(),A,B)
        for key,bad in (("short_plan",H),("short_terminal",H),("verified",1),("sampled_peak",12<<30),
                        ("timing",True),("status",1),("samples",0),("reason","failure")):
            with self.assertRaises(ValueError):
                T["approve_band"](D,E,0,lambda *_:dict(upstream(),**{key:bad}),A,B)
        for key,bad in (("checked_events",38),("stage",H),("fp32_extra",[12,12,1,12]),
                        ("sha256",A),("bf16",0),("outer",False)):
            row = upstream()
            row["numerical"][key]=bad
            with self.assertRaises(ValueError):
                T["approve_band"](D,E,0,lambda *_:row,A,B)
        for args in ((A,E,0),(D,E,False),(D,E,1)):
            with self.assertRaises(ValueError):
                T["approve_band"](*args,lambda *_:upstream(),A,B)
        fail = lambda *_: self.fail("unexpected private dependency call")
        for pin in (T["BAND"],self.plan["stage"]):
            with self.assertRaises(ValueError):
                T["compose"](pin,(A,B,1),(D,E,0),fail,fail,fail)
        for raw in ({},{k:b"synthetic" for k in T["EXT"]}):
            with self.assertRaises(ValueError):
                T["headers"](raw)

    def test_complete_and_controls(self):
        rows = self.rows()
        result = self.replay(rows)
        self.assertEqual(result["decision"],"synthetic_fused_match")
        self.assertFalse(result["timing"] or result["reader_allowed"])
        self.assertEqual(result["checked_events"],result["expected_events"])
        self.assertEqual(result["checked_events"],213)
        self.assertEqual(result["live_bf16"],30659*(6*5120+17408))
        self.assertEqual(result["auxiliary_bf16"],30659*2*17408)
        self.assertEqual(result["dense_bf16"],565123072)
        self.assertEqual(result["projection_diagnostic_fp32"],1381371904)
        self.assertEqual(result["coordinate_trace_fp32"],397797120)
        self.assertEqual(result["coordinate_trace_extra"],88*15)
        self.assertEqual(result["fp32_extra"],[30659*j for j in (4,5,6,7)])
        self.assertEqual(self.replay(rows,outer=1)["failures"],["outer guard"])
        for kw in ({"child":1},{"tail":b"partial"}):
            self.assertEqual(self.replay(rows,**kw)["decision"],"stop")
        for kw in ({"sha":A},{"outer":False},{"stage":T["BAND"]}):
            with self.assertRaises(ValueError):
                self.replay(rows,**kw)

    def test_rejection_and_widened_fp32(self):
        for phase,key,bad in (("dense","diff",1),("oracle","diff",1),("coordinate_trace","bad32",1),
                              ("coordinate_trace","extra",[0,0]),("coordinate_trace","extra",[1,2]),
                              ("full","fp32_extra",[5,0,2,3]),("chain","fp32_extra",[1,1,0,1]),
                              ("chain","diff32",[0,1,0,0]),("chain","casts",[0,0,1,0]),
                              ("chain","diff16",[0]*8+[1]),("band","guard_diff",1),("join","diff",1)):
            rows = self.rows()
            i = next(i for i,r in enumerate(rows) if r["event"]==phase)
            rows[i][key]=bad
            stopped = self.replay(rows[:i+1],child=1)
            self.assertEqual(stopped["decision"],"stop")
            self.assertEqual(stopped["checked_events"],i)
            with self.assertRaises(ValueError):
                self.replay(rows)
        rows = self.rows()
        i = next(i for i,r in enumerate(rows) if r["event"]=="chain" and r["rows"]==507)
        rows[i]["fp32_extra"][2]+=1
        self.assertEqual(self.replay(rows[:i+1])["checked_events"],i)
        for reason in ("fusion","separate activation","captured activation","trace"):
            result = self.replay(rows[:i]+[dict(event="stop",reason=reason)],child=1)
            self.assertIn("stop "+reason,result["failures"])

    def test_drift(self):
        for phase,key,bad in (("coordinate_trace","visible",1),("dense","capacity",32768),
                              ("shape","m",2044),("coordinate_trace","extra",[False,False]),
                              ("full","fp32_extra",[999999999,1,1,1]),
                              ("chain","band",1),("band","rows",511)):
            rows = self.rows()
            next(r for r in rows if r["event"]==phase)[key]=bad
            with self.assertRaises(ValueError):
                self.replay(rows)
        self.assertEqual(self.replay(self.rows()[:-1])["decision"],"stop")
        self.assertEqual(self.replay([])["decision"],"stop")


if __name__=="__main__":
    unittest.main()
