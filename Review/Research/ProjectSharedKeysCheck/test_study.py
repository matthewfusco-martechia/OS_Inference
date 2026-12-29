"""CPU-only mutations of synthetic K32 receipts. There is no child or model."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"study.py"))
A,B,T,E,D = (m[k] for k in ("A","B","T","encode","digest"))
MIB = 1<<20
BINARY = "a"*64


def synthetic(plan,pin):
    # Borrow only public timing shapes. Derive every byte count by the
    # independent ratio (48,640 / 46,080), without using the new planner.
    base,get,_ = m["public_plan"]("c-smoke-32704-01",m["SMOKE"])
    changes = {}
    for key,ctrl in base["original_controls"].items():
        mode,name = key.split("-",1)
        chat = name==T and mode=="forced"
        ids = list(ctrl["ids"] if chat else plan["controls"][name][mode])
        if chat:
            ids[-1] = 220  # Different after EOS, and stable for loaded T.
        new = D(("synthetic-"+key).encode())
        changes[ctrl["cache_sha256"]] = (ids,new,(160 if name==T else 32704)+len(ids)-1)

    def adapt(obj):
        if type(obj) is list:
            for v in obj:
                adapt(v)
        if type(obj) is not dict:
            return
        if "cache_sha256" in obj:
            ids,obj["cache_sha256"],obj["active_tokens"] = changes[obj["cache_sha256"]]
            if "ids" in obj:
                obj["ids"] = list(ids)
                if len(ids)>len(obj["token_times_ns"]):
                    # Keep the eighth callback and the two endpoints intact.
                    ticks = obj["token_times_ns"]
                    a,b = ticks[8],ticks[-1]
                    obj["token_times_ns"] = ticks[:9]+[a+(b-a)*j//19 for j in range(1,20)]
                obj["allocated_bytes"] = obj["allocated_bytes"]*19//18
        if "admission" in obj:
            for k,v in obj["admission"].items():
                if k not in ("page","limit","shared_rows"):
                    obj["admission"][k] = v*19//18
        for v in obj.values():
            adapt(v)

    out = []
    for i,cmd in enumerate(plan["commands"]):
        row = get(f"{i:02}.json")
        row["pin"] = pin
        row["trace"].update(command=cmd,binary_sha256=BINARY)
        for e in row["events"]:
            e["run"] = cmd[1]
            adapt(e)
        out.append(row)
    return out


def fake_capture(ctx,args,plan):
    row = deepcopy(args.record)
    if args.error:
        (args.root/"01.stderr").write_text("private error")
        raise ValueError("private exception")
    return row


class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = m["S"]["context"](m["ROOT"],TOKENIZER)
        cls.plan = m["plan"](cls.ctx,BINARY)
        cls.pin = D(E(cls.plan))
        cls.records = synthetic(cls.plan,cls.pin)
        cls.t = m["bind"](m["step"],attest=lambda *_:BINARY,capture=fake_capture,
                          TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=HERE,**kw))

    def setUp(self):
        t = TemporaryDirectory(dir=HERE)
        self.addCleanup(t.cleanup)
        self.source = Path(t.name)/"input"
        self.source.mkdir()
        self.out = self.source.parent/"data"
        (self.source/"plan.json").write_bytes(E(self.plan))

    def populate(self,n=14):
        prev = self.pin
        for i,record in enumerate(self.records[:n]):
            start = m["marker"](self.plan,self.pin,i,prev)
            (self.source/f"{i:02}.started").write_bytes(E(start))
            (self.source/f"{i:02}.json").write_bytes(E(record))
            prev = D(E(record))
        return prev

    def step(self,i,change=None,error=False):
        record = deepcopy(self.records[i])
        if change:
            change(record)
        args = m["Namespace"](root=self.source,pin=self.pin,index=i,record=record,error=error)
        return type(self).t(self.ctx,args)

    def analyze(self,rows):
        return m["analyze"](self.ctx,self.plan,self.pin,rows)

    def reject(self,i,*mutations):
        for edit in mutations:
            with self.subTest(index=i,path=edit):
                rows = self.records[:i]+[deepcopy(self.records[i])]
                obj = rows[-1]
                for k in edit[:-2]:
                    obj = obj[k]
                obj[edit[-2]] = edit[-1]
                with self.assertRaises(ValueError):
                    self.analyze(rows)

    def test_complete_and_retained(self):
        self.populate()
        report = m["seal"](self.ctx,self.source,self.pin,self.out)
        self.assertEqual(report,m["replay"](self.out,self.pin,report["stamp"],TOKENIZER))
        self.assertTrue(report["complete"] and report["controls_verified"] and report["contract_verified"])
        self.assertFalse(report["timing_eligible"] or report["release_qualified"])
        self.assertEqual((report["matched_active_caches"],report["cache_audits"]),(24,30))
        self.assertEqual((report["predictions"],report["matched_predictions"]),(1017,762))
        self.assertEqual((report["cancelled_prefix_ids"],report["total_delivered_ids"]),(4,1021))
        self.assertEqual(report["summary"]["exact"],24)
        self.assertEqual(report["summary"]["cancelled_retried"],1)
        self.assertEqual(report["summary"]["deferrals"],2)
        runs = report["runs"]
        self.assertEqual(runs[10]["required"],1805*MIB)
        self.assertEqual(runs[11]["required"],1781.25*MIB)
        self.assertEqual(runs[11]["retained"],1686.25*MIB)
        self.assertEqual(runs[12]["retained"],1543.75*MIB)
        self.assertEqual(runs[4]["tasks"][B]["active_bytes"],32731*48640)
        self.assertEqual(runs[5]["tasks"][T]["active_bytes"],166*48640)
        self.assertEqual(m["C"]["D"]["ROW"],46080)
        self.assertEqual(m["C"]["D"]["pitch"](1),512*46080)

    def test_published_anchors_and_schedule(self):
        p = self.plan
        self.assertEqual(p["controls"][A]["natural"],p["controls"][A]["forced"][:28])
        self.assertEqual(p["controls"][B]["natural"],p["controls"][B]["forced"][:28])
        self.assertEqual(p["controls"][T]["natural"],[19,21,16,23,20,22,151645])
        self.assertIsNone(p["controls"][T]["forced"])
        self.assertEqual([r[1] for r in p["commands"]],[f"32704-sharedk32-{i:03}" for i in range(14)])
        self.assertEqual(self.records[9]["events"][0]["deferral"]["admission"]["required"],3158.75*MIB)
        self.assertEqual(self.records[12]["events"][0]["deferral"]["admission"]["required"],3182.5*MIB)

    def test_early_stop_first_fresh_drift_and_offline_witness(self):
        with self.assertRaises(ValueError):
            self.step(6)
        r = self.step(0,lambda row:row["events"][0]["ids"].__setitem__(4,20))
        self.assertFalse(r["contract_verified"] or r["controls_verified"])
        self.assertEqual(r["failures"][0]["first_difference"],4)
        for i in (0,1,6):
            with self.assertRaises(ValueError):
                self.step(i)
        self.assertEqual(r,m["seal"](self.ctx,self.source,self.pin,self.out))
        self.assertEqual(r,m["replay"](self.out,self.pin,r["stamp"],TOKENIZER))
        failed = self.source/"00.failure.json"
        obj = self.ctx[0]["parse"](failed.read_bytes())
        obj["failure"]["first_difference"] = 0
        failed.write_bytes(E(obj))
        with self.assertRaises(ValueError):
            m["collect"](self.source,self.pin,self.ctx)

    def test_capture_failure_no_arbitrary_diagnostics(self):
        self.step(0)
        r = self.step(1,error=True)
        self.assertEqual(r["failures"],[dict(index=1,reason="capture failed")])
        self.assertFalse((self.source/"01.stderr").exists())
        self.assertNotIn(b"private",(self.source/"01.failure.json").read_bytes())
        with self.assertRaises(ValueError):
            self.step(2)

    def test_reject_partial_success_attempted_unfinished_and_bad_stamp(self):
        last = self.populate(6)
        with self.assertRaises(ValueError):
            m["seal"](self.ctx,self.source,self.pin,self.out)
        (self.source/"06.started").write_bytes(E(m["marker"](self.plan,self.pin,6,last)))
        with self.assertRaises(ValueError):
            self.step(6)
        r = m["seal"](self.ctx,self.source,self.pin,self.out)
        self.assertTrue(r["controls_verified"])
        self.assertFalse(r["contract_verified"])
        self.assertEqual(r["failures"],[dict(index=6,reason="interrupted")])
        with self.assertRaises(ValueError):
            m["replay"](self.out,self.pin,r["stamp"][:-1],TOKENIZER)

    def test_parent_or_launch_binding(self):
        self.populate(2)
        raw = E(dict(self.plan,row_bytes=46080))
        (self.source/"plan.json").write_bytes(raw)
        with self.assertRaises(ValueError):
            m["collect"](self.source,D(raw),self.ctx)
        (self.source/"plan.json").write_bytes(E(self.plan))
        (self.source/"01.started").write_bytes((self.source/"00.started").read_bytes())
        with self.assertRaises(ValueError):
            m["collect"](self.source,self.pin,self.ctx)
        self.reject(1,("started_ns",self.records[0]["ended_ns"]),("pin","a"*64),
                    ("trace","binary_sha256","b"*64),("trace","power_start","Battery Power"),
                    ("ack_ns",1),("swap_after",10**10),("index",0),("events",0,"owner_denied",False),
                    ("events",0,"run","32704-smoke-001"),("events",0,"prompt_sha256","1"*64))

    def test_stop_identity_forced_tail_and_stale_cache(self):
        self.reject(1,("events",0,"ids",63,0),("events",0,"cache_sha256",self.plan["original_g64_caches"][0]))
        self.reject(2,("events",0,"ids",6,151643),("events",0,"ids",1,16))
        self.reject(3,("events",0,"ids",27,151643),("events",0,"active_tokens",32767))
        self.reject(6,("events",2,"ids",63,12),("events",1,"ids",3,0),
                    ("events",0,"cache_sha256","9"*64),("events",1,"reused",0),
                    ("events",0,"admission","reserve",2560*46080),("events",2,"admission","paused",0))
        self.reject(7,("events",1,"final","0","active_tokens",32731),
                    ("events",2,"arrival_ns",1),("events",0,"visible_ns",self.records[7]["events"][0]["last_ns"]))

    def test_cancel_revoke_and_retirement(self):
        self.reject(8,("events",0,"contract","ids",0,0),("events",0,"contract","revoked_calls",0),
                    ("events",0,"contract","removals",0),("events",0,"contract","after",{}))
        self.reject(9,("events",0,"deferral","callbacks",1),("events",0,"deferral","retained",{"0":{}}),
                    ("events",1,"allocated_bytes",0))
        self.reject(12,("events",0,"deferral","after",{}),("events",0,"deferral","retained",{}))

    def test_same_corruption_repeated_in_every_copy(self):
        for i,key,mutation in ((8,"contract",dict(revoked_calls=0)),(8,"contract",dict(after={})),
                               (12,"deferral",dict(callbacks=1)),(12,"deferral",dict(retained={}))):
            rows = self.records[:i]+[deepcopy(self.records[i])]
            for e in rows[-1]["events"]:
                e[key].update(mutation)
            with self.assertRaises(ValueError):
                self.analyze(rows)

    def test_failure_on_loaded_digest_cannot_grant_another_step(self):
        self.populate(6)
        result = self.step(6,lambda r:r["events"][2].update(cache_sha256="e"*64))
        self.assertTrue(result["controls_verified"])
        self.assertFalse(result["contract_verified"])
        self.assertEqual(result["failures"][0]["reason"],"active digest differs from fresh K32")
        with self.assertRaises(ValueError):
            self.step(7)
        self.assertEqual(result,m["seal"](self.ctx,self.source,self.pin,self.out))

    def test_unexpected_gap_and_missed_sample_are_a_hold(self):
        def change(row):
            q = row["trace"]
            j = next(k for k,r in enumerate(q["samples"][1:-1],1)
                     if r["rows"]["TOTAL"]["resident_bytes"]!=q["sampled_peak_bytes"])
            q["missed"] = [q["samples"].pop(j)["seconds"]]
        result = self.step(0,change)
        self.assertEqual([x["reason"] for x in result["failures"]],
                         ["missed memory polls","memory poll gap over 1.5 s"])
        self.assertFalse(result["controls_verified"])

    def test_bad_resource_receipt_blocks_next_launch(self):
        def limit(row):
            q = row["trace"]
            c = q["samples"][0]["rows"]["TOTAL"]
            c["clean_bytes"] += (12<<30)-c["resident_bytes"]
            c["resident_bytes"] = 12<<30
            q["sampled_peak_bytes"] = 12<<30
        r = self.step(0,limit)
        self.assertFalse(r["contract_verified"])
        self.assertEqual(r["failures"][0]["reason"],"sampled residency reached 12 GiB")
        with self.assertRaises(ValueError):
            self.step(1)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("--tokenizer",type=Path,required=True)
    a,rest = ap.parse_known_args()
    TOKENIZER = a.tokenizer
    unittest.main(argv=["test_study.py",*rest])
