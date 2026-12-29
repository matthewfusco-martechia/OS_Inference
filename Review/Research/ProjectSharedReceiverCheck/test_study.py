"""Synthetic parent, standalone and reversed traces. No native launches."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
m = runpy.run_path(str(HERE/"study.py"))
K,A,B,T,E,D = (m[k] for k in ("K","A","B","T","encode","digest"))
helper = HERE.parent/"ProjectSharedKeysCheck/test_study.py"
if sha256(helper.read_bytes()).hexdigest()!="e011b585a83737d55e283b4b8d983f85894da25e442e5682a77d55b900871591":
    raise ValueError("changed synthetic helper")
prior = runpy.run_path(str(helper))
BINARY = "d"*64


def put(folder,p,rows):
    raw = E(p)
    last = pin = D(raw)
    (folder/"plan.json").write_bytes(raw)
    for i,row in enumerate(rows):
        (folder/f"{i:02}.started").write_bytes(E(K["marker"](p,pin,i,last)))
        raw = E(row)
        (folder/f"{i:02}.json").write_bytes(raw)
        last = D(raw)
    return last


def reversed_roles(events):
    # Change only the true cases, corresponding slots, histories and grant
    # identities. Role times, final slot map and cost ledger stay the same.
    a,b = events[:2]
    for k in ("case","slot","prompt_sha256","ids","cache_sha256"):
        a[k],b[k] = b[k],a[k]
    for e in events:
        tx = e["contract"]
        tx["ids"] = list(b["ids"][:4])
        tx["before"] = {s:e["final"][s] for s in ("1","2")}
        tx["after"] = deepcopy(tx["before"])


def synthetic(p,pin,baseline):
    rows = []
    for i,j in enumerate((3,4,5,8,8)):
        row = deepcopy(baseline[j])
        cmd = p["commands"][i]
        start = baseline[-1]["ended_ns"]+(i+1)*300_000_000_000
        wall = row["ended_ns"] - row["started_ns"]
        row.update(pin=pin,index=i,started_ns=start,ended_ns=start+wall)
        row["trace"].update(binary_sha256=BINARY,command=cmd)
        row["trace"]["samples"][0]["seconds"] += (i+1)*1e-5
        for e in row["events"]:
            e.update(run=cmd[1])
            e["token_times_ns"][-2] += i+1
        if i==4:
            reversed_roles(row["events"])
        rows.append(row)
    return rows


class Receiver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = m["S"]["context"](m["ROOT"],TOKENIZER)
        parent = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(parent.cleanup)
        folder = Path(parent.name)
        cls.base = K["plan"](cls.ctx,prior["BINARY"])
        pin = D(E(cls.base))
        cls.original = prior["synthetic"](cls.base,pin)
        put(folder,cls.base,cls.original)
        stamp = K["collect"](folder,pin,cls.ctx)[-1]["stamp"]
        cls.triple = folder,pin,stamp
        cls.s = m["Study"](cls.ctx,cls.triple)
        cls.plan = m["registration"](cls.ctx,cls.s.link,BINARY)
        cls.pin = D(E(cls.plan))
        cls.rows = synthetic(cls.plan,cls.pin,cls.original)

    def setUp(self):
        t = TemporaryDirectory(dir=HERE)
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)/"temp"
        self.out = self.root.parent/"data"
        self.root.mkdir()
        put(self.root,self.plan,[])

    def reject(self,i,*changes):
        for edit in changes:
            with self.subTest(i=i,edit=edit):
                rows = deepcopy(self.rows[:i+1])
                obj = rows[-1]
                for k in edit[:-2]:
                    obj = obj[k]
                obj[edit[-2]] = edit[-1]
                with self.assertRaises(ValueError):
                    m["analyze"](self.ctx,self.plan,self.pin,rows)

    def mock_step(self,i,row):
        def fake(ctx,opts,p):
            return deepcopy(row)
        def temp(**kwargs):
            return TemporaryDirectory(dir=HERE,**kwargs)
        args = Namespace(root=self.root,pin=self.pin,index=i)
        with patch.dict(m["Study"].step.__globals__,{"attest":lambda *_:BINARY}), \
             patch.dict(K["step"].__globals__,{"capture":fake,"TemporaryDirectory":temp}):
            return self.s.step(args)

    def test_five_launch_receipt_and_role_symmetry(self):
        for i,row in enumerate(self.rows):
            result = self.mock_step(i,row)
            self.assertEqual(result["verified"],i+1)
            self.assertEqual(result["controls_verified"],i>=2)
            self.assertEqual(result["receiver_a_verified"],i==4)
        r = self.s.seal(self.root,self.pin,self.out)
        self.assertEqual(r,m["replay"](self.out,self.pin,r["stamp"],TOKENIZER,self.triple))
        self.assertTrue(r["complete"] and r["contract_verified"] and r["receiver_a_verified"])
        self.assertFalse(r["release_qualified"] or r["timing_eligible"])
        self.assertEqual((r["predictions"],r["matched_predictions"],r["total_delivered_ids"]),(189,126,197))
        self.assertEqual((r["cache_audits"],r["matched_active_caches"],r["cancelled_prefix_ids"]),(9,6,8))
        for row,(producer,receiver) in zip(r["runs"][3:],((A,B),(B,A)),strict=True):
            self.assertEqual((row["producer"],row["receiver"]),(producer,receiver))
            self.assertEqual([row["tasks"][k]["slot"] for k in (A,B,T)],[0,1,2])
            self.assertEqual(row["tasks"][producer]["reused"],0)
            self.assertEqual(row["tasks"][receiver]["reused"],30660)
            self.assertEqual(row["tasks"][receiver]["processed"],2044)
            self.assertEqual(row["tasks"][T]["reused"],0)
            self.assertEqual(row["required"],1805<<20)
            self.assertEqual(row["retained"],36352*48640)

    def test_review_and_receipt_limits(self):
        docs=HERE.parent/"ProjectOutcomes"
        audit=runpy.run_path(str(docs/"catalog.py"))["receiver_check"]
        show=runpy.run_path(str(docs/"report.py"))["receiver_check"]
        put(self.root,self.plan,self.rows)
        result=self.s.collect(self.root,self.pin,self.ctx)[-1]
        parent=self.plan["parent"]
        audit(result,self.pin,result["stamp"],False,parent)
        self.assertIn("All six loaded answers",show("test",result))
        for key in ("matched_predictions","cache_audits","cancelled_prefix_ids"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit(dict(result,**{key:0}),self.pin,result["stamp"],False,parent)
        bad=deepcopy(result)
        bad["runs"][4]["receiver"]=B
        with self.assertRaises(ValueError):
            audit(bad,self.pin,result["stamp"],False,parent)
        bad=dict(result,failures=[dict(index=4,reason="interrupted")],complete=False,
                 receiver_a_verified=False,contract_verified=False)
        self.assertIn("Hold at process 5",show("failed",bad))
        with self.assertRaises(ValueError):
            audit(bad,self.pin,result["stamp"],False,parent)

    def test_incomplete_failed_or_misbound_parent(self):
        with self.assertRaises(ValueError):
            m["Study"](self.ctx,(*self.triple[:2],"f"*64))
        pin = self.triple[1]
        last = put(self.root,self.base,self.original[:13])
        for interrupted in (False,True):
            if interrupted:
                (self.root/"13.started").write_bytes(E(K["marker"](self.base,pin,13,last)))
            stamp = K["collect"](self.root,pin,self.ctx)[-1]["stamp"]
            with self.assertRaises(ValueError):
                m["Study"](self.ctx,(self.root,pin,stamp))
        with self.assertRaises(ValueError):
            m["registration"](self.ctx,self.s.link,self.base["binary_sha256"])

    def test_control_then_role_drift_and_spent_index(self):
        with self.assertRaises(ValueError):
            self.mock_step(3,self.rows[3])
        row = deepcopy(self.rows[0])
        row["events"][0]["ids"][4] = 20
        r = self.mock_step(0,row)
        self.assertFalse(r["controls_verified"])
        self.assertEqual(r["failures"][0]["first_difference"],4)
        for i in (0,1,3):
            with self.assertRaises(ValueError):
                self.mock_step(i,self.rows[i])
        self.assertEqual(r,self.s.seal(self.root,self.pin,self.out))

    def test_cannot_seal_clean_prefix_or_relabel_a_failed_digest(self):
        put(self.root,self.plan,self.rows[:4])
        with self.assertRaises(ValueError):
            self.s.seal(self.root,self.pin,self.out)
        row = deepcopy(self.rows[4])
        row["events"][1]["cache_sha256"] = "a"*64
        r = self.mock_step(4,row)
        self.assertTrue(r["controls_verified"])
        self.assertFalse(r["receiver_a_verified"])
        self.assertEqual(r["failures"][0]["reason"],"parent active digest mismatch")
        self.assertEqual(r,self.s.seal(self.root,self.pin,self.out))
        with self.assertRaises(ValueError):
            m["replay"](self.out,self.pin,r["stamp"][:-1],TOKENIZER,self.triple)
        path = self.root/"04.failure.json"
        body = self.ctx[0]["parse"](path.read_bytes())
        body["failure"]["first_difference"] = 9
        path.write_bytes(E(body))
        with self.assertRaises(ValueError):
            self.s.collect(self.root,self.pin,self.ctx)

    def test_true_receiver_grant_and_creation(self):
        self.reject(4,("events",0,"case",A),("events",0,"slot",0),("events",1,"slot",1),
                    ("events",0,"reused",30660),("events",1,"reused",0),("events",1,"reused",30661),
                    ("events",1,"owner_denied",False),("events",1,"forced",True),
                    ("events",1,"prompt_sha256",self.s.link["controls"][B]["prompt_sha256"]),
                    ("events",1,"ids",21,17),("events",1,"ids",-1,151643),
                    ("events",2,"admission","paused",0),("events",1,"admission","reserve",2560*46080),
                    ("events",0,"admission","candidate",0),("events",1,"admission","candidate",30720*48640),
                    ("events",0,"allocated_bytes",0),("events",2,"reused",30660),("events",2,"ids",1,0))

    def test_adversarial_cancellation_and_revocation_on_every_event(self):
        for i in (3,4):
            e = self.rows[i]["events"]
            for k,v in (("before",{"2":e[0]["final"]["2"]}),("after",e[0]["final"]),
                        ("token_times_ns",[1,2,3,4]),("ids",[18,22,17,22]),("removals",0),
                        ("revoked_calls",2),("revoke_ns",e[1]["last_ns"]),
                        ("admission",e[0]["admission"])):
                rows = deepcopy(self.rows[:i+1])
                for t in rows[-1]["events"]:
                    t["contract"][k] = v
                with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                    m["analyze"](self.ctx,self.plan,self.pin,rows)
        rows = deepcopy(self.rows)
        for t in rows[-1]["events"]:
            # Transplant the forward cancellation onto the reverse job.
            for k in ("before","after"):
                t["contract"][k] = self.rows[3]["events"][0]["contract"][k]
        with self.assertRaises(ValueError):
            m["analyze"](self.ctx,self.plan,self.pin,rows)

    def test_prefix_identity_source_schedule_and_clocks(self):
        raw = E(dict(self.plan,prefix_sha256="9"*64))
        (self.root/"plan.json").write_bytes(raw)
        with self.assertRaises(ValueError):
            self.s.collect(self.root,D(raw),self.ctx)
        self.reject(0,("started_ns",self.s.link["ended_ns"]),("trace","power_end","Battery Power"),
                    ("trace","samples",self.original[3]["trace"]["samples"]),
                    ("events",0,"token_times_ns",self.original[3]["events"][0]["token_times_ns"]),
                    ("trace","binary_sha256",self.base["binary_sha256"]),("swap_before",12345678),
                    ("events",0,"active_tokens",32767),("ack_ns",1))
        self.reject(4,("trace","command",self.plan["commands"][3]),
                    ("events",1,"start_ns",self.rows[4]["events"][0]["last_ns"]),
                    ("events",2,"arrival_ns",1),("events",2,"peak_mlx_bytes",48<<30),
                    ("events",1,"final","0","cache_sha256",self.s.link["controls"][B]["cache_sha256"]))

    def test_missed_sample_and_interruption_block_relaunch(self):
        row = deepcopy(self.rows[0])
        trace = row["trace"]
        index = next(i for i,s in enumerate(trace["samples"][1:-1],1)
                     if s["rows"]["TOTAL"]["resident_bytes"]!=trace["sampled_peak_bytes"])
        trace["missed"] = [trace["samples"].pop(index)["seconds"]]
        r = self.mock_step(0,row)
        self.assertFalse(r["complete"] or r["controls_verified"])
        self.assertIn("missed memory polls",[x["reason"] for x in r["failures"]])
        with self.assertRaises(ValueError):
            self.mock_step(1,self.rows[1])

    def test_unfinished_last_command_consumed(self):
        last = put(self.root,self.plan,self.rows[:4])
        (self.root/"04.started").write_bytes(E(K["marker"](self.plan,self.pin,4,last)))
        with self.assertRaises(ValueError):
            self.mock_step(4,self.rows[4])
        self.assertEqual(self.s.seal(self.root,self.pin,self.out)["failures"],
                         [dict(index=4,reason="interrupted")])


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--tokenizer",type=Path,required=True)
    args,rest = parser.parse_known_args()
    TOKENIZER = args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
