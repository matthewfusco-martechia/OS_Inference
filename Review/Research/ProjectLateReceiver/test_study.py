"""No launches. Default fixtures use inert arrays and the public synthetic answers."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"study.py"))
A,B,T,R,K,S,E,D = (M[k] for k in ("A","B","T","R","K","S","encode","digest"))
F = M["trusted"](HERE.parent/"ProjectSharedReceiverCheck/test_study.py",
                 "1026dc2c62cee68deaa26c4f1b25b1cf3d272012748e42e9613abcc42727a187")
BINARY = "c"*64
COMBINED = TOKENIZER = None


class Digits:
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(i-15) if 15<=i<25 else " " if i==220 else "_" for i in ids)


def simulated(test):
    """Substitute only the fixture-to-prompt binding when no tokenizer is supplied."""
    root = M["ROOT"]
    reg = runpy.run_path(str(root/"scripts/project/registration.py"))
    manifest = reg["parse"](K["read"](root,"docs/prefill/project-verification/manifest.json",S["MANIFEST"]))
    data = {c["name"]:c for c in manifest["cases"] if c["size"]==32704 and c["name"] in K["D"]["NAMES"]}
    files = {}
    for i,(name,c) in enumerate(data.items()):
        arr = [0]*c["length"]
        arr[0 if name=="edit_before" else -1] = i+1
        files[c["path"]] = E(arr)
    ctx = reg,Digits(),manifest,files
    anchors = K["controls"](ctx)
    for name,c in data.items():
        c["sha256"] = D(files[c["path"]])
        if name in anchors[0]:
            anchors[0][name]["prompt"] = c["sha256"]
    for target in (K["plan"].__globals__,K):
        mock = patch.dict(target,controls=lambda _:anchors)
        mock.start()
        test.addClassCleanup(mock.stop)
    return ctx


def chain(root,p,rows):
    root.mkdir()
    F["put"](root,p,rows)
    digests = {f.name:D(f.read_bytes()) for f in root.iterdir()}
    return root,D(E(p)),D(E(digests))


def late_rows(p,pin,base):
    rows = deepcopy(base)
    for i,row in enumerate(rows):
        start = p["parent"]["ended_ns"] + (i+1)*300_000_000_000
        cmd = p["commands"][i]
        row.update(pin=pin,started_ns=start,ended_ns=start+row["ended_ns"]-row["started_ns"])
        row["trace"].update(binary_sha256=BINARY,command=cmd)
        row["trace"]["samples"][0]["seconds"] += (i+11)*1e-5
        for e in row["events"]:
            e["run"] = cmd[1]
            e["token_times_ns"][-2] += i+11
            tx = e["contract"]
            if tx:
                tx["ids"] = row["events"][1]["ids"][:23]
                t = tx["start_ns"]
                tx["token_times_ns"] = [t+(tx["end_ns"]-t)*j//24+i for j in range(1,24)]
    return rows


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(t.cleanup)
        root = Path(t.name)
        cls.ctx = S["context"](M["ROOT"],TOKENIZER) if TOKENIZER else simulated(cls)
        p = K["plan"](cls.ctx,F["prior"]["BINARY"])
        shared = F["prior"]["synthetic"](p,D(E(p)))
        for row in shared:
            for e in row["events"]:
                e["prompt_sha256"] = p["controls"][e["case"]]["prompt"]
        cls.shared = chain(root/"shared",p,shared)
        previous = R["Study"](cls.ctx,cls.shared)
        q = R["registration"](cls.ctx,previous.link,F["BINARY"])
        receiver = F["synthetic"](q,D(E(q)),shared)
        cls.receiver = chain(root/"receiver",q,receiver)
        cls.study = M["Study"](cls.ctx,cls.shared,cls.receiver)
        cls.plan = M["registration"](cls.ctx,cls.study.link,BINARY)
        cls.pin = D(E(cls.plan))
        cls.rows = late_rows(cls.plan,cls.pin,receiver)

    def setUp(self):
        t = TemporaryDirectory(dir=HERE)
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)/"attempt"
        self.out = self.root.parent/"sealed"
        self.root.mkdir()
        F["put"](self.root,self.plan,[])

    def step(self,i,record):
        args = Namespace(root=self.root,pin=self.pin,index=i)
        def fake(ctx,opts,plan):
            return deepcopy(record)
        with patch.dict(M["Study"].step.__globals__,attest=lambda *_:BINARY), \
             patch.dict(K["step"].__globals__,capture=fake,
                        TemporaryDirectory=lambda **kw:TemporaryDirectory(dir=HERE,**kw)):
            return self.study.step(args)

    def test_both_orders_with_replay(self):
        for i,row in enumerate(self.rows):
            report = self.step(i,row)
            self.assertEqual(report["verified"],i+1)
            self.assertEqual(report["feedback_verified"],i==4)
        report = self.study.seal(self.root,self.pin,self.out)
        with patch.dict(S,context=lambda *_:self.ctx):
            check = M["replay"](self.out,self.pin,report["stamp"],TOKENIZER or HERE,self.shared,self.receiver)
        self.assertEqual(check,report)
        self.assertEqual([report[x] for x in ("predictions","cancelled_prefix_ids","total_delivered_ids",
                          "matched_predictions","matched_active_caches")],[189,46,235,126,6])
        self.assertFalse(report["timing_eligible"] or report["release_qualified"] or report["physical_erasure_verified"])
        self.assertEqual(report["ordinal_proof"]["first_difference_index"],21)
        for row,name in zip(report["runs"][3:],(B,A),strict=True):
            self.assertEqual(row["receiver"],name)
            self.assertEqual(row["cancelled_prefix_ids"],23)
            self.assertEqual(row["logical_rows_through_feedback"],32726)
            self.assertFalse(row["aborted_cache_observed"])

    def test_wrong_parent_and_binary(self):
        for old,new in ((self.shared,self.receiver),(self.receiver,self.shared)):
            with self.assertRaises(ValueError):
                M["Study"](self.ctx,(*old[:2],"e"*64),new)
        with self.assertRaises(ValueError):
            M["Study"](self.ctx,self.shared,(*self.receiver[:2],"e"*64))
        for binary in (F["BINARY"],F["prior"]["BINARY"]):
            with self.assertRaises(ValueError):
                M["registration"](self.ctx,self.study.link,binary)

    def test_no_private_boundary_inference_on_changed_roles(self):
        answers = {n:self.plan["parent"]["controls"][n]["ids"] for n in (A,B)}
        refs = {n:c["forced"] for n,c in K["controls"](self.ctx)[0].items() if n in (A,B)}
        cases = S["cases"](self.ctx,32704)
        with self.assertRaises(ValueError):
            M["reason"](cases,refs,{A:answers[B],B:answers[B]})
        with self.assertRaises(ValueError):
            M["reason"](cases,{A:refs[A],B:refs[A]},answers)
        with self.assertRaises(ValueError):
            M["reason"](cases,refs,{A:answers[A][:22]+[151645],B:answers[B]})

    def test_abort_state_private_digit_feedback_clock(self):
        for i in (3,4):
            for edit in ("early","extra","donor","feedback","alias","reversal","clock","revoked"):
                with self.subTest(i=i,edit=edit),self.assertRaises(ValueError):
                    rows = deepcopy(self.rows[:i+1])
                    events = rows[-1]["events"]
                    for e in events:
                        tx = e["contract"]
                        if edit=="early":
                            tx["ids"]=tx["ids"][:22]
                            tx["token_times_ns"]=tx["token_times_ns"][:22]
                        elif edit=="extra":
                            tx["ids"].append(15)
                        elif edit=="donor":
                            tx["ids"] = events[0]["ids"][:23]
                        elif edit=="feedback":
                            tx["ids"][22] = 151645
                        elif edit=="alias":
                            tx["after"] = e["final"]
                        elif edit=="reversal":
                            tx["before"] = self.rows[7-i]["events"][0]["contract"]["before"]
                        elif edit=="clock":
                            tx["token_times_ns"][-1]=tx["end_ns"]
                        elif edit=="revoked":
                            tx["revoked_calls"]=2
                    M["analyze"](self.ctx,self.plan,self.pin,rows)

    def test_task_or_measurement_drift(self):
        for index,key,value in ((0,"ids",self.rows[1]["events"][0]["ids"]),(1,"active_tokens",32767),
                                (2,"owner_denied",False),(3,"reused",0),(4,"cache_sha256","e"*64)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                rows=deepcopy(self.rows)
                rows[index]["events"][int(index>=3)][key]=value
                M["analyze"](self.ctx,self.plan,self.pin,rows)
        bad=deepcopy(self.rows[0])
        bad["swap_after"] += 1
        failure=self.step(0,bad)
        self.assertTrue(failure["failures"])
        for i in (0,1,3):
            with self.assertRaises(ValueError):
                self.step(i,self.rows[i])
        self.assertEqual(self.study.seal(self.root,self.pin,self.out),failure)

    def test_no_clean_partial_or_retry(self):
        last=F["put"](self.root,self.plan,self.rows[:4])
        with self.assertRaises(ValueError):
            self.study.seal(self.root,self.pin,self.out)
        (self.root/"04.started").write_bytes(E(K["marker"](self.plan,self.pin,4,last)))
        with self.assertRaises(ValueError):
            self.step(4,self.rows[4])
        report=self.study.seal(self.root,self.pin,self.out)
        self.assertEqual(report["failures"],[dict(index=4,reason="interrupted")])
        self.assertFalse(report["feedback_verified"])


class Source(unittest.TestCase):
    def test_cutoffs(self):
        self.assertEqual([cmd[6:] for cmd in M["COMMANDS"]],[[A],[B],[T],[A,B,T],[B,A,T]])
        if not COMBINED:
            return
        G=M["trusted"](HERE/"stage.py",M["GENERATOR"])
        self.assertEqual(G["commands"](),M["COMMANDS"])
        with self.assertRaises(ValueError):
            G["overlay"]("ids.count == 4")
        files,receipt = G["compose"](COMBINED)
        old = G["R"]["compose"](COMBINED)[0]
        self.assertEqual([k for k in files if files[k]!=old[k]],[G["R"]["CONTRACT"]])
        self.assertEqual(D(E(receipt)),M["STAGE"])
        src=files[G["R"]["CONTRACT"]].decode()
        for c in (">=","<","=="):
            self.assertIn("ids.count "+c+" 23",src)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--combined",type=Path)
    cli.add_argument("--tokenizer",type=Path)
    args,rest=cli.parse_known_args()
    COMBINED,TOKENIZER=args.combined,args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
