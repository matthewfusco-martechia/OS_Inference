"""Synthetic CPU replay. No receiver study, native binaries, tokenizers or hardware required."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
L=runpy.run_path(str(HERE/"study.py"))
M,Q,encode,digest=(L[k] for k in ("M","Q","encode","digest"))
T=Q["S"]["helper"]("ProjectWarmParity/test_review.py",
                    "f1261d3c4532c4ed3f31644e93c653946cc4a22da65c840642ddb37c11c3d0b3")
F=T["F"]
ctx=F["ctx"]
# The only substituted prerequisite is the pre-existing synthetic receiver.
before=M["bind"](M["prepare"],history=lambda *args:(F["links"](),set()))
prepare=M["bind"](L["prepare"],M=dict(M,prepare=before))
fake=("unused","2"*64,"1"*64)


def make_parents(root):
    host,p,pin,item=F["contract"]()
    c=T["seal"](root/"preflight",p,host.summarize(p,pin,[item]),[item])
    primary=before(ctx,fake,fake,c)
    p=primary.plan(p["binary"],32704,"screen")
    pin=digest(encode(p))
    rows=[F["capture"](p,pin,i) for i in range(16)]
    return c,T["seal"](root/"screen",p,primary.summarize(p,pin,rows),rows)


def capture(previous,plan,pin,i,d=24):
    # Begin with the portable screen's artificial event. Generate clocks
    # for 23, including a possible later request and terminal delivery.
    raw=F["capture"](previous,plan["screen"]["pin"],4+i)
    command,ring=plan["commands"][i],plan["arms"][i]
    start=plan["screen"]["ended_ns"]+1+i*5_000_000_000
    raw.update(index=i,pin=pin,arm=ring,started_ns=start,ended_ns=start+raw["elapsed_ns"])
    raw["trace"].update(binary_sha256=plan["binary"],command=command)
    raw["trace"]["samples"][0]["seconds"]+=.01
    for k in ("events","marker"):
        raw[k]=F["F"]["delay"](raw[k],1,3_000_000)
    event,marker=raw["events"][0],raw["marker"]
    for v in (event,marker):
        v.update(run=command[1],value=23)
    a,t=event["agent_a"],event["chat"]
    q=d-int(ring=="two")
    ticks=[a["first_ns"]+j*(a["drained_ns"]-210-a["first_ns"])//(d-1) for j in range(d)]
    ticks.extend(a["native_resume_ns"]+j*(a["last_ns"]-a["native_resume_ns"])//(28-d)
                 for j in range(1,29-d))
    calls=[k+20 for k in ticks]
    a.update(token_times_ns=ticks,callback_times_ns=calls,last_ns=ticks[-1],
             requested_ordinal=q,drained_ordinal=d,requested_ns=calls[q-1]+5)
    if d==28:
        a["native_resume_ns"]=None
    received=calls[q-1]+3
    event.update(signal_ns=calls[22]+1,submit_ns=received-1,received_ns=received,reply_ns=received+1)
    t.update(enqueued_ns=received-1,received_ns=received)
    marker["decoders"][0]=M["W"]["decoder"](a,ring)
    return raw


class Late(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        cls.c,cls.s=make_parents(cls.root)
        cls.study=prepare(ctx,fake,fake,cls.c,cls.s)
        cls.p=cls.study.plan("5"*64,32704,"feedback")
        cls.pin=digest(encode(cls.p))
        cls.rows=[capture(cls.study.original,cls.p,cls.pin,i) for i in range(2)]

    def summarize(self,rows):
        return self.study.summarize(self.p,self.pin,rows)

    def test_control_link_and_gap(self):
        with self.assertRaises(ValueError):
            prepare(ctx,fake,fake,None,self.s)
        with self.assertRaises(ValueError):
            prepare(ctx,fake,fake,self.c,(*self.s[:2],"3"*64))
        with self.assertRaises(ValueError):
            prepare(ctx,fake,fake,(*self.c[:2],"4"*64),self.s)
        for args in (("5"*64,8192,"feedback"),("5"*64,32704,"screen"),
                     (self.study.original["binary"],32704,"feedback")):
            with self.assertRaises(ValueError):
                self.study.plan(*args)
        r=Q["review"](control=self.c,screen=self.s)
        self.assertEqual(L["gap"](r)["missing_depths"],["two","one"])
        prior=r["k32"]
        prior.update(after_private_feedback=1,after_private_feedback_by_ring=dict(one=1,two=0))
        self.assertEqual(L["gap"](r)["missing_depths"],["two"])
        prior.update(after_private_feedback=2,after_private_feedback_by_ring=dict(one=1,two=1))
        with self.assertRaises(ValueError):
            L["gap"](r)
        with self.assertRaises(ValueError):
            L["gap"](dict(r,k32_service_screen_passed=False))

    def test_complete_partial_and_export(self):
        partial=self.summarize(self.rows[:1])["summary"]
        self.assertFalse(partial["complete"] or partial["late_feedback_verified"])
        self.assertEqual(partial["pending_depths"],["one"])
        report=self.summarize(self.rows)
        s=report["summary"]
        self.assertTrue(s["complete"] and s["late_feedback_verified"])
        self.assertFalse(s["release_qualified"] or s["timing_eligible"] or s["live_cancellation_tested"])
        self.assertEqual((s["all_correct"],s["matched_active_states"],s["delivered_ids"],s["warmup_ids"]),
                         (6,6,126,14))
        self.assertEqual([(o["requested"],o["drained"],o["private_digits_after_resume"])
                          for o in s["observations"]],[(23,24,3),(24,24,3)])
        with TemporaryDirectory(dir=HERE) as d:
            root=Path(d)
            folder,pin,stamp=T["seal"](root/"late",self.p,report,self.rows)
            adapter=M["bind"](L["replay"],S={"context":lambda *args:ctx},prepare=prepare)
            self.assertEqual(adapter(folder,pin,stamp,"unused",fake,fake,self.c,self.s),report)
            (folder/"01.json").write_bytes(encode(self.rows[0]))
            with self.assertRaises(ValueError):
                adapter(folder,pin,stamp,"unused",fake,fake,self.c,self.s)

    def test_honest_terminal_and_eos_only(self):
        rows=[capture(self.study.original,self.p,self.pin,i,d) for i,d in enumerate((28,27))]
        s=self.summarize(rows)["summary"]
        self.assertTrue(s["complete"])
        self.assertFalse(s["late_feedback_verified"])
        self.assertEqual((s["genuine_resumes"],s["all_correct"],s["missed_depths"]),(1,6,["two","one"]))
        self.assertEqual([o["result"] for o in s["observations"]],["terminal","stop_only"])

    def test_deferred_before_b_is_counted_and_cannot_pass(self):
        row=capture(self.study.original,self.p,self.pin,0,d=28)
        e=row["events"][0]
        a=e["agent_a"]
        a.update(requested_ordinal=None,requested_ns=None,resume_ns=None)
        end=a["return_ns"]
        t=F["F"]["delay"](e["chat"],1,end+30-e["chat"]["received_ns"])
        t["enqueued_ns"]=end+6
        e.update(chat=t,route="before_b",disposition="deferred",submit_ns=end+6,
                 received_ns=end+7,reply_ns=end+9,outcome_ns=end+8)
        for i,k in enumerate(M["SLOTS"]):
            job=e[k]
            job["allocated_bytes"],job["admission"]=M["I"]["ledger"](32704,30660,e["route"],i)
        row["marker"]["decoders"][0]=M["W"]["decoder"](a,row["arm"])
        s=self.summarize([row,self.rows[1]])["summary"]
        self.assertTrue(s["complete"])
        self.assertFalse(s["late_feedback_verified"])
        self.assertEqual((s["all_correct"],s["missed_depths"],s["private_digit_depths"]),(6,["two"],["one"]))
        self.assertEqual(s["observations"][0]["route"],"before_b")

    def test_mutations(self):
        for change in (
            lambda r,e:e["agent_a"]["ids"].__setitem__(21,e["agent_b"]["ids"][21]),
            lambda r,e:e["agent_b"].update(cache_sha256=e["agent_a"]["cache_sha256"]),
            lambda r,e:e["chat"].update(prompt_sha256=e["agent_b"]["prompt_sha256"]),
            lambda r,e:e["agent_b"].update(reused=0),
            lambda r,e:e["agent_a"]["ids"].pop(),
            lambda r,e:e["final"]["2"].update(active_tokens=160),
            lambda r,e:e.update(owner_denied=False),
            lambda r,e:e.update(signal_ns=e["agent_a"]["callback_times_ns"][21]),
            lambda r,e:e["agent_a"].update(native_resume_ns=e["chat"]["first_ns"]),
            lambda r,e:e["agent_a"].update(requested_ordinal=21),
            lambda r,e:r["marker"]["decoders"][0]["resumed"].update(waited=1),
            lambda r,e:r["marker"]["preload"].update(retained_bytes=512*48640),
            lambda r,e:r.update(started_ns=self.p["screen"]["ended_ns"]),
            lambda r,e:r["trace"].update(power_end="Battery Power"),
            lambda r,e:r.update(swap_after=1),
            lambda r,e:r["marker"]["after"].update(peak_footprint_bytes=12<<30),
            lambda r,e:r.update(arm="one"),
            lambda r,e:r["trace"].update(binary_sha256=self.p["screen"]["binary"]),
            lambda r,e:r["trace"].update(samples=F["capture"](self.study.original,
                         self.p["screen"]["pin"],4)["trace"]["samples"]),
        ):
            raw=deepcopy(self.rows[:1])
            change(raw[0],raw[0]["events"][0])
            with self.subTest(line=change.__code__.co_firstlineno),self.assertRaises(ValueError):
                self.summarize(raw)

    def test_one_private_registration(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            a=SimpleNamespace(binary=root/"not-an-engine",root=root/"first",index=0)
            a.root.mkdir()
            L["claim"](a,self.pin,True)
            with self.assertRaises(FileExistsError):
                L["claim"](a,self.pin,True)
            other=SimpleNamespace(**dict(vars(a),root=root/"second"))
            other.root.mkdir()
            with self.assertRaises(ValueError):
                L["claim"](other,self.pin,False)
            L["claim"](a,self.pin,False)
            with self.assertRaises(FileExistsError):
                L["claim"](a,self.pin,False)
            with self.assertRaises(ValueError):
                self.study.collect(SimpleNamespace(index=2))

    @unittest.skipUnless((L["ROOT"].parent/"project-warm-interactive").is_dir() and
                         (L["ROOT"].parent/"project-combined").is_dir(),"needs approved source siblings")
    def test_scope_in_memory_only(self):
        g=L["G"]
        base,combined=[L["ROOT"].parent/p for p in ("project-warm-interactive","project-combined")]
        with patch("subprocess.Popen",side_effect=AssertionError("unexpected process")):
            before,_=g["G"]["compose"](base,combined)
            files,manifest=g["compose"](base,combined)
        self.assertEqual(digest(encode(manifest)),L["STAGE"])
        self.assertEqual(digest(encode(manifest["files"])),L["SOURCE"])
        entry=g["G"]["G"]["ENTRY"]
        self.assertEqual([k for k in files if files[k]!=before[k]],[entry])
        text=files[entry].decode().split("let keysAllowed: [[String]] = ",1)[1].split("let selected =",1)[0]
        self.assertEqual(Q["json"].loads(text),[c+[r] for c,r in zip(L["COMMANDS"],L["ARMS"],strict=True)])


if __name__=="__main__":
    unittest.main()
