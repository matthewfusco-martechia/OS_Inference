"""Pure software controls. Reads only published assertions and receipts, never a private launch."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
SOURCE="--source" in sys.argv
if SOURCE:
    sys.argv.remove("--source")
M=runpy.run_path(str(HERE/"study.py"))
S,D,W,Policy,pack,digest,ROW=(M[k] for k in ("S","D","W","Policy","encode","digest","ROW"))
F=runpy.run_path(str(HERE.parent/"ProjectWarmKeys/test_study.py"))
U=runpy.run_path(str(HERE.parent/"ProjectSustainedLong/test_study.py"))
CTX,REF=F["ctx"],F["refs"]
STATE=M["bind"](D["state"],ROW=ROW,REF=REF)
SHORT=M["SHORT"]


def seal(study,plan,rows,folder):
    (folder/"plan.json").write_bytes(pack(plan))
    for i,r in enumerate(rows):
        (folder/f"{i:02}.json").write_bytes(pack(r))
    pin=digest(pack(plan))
    report,registry=study.done(folder,pin)
    (folder/"verified.json").write_bytes(pack(report))
    (folder/"registry.json").write_bytes(pack(registry))
    stamp=digest(pack(registry))
    return (folder,pin,stamp),study.replay(folder,stamp)


def earlier(rows,study,plan):
    """Preserve synthetic durations. New clocks let us test cross-archive replay refusal."""
    shift=study.last-rows[0]["started_ns"]+10**9
    pin=digest(pack(plan))
    for i,r in enumerate(rows):
        r.update(pin=pin,started_ns=r["started_ns"]+shift,ended_ns=r["ended_ns"]+shift)
        r["trace"].update(command=plan["commands"][i],binary_sha256=plan["binary"])
        r["events"]=F["F"]["delay"](r["events"],1,500)
        r["trace"]["samples"][1]["seconds"]+=1.e-6
    return rows


def synthetic(short,study,plan):
    """Lift the public short clocks only as grammar examples. Never physical evidence."""
    data=earlier(deepcopy(short),study,plan)
    for raw in data:
        e,=raw["events"]
        e.update(n=32704,run="sustained-32704-"+e["arm"])
        e["preload"].update(REF[2],allocated_bytes=512*ROW)
        prior=0
        for i,w in enumerate(e["windows"]):
            a,t=w["agent"],w["chat"]
            t.update(prompt_sha256=REF[2]["prompt_sha256"],admission=M["ledger"](2,prior,a is None))
            if t["status"]=="cancelled":
                t.update(ids=REF[2]["ids"][:4])
            else:
                t.update(deepcopy(REF[2]),allocated_bytes=prior+512*ROW)
            for tag in ("live","released"):
                w[tag]=STATE({int(k):v for k,v in w[tag]["generations"].items()})
            if a:
                a.update(deepcopy(REF[i%2]),admission=M["ledger"](i%2,prior,False),
                         allocated_bytes=w["live"]["allocated_bytes"],reused=0 if i==0 else 30660)
                close=a["polls"][-1]["at_ns"]
                a["polls"]=[dict(rows=r,layer=l,at_ns=close if l==0 else a["opened_ns"]+j+1)
                            for j,(r,l) in enumerate(D["polls"](i==0))]
            prior=w["released"]["allocated_bytes"]
        e["final"]=deepcopy(w["released"])
    return data


class Long(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A synthetic stand-in for the already independently tested reverse and
        # cancellation ancestry. The full warm validator still executes twice.
        warm,p,pin=F["screen"]()
        raw=[F["capture"](p,pin,i) for i in range(16)]
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            triple,report=seal(warm,p,raw,Path(td))
            cls.warm=(p,report["summary"],M["A"]["review"](screen=triple))
            with patch.dict(M["W"],prepare=lambda *a:warm):
                cls.links,prior=M["ancestry"](CTX,None,None,None,triple,None)
        cls.short=M["records"](warm,SHORT[0],SHORT[2],3)
        cls.service=M["Study"](CTX,cls.links,prior)
        cls.p=cls.service.plan("e"*64,32704,"screen")
        cls.pin=digest(pack(cls.p))
        cls.rows=synthetic(cls.short,cls.service,cls.p)

    def test_predecessors(self):
        p,summary,edit=self.warm
        M["check_screen"](p,summary,edit)
        receipt=M["prerequisites"](self.service)
        self.assertFalse(receipt["authorization"])
        self.assertEqual(receipt["k32"]["screen"]["pin"],digest(pack(p)))
        self.assertIsNone(receipt["sustained_g64"])
        for field,bad in (("screen_pass",False),("ordinary_delivered",False),
                          ("all_correct",39),("matched_active_states",39),("eligible",False)):
            with self.assertRaises(ValueError):
                M["check_screen"](p,dict(summary,**{field:bad}),edit)
        for field,bad in (("row_bytes",46080),("controls",D["REF"]),("stage","0"*64),
                          ("profile_label","packed"),("reserve",2560*46080)):
            with self.assertRaises(ValueError):
                M["check_screen"](dict(p,**{field:bad}),summary,edit)
        for field,bad in (("correct_positions",8),("service_ids",780),("missed_service_windows",[3])):
            with self.assertRaises(ValueError):
                M["check_screen"](p,summary,dict(edit,k32=dict(edit["k32"],**{field:bad})))
        with self.assertRaises(ValueError):
            M["ancestry"](CTX,("not-opened","0"*64,"0"*64),None,None,None,None)
        for tag in ("control","receiver","screen","g64","parent","short"):
            with self.assertRaises(ValueError):
                self.service.plan(self.p[tag]["binary"],32704,"screen")
        for args in (("x",32704,"screen"),("a"*64,8192,"screen"),("a"*64,32704,"generation")):
            with self.assertRaises(ValueError):
                self.service.plan(*args)

    def test_g64_separate(self):
        control=D["Study"](CTX,SHORT)
        p=control.plan("a"*64,32704,"screen")
        rows=earlier([U["scenario"](i) for i in range(3)],control,p)
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            triple,_=seal(control,p,rows,Path(td))
            g64,old=M["original"](CTX,triple)
            self.assertEqual(g64["summary"]["incorrect"],4)
            self.assertFalse(g64["summary"]["functional_screen"])
            alt=M["Study"](CTX,dict(self.links,sustained_g64=g64),set())
            plan=alt.plan(self.p["binary"],32704,"screen")
            self.assertNotEqual(digest(pack(plan)),self.pin)
            self.assertEqual(plan["controls"],self.p["controls"])
            self.assertGreaterEqual(alt.last,old[-1]["ended_ns"])
            with self.assertRaises(ValueError):
                M["original"](CTX,(*triple[:2],"0"*64))
            old[-1]["events"][0]["after"]["peak_mlx_bytes"]=12<<30
            with tempfile.TemporaryDirectory(dir=HERE) as broken:
                bad,c=seal(control,p,old,Path(broken))
                self.assertFalse(c["summary"]["resource_checks"])
                with self.assertRaises(ValueError):
                    M["original"](CTX,bad)

    def test_software_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            triple,result=seal(self.service,self.p,self.rows,Path(td))
            s=result["summary"]
            self.assertEqual((s["attempted"],s["committed"],s["correct"],s["cancelled"]),(20,19,19,1))
            self.assertEqual((s["matched_expected_callbacks"],s["preload_ids"]),(305,21))
            self.assertEqual((s["correct_agents"],s["correct_chats"]),(8,11))
            self.assertTrue(s["functional_screen"])
            self.assertEqual(len(s["matched_windows"]),4)
            self.assertIsNone(s["known_g64_control"])
            self.assertFalse(s["release_qualified"] or s["paired_p95_established"] or s["timing_eligible"])
            self.assertEqual(s["all_measured_work"]["correct_fraction"],19/20)
            self.assertEqual(s["loaded_correct_tasks_per_minute"],8*60e9/result["runs"][2]["service_ns"])
            self.assertEqual(s["peak_required_kv_bytes"],1900<<20)
            self.assertEqual(s["final_kv_bytes"],35840*ROW)
            self.assertEqual(result["runs"][2]["active_rows_final"],34802)
            with self.assertRaises(ValueError):
                self.service.replay(triple[0],"0"*64)
            (triple[0]/"00.json").write_bytes(pack(self.rows[2]))
            with self.assertRaises(ValueError):
                self.service.replay(triple[0],triple[2])

    def test_counts(self):
        for i,prior in enumerate((0,33280,35840,35840)):
            req=M["ledger"](i%2,prior*ROW,False)
            chat=M["ledger"](2,prior*ROW,False)
            self.assertEqual(req["required"]/2**20,(1662.5,1781.25,1900,1900)[i])
            self.assertEqual(chat["required"]/2**20,(1567.5,1686.25,1805,1805)[i])
            self.assertEqual(chat["paused"],req["extra"])
        self.assertEqual(STATE({0:1,1:2,2:3})["active_rows"],34968)
        self.assertEqual(M["ledger"](2,0,True)["required"],512*ROW)
        with self.assertRaises(ValueError):
            M["ledger"](0,2560<<20,False)
        self.assertEqual(Policy.options("loaded"),dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",
             OS_PROJECT_SUSTAINED="loaded",OS_PROJECT_VETO="recheck",OS_PROJECT_LONG_HANDOFF="1",OS_REQUIRE_POWER="1"))

    def test_actual_replacements(self):
        event=self.rows[2]["events"][0]
        # Invalid receipts after either replacement must fail on the real reducer.
        for path,bad in ((("agent","admission","held"),33280*ROW),
                         (("agent","admission","reserve"),2560*46080),
                         (("agent","admission","shared_rows"),30720),
                         (("agent","admission","candidate"),30720*ROW),
                         (("agent","cache_sha256"),D["REF"][0]["cache_sha256"]),
                         (("agent","reused"),0),(("agent","polls",0,"rows"),2044),
                         (("released","generations","0"),1),(("live","slots","1","active_tokens"),32724),
                         (("chat","reused"),1),(("chat","admission","paused"),0),
                         (("chat","visible_ns"),1),(("ring","veto","attempted"),0),
                         (("denial","ids"),[1]),(("replay_denied",),False),(("stale_release_denied",),False)):
            e=deepcopy(event)
            obj=e["windows"][2]
            for k in path[:-1]:
                obj=obj[k]
            obj[path[-1]]=bad
            with self.subTest(path=path),self.assertRaises(ValueError):
                Policy.verify(CTX,self.p,e,None,self.p["commands"][2],"loaded",self.rows[2]["ack_ns"])

    def test_no_publication_or_replay(self):
        for field,bad in (("ids",REF[2]["ids"]),("allocated_bytes",0),("reused",0),
                          ("gate_ns",10),("cache_sha256",REF[2]["cache_sha256"]),("status","served")):
            e=deepcopy(self.rows[0]["events"][0])
            e["windows"][1]["chat"][field]=bad
            with self.assertRaises(ValueError):
                Policy.verify(CTX,self.p,e,None,self.p["commands"][0],"cancel",self.rows[0]["ack_ns"])
        for field in ("token_times_ns","callback_times_ns"):
            h=digest(pack(self.rows[0]["events"][0]["windows"][1]["chat"][field]))
            with self.assertRaises(ValueError):
                M["streams"](self.rows,{h})
        with self.assertRaises(ValueError):
            M["streams"](self.short,self.service.prior)

    def test_mid_b_cancellation_and_resume(self):
        for path,bad in ((("cancellation","after"),5),(("live","slots","2"),{}),
                         (("agent","native_resume_ns"),1),(("released","generations","0"),77),
                         (("agent","token_times_ns",22),1),(("chat","callback_times_ns",3),1),
                         (("agent","resume_ns"),None),(("ring","veto","committed"),0)):
            e=deepcopy(self.rows[0]["events"][0])
            obj=e["windows"][1]
            for k in path[:-1]:
                obj=obj[k]
            obj[path[-1]]=bad
            with self.subTest(path=path),self.assertRaises(ValueError):
                Policy.verify(CTX,self.p,e,None,self.p["commands"][0],"cancel",self.rows[0]["ack_ns"])
        # A terminal pause immediately before stop is insufficient evidence of
        # resumed answer generation, even if all IDs were otherwise delivered.
        out=self.service.summarize(self.p,self.pin,self.rows)
        out["runs"][0]["nonterminal_resumes"]=3
        held=Policy.outcome(out["runs"],self.p)
        self.assertFalse(held["prefix_safe"] or held["protocol_screen"] or held["functional_screen"])

    def test_stopped_or_resource_hold(self):
        out=self.service.summarize(self.p,self.pin,self.rows[:1])["summary"]
        self.assertFalse(out["functional_screen"])
        self.assertTrue(out["prefix_safe"])
        rows=deepcopy(self.rows)
        rows[0]["events"][0]["after"]["peak_mlx_bytes"]=12<<30
        out=self.service.summarize(self.p,self.pin,rows[:1])["summary"]
        self.assertFalse(out["prefix_safe"])
        with self.assertRaisesRegex(ValueError,"past failed"):
            self.service.summarize(self.p,self.pin,rows)
        with self.assertRaises(ValueError):
            self.service.summarize(self.p,self.pin,[dict(self.rows[0],swap_after=-1)])

    @unittest.skipUnless(SOURCE,"--source for sibling Swift/Metal inputs")
    def test_in_memory_stage(self):
        args=[S["ROOT"].parent/k for k in ("project-before-commit","project-warm-interactive","project-combined")]
        original=S["S"]["generate"](args[0])
        files,proof=S["compose"](*args)
        self.assertEqual(S["S"]["digest"](files),M["SOURCE"])
        self.assertEqual(digest(pack(proof)),M["STAGE"])
        self.assertEqual({k for k in files if files[k]!=original[k]},S["CHANGES"])
        self.assertEqual(files[S["G"]["BUILD"]],original[S["G"]["BUILD"]])
        self.assertIn(b"prior.privateRows == 166",files[S["READER"]])
        self.assertIn(b"OS_PROJECT_LONG_HANDOFF",files[S["ENTRY"]])
        self.assertIn(b"try record(pass, outer, .served, 28)",files[S["HOST"]])
        self.assertNotIn(b"21 : 28",files[S["HOST"]])
        warm=S["W"]["compose"](*args[1:])[0]
        stock=S["G"]["inventory"](args[1])
        self.assertNotEqual(warm[S["METAL"]],files[S["METAL"]])
        with self.assertRaises(ValueError):
            S["overlay"](files,stock,warm)
        warm[S["READER"]]+=b"\n"
        with self.assertRaises(ValueError):
            S["overlay"](original,stock,warm)


if __name__=="__main__":
    unittest.main()
