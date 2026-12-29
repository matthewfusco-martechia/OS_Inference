"""Public synthetic controls only. Optional Swift interpreter, inert CPU-only reader."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"study.py"))
F = runpy.run_path(str(HERE/"fake.py"))
Y = S["STAGE"]
Policy = S["Sustained"]
ROW = S["ROW"]
REFS = F["controls"]()
PLAN = dict(n=8192,profile="screen",cap_bytes=2560<<20,memory_limit_exclusive=12<<30,
            scores={n:{"exact":True,"visible":True} for n in ("agent_a","agent_b","chat_short")},
            controls=REFS)
ARGS = argparse.Namespace(base=HERE.parents[2]/"project-before-commit",swift=False)


class Portable(unittest.TestCase):
    def test_registration(self):
        cmds, arms = Policy.schedule(8192,"screen")
        self.assertEqual(arms,["cancel","idle","loaded"])
        self.assertEqual([c[2:] for c in cmds],[["decode","8"],["alone","0"],["decode","8"]])
        self.assertEqual([len(r["ids"]) for r in REFS],[28,28,7])
        for arm in arms:
            self.assertEqual(Policy.options(arm),
                             dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",
                                  OS_PROJECT_VETO="recheck",OS_PROJECT_SUSTAINED=arm))
        with self.assertRaises(ValueError):
            Policy.schedule(32704,"screen")
        with self.assertRaises(ValueError):
            Policy.options("timing")
        with self.assertRaises(ValueError):
            Policy.schedule(8192,"generation")

    def test_held_and_paused(self):
        self.assertEqual(S["state"]({},REFS)["allocated_bytes"],0)
        for i, prior in enumerate((0,8704,11264,11264)):
            agent = S["ledger"](i%2,prior*ROW,False)
            chat = S["ledger"](2,prior*ROW,False)
            self.assertEqual(agent["required"]/2**20,(495,607.5,720,720)[i])
            self.assertEqual(chat["required"]/2**20,(405,517.5,630,630)[i])
            self.assertEqual(chat["paused"],agent["extra"])
            self.assertEqual(chat["held"],agent["held"]+agent["extra"])
        self.assertEqual(S["ledger"](2,0,True)["required"],512*ROW)
        with self.assertRaises(ValueError):
            S["ledger"](1,2560<<20,False)

    def test_active_not_stored(self):
        full = S["state"]({0:2,1:4,2:5},REFS)
        self.assertEqual(full["allocated_bytes"],11776*ROW)
        self.assertEqual(full["active_rows"],6144+2*(8192-6144+27)+134)
        changed = S["state"]({0:6,1:4,2:5},REFS)
        self.assertEqual(full["slots"],changed["slots"])
        self.assertNotEqual(full,changed)

    def test_source_scope(self):
        if not ARGS.base.is_dir():
            self.skipTest("separate pinned native checkout required")
        before, after = Y["inventory"](ARGS.base),Y["generate"](ARGS.base)
        self.assertEqual(set(before),set(after))
        self.assertEqual({k for k in before if before[k]!=after[k]},
            {Y["READER"],Y["BUILD"]}|{Y["SRC"]+k+".swift" for k in
                                     ("LiveInbox","InteractiveProducer","InteractiveContract","WarmControl")})
        self.assertEqual(Y["digest"](after),Policy.source)
        self.assertEqual(after[Y["READER"]],before[Y["READER"]]+b"\n"+(HERE/"Reader.swift.in").read_bytes()+b"\n")
        self.assertNotIn(b"CPU_FAKE",b"".join(after.values()))
        self.assertNotIn(b"Thread.sleep",after[Y["SRC"]+"InteractiveContract.swift"])
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            out = Path(temp)/"overlay"
            proof = Y["render"](ARGS.base,out)
            self.assertEqual(proof,Y["render"](ARGS.base,out,True))
            self.assertEqual(Y["V"]["L"]["C"]["native"](out),Policy.source)
            with self.assertRaises(ValueError):
                Y["render"](out)
            (out/Y["READER"]).write_text("wrong")
            with self.assertRaises(ValueError):
                Y["render"](ARGS.base,out,True)

    def test_production_defines(self):
        if not ARGS.base.is_dir():
            self.skipTest("separate pinned native checkout required")
        data = Y["generate"](ARGS.base)
        flags = F["veto_flags"](data)
        self.assertIn("-DOS_PROJECT_SUSTAINED",flags)
        self.assertNotIn("-DOS_PROJECT_RELIABLE",flags)
        for source, member in [("LiveInbox","var idle: Bool"),
                               ("InteractiveProducer","func finished(by deadline: DispatchTime)")]:
            text = data[Y["SRC"]+source+".swift"].decode()
            self.assertIn("#if OS_PROJECT_RELIABLE || OS_PROJECT_SUSTAINED\n    "+member,text)


def measured(event):
    arm = event["arm"]
    commands,arms = Policy.schedule(8192,"screen")
    return dict(Policy.verify(None,PLAN,event,None,commands[arms.index(arm)],arm,event["audited_ns"]+1),
                arm=arm,swapouts=0,missed_polls=0,sampled_peak_bytes=19,sampled_below_12_gib=True)


class InertScheduler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARGS.swift:
            raise unittest.SkipTest("add --swift to exercise the offline interpreter")
        cls.events = F["events"](ARGS.base)

    def test_separate_file_api(self):
        self.assertNotIn("-DOS_PROJECT_RELIABLE",F["typecheck"](ARGS.base))

    def test_normalization_and_outcome(self):
        output = []
        for event in self.events:
            relative = Y["V"]["L"]["C"]["relative"](event,event["preload"]["start_ns"]-1)
            self.assertLess(len(json.dumps(relative)),1<<20)
            output.append(measured(relative))
            result = Policy.outcome(output,PLAN)
            self.assertEqual(result["complete"],len(output)==3)
        self.assertTrue(result["functional_screen"])
        self.assertFalse(result["release_qualified"])
        self.assertFalse(result["paired_p95_established"])
        self.assertEqual(len(result["matched_windows"]),4)
        self.assertEqual([r["callbacks"] for r in output],[137,28,140])
        self.assertEqual([r["completed_chats"] for r in output],[3,4,4])
        self.assertEqual([r["resumes"] for r in output],[4,0,4])
        self.assertEqual([r["peak_required_kv_bytes"] for r in output],[720<<20,512*ROW,720<<20])
        self.assertEqual(output[0]["windows"][1]["status"],"cancelled")
        for field,bad in (("missed_polls",1),("swapouts",1),("lifetime_rss_bytes",12<<30),
                          ("sampled_peak_bytes",12<<30),("sampled_below_12_gib",False),
                          ("native_resumed",False),("completed_chats",3)):
            trial = deepcopy(output)
            trial[2][field] = bad
            self.assertFalse(Policy.outcome(trial,PLAN)["functional_screen"])
        with self.assertRaises(ValueError):
            Policy.outcome(output[::-1],PLAN)

    def wrong(self,idx,key,value):
        event = deepcopy(self.events[idx])
        dst = event
        for k in key[:-1]:
            dst = dst[k]
        dst[key[-1]]=value
        with self.subTest(key=key), self.assertRaises((ValueError,TypeError)):
            measured(event)

    def test_replay_and_retention(self):
        for key,val in [
            (["owner_denied"],False),(["preload","retained_bytes"],ROW),
            (["windows",3,"denial","ids"],[19]),(["windows",2,"denial","begin_ns"],12),
            (["windows",1,"replay_denied"],False),(["windows",3,"stale_release_denied"],False),
            (["windows",3,"live","generations","0"],2),(["windows",3,"released","generations","1"],4),
            (["windows",0,"released","slots","2"],{"active_tokens":134}),
            (["windows",1,"live","slots","0","cache_sha256"],"0"*64),
            (["windows",2,"chat","reused"],128),(["windows",3,"agent","reused"],0),
            (["windows",3,"agent","admission","held"],8704*ROW),
            (["windows",3,"chat","admission","paused"],0),
            (["windows",3,"memory","peak_resident_bytes"],1),
            (["final","shared_rows"],0)]:
            self.wrong(2,key,val)

    def test_cancel_and_clock_failures(self):
        for key,val in [
            (["chat","gate_ns"],1),(["chat","ids"],REFS[2]["ids"]),(["chat","active_tokens"],134),
            (["cancellation","after"],5),(["cancellation","start_ns"],1),
            (["live","generations","2"],3),(["signal_ns"],1),(["submit_ns"],2),
            (["agent_enqueued_ns"],3),(["agent","polls",0,"rows"],2048),
            (["agent","requested_ordinal"],12),(["agent","native_resume_ns"],None),
            (["agent","token_times_ns",4],1),(["grant_end_ns"],0),(["retired_ns"],0),
            (["ring","veto","steps",2,"ordinal"],2),(["ring","initial","max_inflight"],2)]:
            self.wrong(0,["windows",1]+key,val)

    def test_idle_and_signal(self):
        self.wrong(1,["windows",0,"separate"],True)
        self.wrong(1,["windows",1,"agent_enqueued_ns"],1)
        self.wrong(1,["windows",1,"signal_ns"],1)
        self.wrong(1,["windows",2,"chat","admission","held"],512*ROW)
        self.wrong(2,["windows",3,"agent","token_times_ns"],[1,2])

    def test_late_with_no_continuation(self):
        # CPU-only boundary examples, independent of the fake's forced pickup.
        w = deepcopy(self.events[2]["windows"][3])
        a = w["agent"]
        calls = a["callback_times_ns"]
        drain = calls[-1]+10
        a.update(requested_ordinal=None,requested_ns=None,native_resume_ns=None,drained_ns=drain,
                 drained_ordinal=28,native_end_ns=drain+60,gate_ns=drain+70,return_ns=drain+80)
        w["work_end_ns"] = drain+90
        a["polls"][-1]["at_ns"] = drain+20
        ring = S["W"]["decoder"](a,"one")
        steps = [dict(ordinal=i+1,step=i,resumed=False,rechecked=True,attempt_ns=t,
                      encoded_ns=t+1,committed_ns=t+1) for i,t in enumerate(calls[:-1])]
        w["ring"] = dict(ring,veto=dict(attempted=27,committed=27,discarded=0,steps=steps))
        a["resume_ns"] = drain+45
        w["submit_ns"],w["reply_ns"] = drain+1,drain+15
        w["chat"].update(received_ns=drain+2,begin_ns=drain+20,return_ns=drain+40)
        self.assertEqual(S["background"](w,8,1),"terminal")
        a["resume_ns"] = None
        w["submit_ns"],w["reply_ns"] = drain+21,drain+25
        w["chat"] = dict(status="deferred",ids=[],received_ns=drain+22,end_ns=drain+24)
        self.assertEqual(S["background"](w,8,1),"deferred")
        w["chat"]["received_ns"] = drain+19
        with self.assertRaises(ValueError):
            S["background"](w,8,1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base",type=Path,default=HERE.parents[2]/"project-before-commit")
    p.add_argument("--swift",action="store_true")
    ARGS,rest = p.parse_known_args()
    unittest.main(argv=[__file__]+rest)
