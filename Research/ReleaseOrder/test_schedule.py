"""CPU only. No build, device, fixtures, launcher or live inputs."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"policy.py"))
S, R, trace = P["STAGE"], P["ReleaseOrder"], P["trace"]


def packet(arm="after", k=8):
    # Synthetic times deliberately separate all strict boundaries.
    calls = [1000*i+10 for i in range(1,k+3)]
    a = dict(ids=[0]*len(calls), callback_times_ns=calls,token_times_ns=[t-1 for t in calls],
             requested_ordinal=k,drained_ordinal=k,requested_ns=k*1000+110,
             drained_ns=k*1000+120,native_resume_ns=k*1000+900,native_end_ns=calls[-1]+1)
    t = k*1000
    e = dict(value=k,mode="decode",trigger="token",due_ns=None,agent_a=a,route="agent_a",
             disposition="served",signal_ns=t+11,submit_ns=t+30,received_ns=t+35,reply_ns=t+40,
             chat=dict(begin_ns=t+130,visible_ns=t+500,return_ns=t+700))
    d = [dict(slot=0,depth=1,accepting=True,initial=dict(submitted=k-1,waited=k-1,max_inflight=1)),dict(slot=1)]
    marks = []
    for n in range(2,k+1):
        x = n*1000
        marks.append(dict(ordinal=n,ready_ns=x-90,drop_ns=x+(20 if arm=="after" else -80),
                          dropped_ns=x+(80 if arm=="after" else -20),hint_ns=x+100))
    return e,arm,d,[marks,[]]


def screen():
    jobs, arms = R.schedule(32704,"screen")
    p = dict(n=32704,profile="screen",commands=jobs,arms=arms)
    rows=[]
    for j,arm in zip(jobs,arms,strict=True):
        k = int(j[3])
        late = arm == "before" and k
        queue = (50 if late else 5)*10**6
        rows.append(dict(command=j,arm=arm,mode=j[2],value=k,swapouts=0,missed_polls=0,
                         ticket_correct=True,exact=2 if k else 1,all_visible=True,
                         sampled_below_12_gib=True,tokens=56 if k else 7,jobs=3 if k else 1,
                         on_time_service=bool(k),native_resumed=bool(k),overlap=k>0 and not late,
                         detection=k+int(bool(late)),submit_ns=230000000+queue,
                         intended_ns=230000050+queue,queue_ns=queue,
                         ready_to_visible_ns=230001000+queue,
                         **{x:10<<30 for x in P["PEAKS"]},
                         **{x:10**9 for x in ("agent_a_ns","agent_b_ns","service_ns",
                                              "finish_ns","background_ns")}))
    return p,rows


class Source(unittest.TestCase):
    def test_isolation(self):
        base=S["N"]["read"](S["ROOT"])
        f=S["render"]()
        self.assertEqual(len([k for k in f if f[k]!=base[k]]),10)
        self.assertEqual({k for k in f if f[k]!=base[k] and k.startswith("Apps/")},{S["READER"]})
        kit=S["READER"]
        self.assertEqual(f[kit].replace(b"polling(job), slot: job.slot)",b"polling(job))"),base[kit])
        for file in ("InteractiveContract.swift","InteractiveProducer.swift","LiveInbox.swift","LivePass.swift"):
            k=S["HOST"]+file
            self.assertEqual(base[k],f[k])
        for name in (S["N"]["BUILD"],"Sources/OscillaEngine/Engine.cpp"):
            with self.assertRaises(ValueError): S["patch"]({**base,name:base[name]+b" "})
        self.assertEqual(R.files()["warm"],P["WARM"].files())

    def test_device_boundary(self):
        f=S["render"]()
        mm=f[S["ENGINE"]+"Metal/MetalBackend.mm"].decode()
        new=mm[mm.index("void waitAndRelease("):mm.index("void finish() override")]
        ordered=("[completed waitUntilCompleted]", "MTLCommandBufferStatusCompleted", "results.contents",
                 "commands[s] = nil", "mark.ready_ns", "== 2) deliver", "mark.drop_ns",
                 "mark.dropped_ns", "== 1) deliver")
        self.assertEqual([new.index(x) for x in ordered], sorted(new.index(x) for x in ordered))
        self.assertIn("objc_precise_lifetime",new)
        for x in ("submit(", " commit]", "sleep", "pending(", "retire_mode = ", "dispatch_async"):
            self.assertNotIn(x,new)
        dyn=f[S["ENGINE"]+"DynamicDecode.hpp"].decode()
        measured=dyn[dyn.index("if (initial && trace.retire_mode)"):dyn.index("anchor = gpu.wait(i);")]
        self.assertEqual(measured.count("pending(emitted)"),1)
        self.assertLess(measured.index("if (stopped) break"),measured.index("if (pending(emitted))"))
        self.assertIn("queued != i+1",measured)
        self.assertIn("catch (...) {\n            gpu.finish();\n            throw;",dyn)
        self.assertIn("if (!after(requested, emitted, resume)) return false;",dyn)


class Boundaries(unittest.TestCase):
    def test_synthetic_strict_overlap(self):
        for k in (8,16):
            for arm in ("before","after"):
                self.assertEqual(trace(*packet(arm,k))["overlap"],arm=="after")
        for what, value in (("submit_ns",8020),("reply_ns",8080),("reply_ns",8102)):
            x=packet()
            x[0][what]=value
            self.assertFalse(trace(*x)["overlap"])

    def test_invalid_evidence(self):
        for bad in ("hint","wrong","slot","unset","skip","duplicate","drift","recall","revoke",
                    "cancel","timestamp","premature","admit","missing","resume","order","position"):
            e,arm,d,records=packet()
            m=records[0][-1]
            if bad=="hint": m["hint_ns"]=8079
            elif bad=="wrong": arm="before"
            elif bad=="slot": records[1].append(m)
            elif bad=="unset": d[0]["accepting"]=False
            elif bad=="skip": records[0].pop(0)
            elif bad=="duplicate": records[0].append(m)
            elif bad=="drift": m["ordinal"]=9
            elif bad=="recall": e["agent_a"]["drained_ordinal"]=9
            elif bad=="revoke": e["disposition"]="denied"
            elif bad=="cancel": e["disposition"]="cancelled"
            elif bad=="timestamp": m["ready_ns"]=True
            elif bad=="premature": m["drop_ns"]=8009
            elif bad=="admit": e["chat"]["begin_ns"]=8103
            elif bad=="missing": del m["dropped_ns"]
            elif bad=="resume": e["agent_a"]["native_resume_ns"]=None
            elif bad=="order": m["hint_ns"]=8111
            elif bad=="position": d[0]["initial"]["submitted"]+=1
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                trace(e,arm,d,records)

    def test_inactive(self):
        self.assertFalse(trace({"mode":"alone"},"after",[],[])["overlap"])
        with self.assertRaises(ValueError): trace({"mode":"alone"},"after",[],[[]])
        for profile in ("generation","prompt"):
            with self.assertRaises(ValueError): R.schedule(32704,profile)
        with self.assertRaises(ValueError): R.schedule(8192,"screen")

    def test_screen_cannot_qualify(self):
        p,rows=screen()
        summary=R.outcome(rows,p)
        self.assertTrue(summary["measured_screen_gate"])
        self.assertEqual(summary["wrong_agent_a"],8)
        self.assertIsNone(summary["target_met"])
        self.assertFalse(summary["release_qualified"])
        self.assertFalse(R.outcome(rows[:-1],p)["complete"])
        for key,v in (("overlap",False),("queue_ns",20_000_001),("agent_a_ns",1_030_000_001),
                      ("agent_b_ns",1_030_000_001),("background_ns",1_030_000_001),
                      ("finish_ns",1_030_000_001),("service_ns",1_030_000_001),
                      ("ready_to_visible_ns",290_000_000),("native_resumed",False)):
            mutated=deepcopy(rows)
            mutated[3][key]=v
            self.assertFalse(R.outcome(mutated,p)["measured_screen_gate"],key)
        for key in P["PEAKS"]:
            for index in (1,3):
                mutated=deepcopy(rows)
                mutated[index][key]+=1
                self.assertFalse(R.outcome(mutated,p)["measured_screen_gate"])
        for k,x in (("swapouts",1),("missed_polls",1),("peak_mlx_bytes",12<<30),("exact",3)):
            mutated=deepcopy(rows)
            mutated[3][k]=x
            with self.assertRaises(ValueError): R.outcome(mutated,p)
        with self.assertRaises(ValueError): R.outcome(rows[::-1],p)


class Published(unittest.TestCase):
    def test_whole_replay(self):
        report=runpy.run_path(str(HERE/"audit.py"))["review"]()
        self.assertEqual(report["evidence"]["sender_ns"]["signal_to_reply"]["rank_95"],13083)
        self.assertEqual(report["clocks"]["submit_ns"]["observed_over"],100)
        self.assertEqual(report["wrong_loaded_a"],108)
        self.assertFalse(report["measured_release_window"])

    def test_old_measurements_with_hypothetical_marks(self):
        # Add temporary clocks in RAM only to test canonical acceptance and refusal.
        q=S["pinned"]("Review/Research/ProjectWarmQueueAudit/audit.py",
                      "b13e8945e1215d7f3ad3f0dedc3cc1b9a9707d95641026c7aba598d23476e110")
        ctx=S["pinned"]("Review/scripts/project/registration.py",
                        "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5")
        root=q["SCREEN"].parents[1]/"w-generation-32704-01/data"
        _,plan,_,items,_=q["replay"](q["SCREEN"],root)
        jobs,arms=R.schedule(32704,"screen")
        tagged=dict(plan,study=R.name,profile="screen",sources=R.source,
                    revision=R.revision,commands=jobs,arms=arms)
        for i,item in enumerate(items):
            e,=item["events"]
            a=e["agent_a"]
            m=item["marker"]
            m["release_order"]="before"
            for d in m["decoders"]:
                d["releases"]=[]
                if d["slot"]==0:
                    for n in range(2,a["requested_ordinal"]+1):
                        t=a["token_times_ns"][n-1]
                        d["releases"].append(dict(ordinal=n,ready_ns=t-4,drop_ns=t-3,dropped_ns=t-2,
                            hint_ns=e["signal_ns"] if n==e["value"] else a["callback_times_ns"][n-1]))
            with self.assertRaises(ValueError):
                R.verify((ctx,),plan,e,m,plan["commands"][i],"before",item["ack_ns"])
            cmd=next(j for j,arm in zip(jobs,arms) if arm=="before" and
                     j[2:]==[e["mode"],str(e["value"])])
            e["run"]=m["run"]=cmd[1]
            verify=lambda:R.verify((ctx,),tagged,e,m,cmd,"before",item["ack_ns"])
            self.assertFalse(verify()["overlap"])
            if i == 1:
                for key,value in (("cache_sha256","0"*64),("status","cancelled"),("ids",[]),("reused",1)):
                    tmp=e["chat"][key]
                    e["chat"][key]=value
                    with self.assertRaises((ValueError,AssertionError)): verify()
                    e["chat"][key]=tmp


if __name__=="__main__":
    unittest.main()
