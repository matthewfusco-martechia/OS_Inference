"""CPU-only fixtures from the public, sealed 8K parent. No 32K session clocks are read."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"study.py"))
S, L, Policy, REF = (M[k] for k in ("S","L","SustainedLong","REF"))
EVIDENCE = HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
DATA = EVIDENCE/"sustained-8192-01/data"
N = 32704
BASE = None
if "--base" in sys.argv:
    j = sys.argv.index("--base")
    BASE = Path(sys.argv[j+1])
    del sys.argv[j:j+2]


def read(name,digest):
    return json.loads(M["read"](DATA,name,digest))


REG = read("registry.json",M["STAMP8"])
PARENT = read("plan.json",M["PIN8"])
SCORES = json.loads(M["read"](EVIDENCE/"w-screen-32704-01/data","plan.json",
    "8901db4f5e1448c775d6dc962e2a3c2371134186dbc74909f46aa6cc05d26f4f"))["scores"]
PLAN = dict(n=N,profile="screen",controls=REF,scores=SCORES,max_predictions=64,stops=[151643,151645],
            cap_bytes=2560<<20,memory_limit_exclusive=12<<30)


def scenario(index):
    """Exercise only the response parser. Clocks are synthetic for 32K and cannot be sealed."""
    name = f"{index:02}.json"
    raw = read(name,REG["files"][name])
    e = raw["events"][0]
    e.update(n=N,run="sustained-32704-"+e["arm"])
    e["preload"].update(REF[2])
    prior = 0
    for i,w in enumerate(e["windows"]):
        a,t = w["agent"],w["chat"]
        cut = t["status"]=="cancelled"
        t.update(prompt_sha256=REF[2]["prompt_sha256"],admission=M["ledger"](2,prior,a is None))
        if not cut:
            t.update(REF[2],allocated_bytes=prior+512*46080)
        for label in ("live","released"):
            w[label]=M["state"]({int(k):v for k,v in w[label]["generations"].items()})
        if a:
            ref = REF[i%2]
            count = len(ref["ids"])
            a.update(ref,reused=0 if i==0 else 30660,admission=M["ledger"](i%2,prior,False),
                     allocated_bytes=w["live"]["allocated_bytes"])
            a["token_times_ns"]=a["token_times_ns"][:count]
            a["callback_times_ns"]=a["callback_times_ns"][:count]
            close = a["polls"][-1]["at_ns"]
            polls = M["polls"](i==0)
            a["polls"] = [dict(rows=r,layer=l,at_ns=close if l==0 else a["opened_ns"]+k+1)
                          for k,(r,l) in enumerate(polls)]
            ring = M["W"]["decoder"](a,"one")
            v = w["ring"]["veto"]
            committed = ring["initial"]["submitted"]+ring["resumed"]["submitted"]
            v.update(committed=committed,attempted=committed+v["discarded"])
            v["steps"] = v["steps"][:v["attempted"]]
            w["ring"] = dict(ring,veto=v)
        prior = w["released"]["allocated_bytes"]
    e["final"] = deepcopy(w["released"])
    return raw


def measured(i,event=None):
    rec = scenario(i)
    command = Policy.schedule(N,"screen")[0][i]
    result = Policy.verify(None,PLAN,event or rec["events"][0],None,command,M["ARMS"][i],rec["ack_ns"])
    return dict(result,arm=M["ARMS"][i],swapouts=0,missed_polls=0,sampled_below_12_gib=True,
                sampled_peak_bytes=100,elapsed_s=rec["elapsed_ns"]/1e9)


class Replay(unittest.TestCase):
    def test_parent(self):
        # Exercise the public event replay directly. The CLI additionally rebuilds
        # the parent plan, scores and sampler using the frozen external tokenizer.
        reg_report = read("verified.json",REG["report_sha256"])
        self.assertEqual(REG["pin"],M["PIN8"])
        self.assertEqual(PARENT["sources"],S["BASE"])
        self.assertEqual(PARENT["additional"],M["P"]["Sustained"].files())
        self.assertTrue(reg_report["summary"]["functional_screen"])
        rows = [read(k,v) for k,v in sorted(REG["files"].items())]
        self.assertTrue(M["VIS"]["review"](PARENT,reg_report,rows)["visibility_valid"])
        for i,row in enumerate(rows):
            data=M["P"]["audit"](row["events"][0],PARENT["controls"],row["arm"],row["ack_ns"])
            self.assertEqual(data,reg_report["runs"][i]["windows"])
        with self.assertRaises(ValueError):
            M["parent_replay"](None,DATA,"0"*64,M["STAMP8"])
        with self.assertRaises(ValueError):
            M["parent_replay"](None,DATA,M["PIN8"],"1"*64)

    def test_confirmed_shape(self):
        self.assertEqual([len(x["ids"]) for x in REF],[21,28,7])
        self.assertEqual([x["active_tokens"] for x in REF],[32724,32731,166])
        self.assertEqual([len(M["polls"](k)) for k in (True,False)],[626,41])
        self.assertEqual(M["polls"](True)[0],(2044,1))
        self.assertEqual(M["polls"](False)[0],(32703,1))
        self.assertEqual(Policy.schedule(N,"screen")[1],["cancel","idle","loaded"])
        for n,profile in ((8192,"screen"),(N,"generation")):
            with self.assertRaises(ValueError):
                Policy.schedule(n,profile)
        with self.assertRaises(ValueError):
            Policy.options("bad")
        self.assertEqual(Policy.options("loaded"),dict(OS_PROJECT_WARM="1",OS_PROJECT_WARM_RING="one",
                                                       OS_PROJECT_VETO="recheck",OS_PROJECT_SUSTAINED="loaded"))

    def test_full_parent_and_synthetic_child_replay(self):
        # The digit-only CPU adapter replays the parent using the public manifest.
        # The CLI uses the original tokenizer and cannot select this adapter.
        mock = runpy.run_path(str(HERE.parent/"ProjectWarmEligibility/test_check.py"))
        study = M["Study"](mock["offline"]().ctx,(DATA,M["PIN8"],M["STAMP8"]))
        p = study.plan("a"*64,N,"screen")
        self.assertEqual(p["short"]["binary"],PARENT["binary"])
        self.assertEqual(p["scores"],SCORES)
        with self.assertRaises(ValueError):
            study.plan(PARENT["binary"],N,"screen")
        pack = M["encode"]
        pin = M["digest"](pack(p))
        rows = [scenario(i) for i in range(3)]
        with self.assertRaisesRegex(ValueError,"chronology"):
            study.summarize(p,pin,rows)
        shift = study.last - rows[0]["started_ns"] + 10**9
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            (root/"plan.json").write_bytes(pack(p))
            for i,r in enumerate(rows):
                r.update(pin=pin,started_ns=r["started_ns"]+shift,ended_ns=r["ended_ns"]+shift)
                r["trace"].update(command=p["commands"][i],binary_sha256=p["binary"])
                (root/f"{i:02}.json").write_bytes(pack(r))
            report,reg=study.done(root,pin)
            (root/"registry.json").write_bytes(pack(reg))
            (root/"verified.json").write_bytes(pack(report))
            stamp=M["digest"](pack(reg))
            out=study.replay(root,stamp)
            self.assertEqual(out["summary"]["matched_expected_callbacks"],277)
            self.assertTrue(out["summary"]["protocol_screen"])
            self.assertFalse(out["summary"]["functional_screen"])
            with self.assertRaises(ValueError):
                study.replay(root,"0"*64)
            rows[0]["events"][0]["before"]["peak_mlx_bytes"]=12<<30
            with self.assertRaisesRegex(ValueError,"past failed"):
                study.summarize(p,pin,rows)
            (root/"02.json").write_bytes(pack(rows[1]))
            with self.assertRaises(ValueError):
                study.replay(root,stamp)

    def test_storage(self):
        m = 1<<20
        for i,prior in enumerate((0,33280,35840,35840)):
            job = M["ledger"](i%2,prior*46080,False)
            chat = M["ledger"](2,prior*46080,False)
            self.assertEqual(job["required"]/m,(1575,1687.5,1800,1800)[i])
            self.assertEqual(chat["required"]/m,(1485,1597.5,1710,1710)[i])
            self.assertEqual(job["candidate"],30720*46080 if i==0 else 0)
            self.assertEqual(job["shared_rows"],30660)
            self.assertEqual(chat["paused"],job["extra"])
        final = M["state"]({0:6,1:8})
        self.assertEqual((final["active_rows"],final["allocated_bytes"]),(34795,35840*46080))
        with self.assertRaises(ValueError):
            M["ledger"](0,2560<<20,False)

    def test_wrong_answer_and_charged_time(self):
        rows = [measured(i) for i in range(3)]
        summary = Policy.outcome(rows,PLAN)
        self.assertEqual([r["callbacks"] for r in rows],[123,28,126])
        self.assertEqual([r["correct"] for r in rows],[5,4,6])
        self.assertEqual([r["completed_chats"] for r in rows],[3,4,4])
        self.assertEqual((summary["correct"],summary["committed"],summary["attempted"]),(15,19,20))
        self.assertEqual((summary["incorrect"],summary["cancelled"]),(4,1))
        self.assertEqual(summary["loaded_correct_tasks_per_minute"],6*60e9/rows[2]["service_ns"])
        self.assertEqual(summary["all_measured_work"]["correct_tasks_per_minute"],
                         15*60e9/sum(r["service_ns"] for r in rows))
        self.assertTrue(summary["protocol_screen"])
        self.assertEqual(len(summary["descriptive_windows"]),4)
        self.assertIsNone(summary["matched_windows"])
        self.assertFalse(any(summary[k] for k in ("functional_screen","paired_p95_established","release_qualified")))
        self.assertEqual(summary["final_kv_bytes"],1575<<20)
        self.assertFalse(Policy.outcome(rows[:1],PLAN)["protocol_screen"])
        wrong=deepcopy(PLAN)
        wrong["scores"]["agent_a"]["exact"]=True
        with self.assertRaises(ValueError):
            M["controls"](wrong)

    def test_cancellation_and_identity(self):
        for field,value in (("gate_ns",1),("active_tokens",166),("cache_sha256","0"*64),
                            ("ids",REF[2]["ids"]),("reused",0)):
            e=scenario(0)["events"][0]
            e["windows"][1]["chat"][field]=value
            with self.assertRaises(ValueError,msg=field):
                measured(0,e)
        for path in (("released","generations","1"),("live","slots","0","cache_sha256"),
                     ("agent","polls",0,"rows"),("agent","admission","held"),("agent","reused"),
                     ("chat","visible_ns"),("chat","admission","paused"),("ring","veto","attempted"),
                     ("denial","status"),("replay_denied",),("stale_release_denied",)):
            e=scenario(2)["events"][0]
            obj=e["windows"][3]
            for key in path[:-1]:
                obj=obj[key]
            obj[path[-1]]=0
            with self.assertRaises(ValueError,msg=str(path)):
                measured(2,e)

    def test_resource_guard(self):
        for key,value in (("missed_polls",1),("swapouts",1),("sampled_below_12_gib",False),
                          *((k,12<<30) for k in M["V"]["PEAKS"])):
            rows=[measured(i) for i in range(3)]
            rows[0][key]=value
            out=Policy.outcome(rows,PLAN)
            self.assertFalse(out["prefix_safe"])
            self.assertFalse(out["protocol_screen"])
            self.assertIsNone(out["loaded_correct_tasks_per_minute"])
            self.assertIsNone(out["descriptive_windows"])
        for key in ("deferred","nonterminal_resumes"):
            rows=[measured(i) for i in range(3)]
            rows[-1][key]=1
            self.assertFalse(Policy.outcome(rows,PLAN)["protocol_screen"])

    @unittest.skipIf(BASE is None,"add --base PATH to check the native source")
    def test_overlay(self):
        parent=S["T"]["generate"](BASE)
        child=S["overlay"](parent)
        self.assertEqual({k for k in parent if parent[k]!=child[k]},{S["HOST"],S["READER"]})
        self.assertEqual(S["digest"](child),Policy.source)
        self.assertIn(b"slot == 0 ? 21 : 28",child[S["HOST"]])
        self.assertIn(b"prior.privateRows == 166",child[S["READER"]])
        with self.assertRaises(ValueError):
            S["overlay"](child)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            out=Path(tmp)/"test"
            info=S["render"](BASE,out)
            self.assertEqual(info,S["render"](BASE,out,True))
            self.assertEqual(L["C"]["native"](out),Policy.source)
            (out/S["READER"]).write_bytes(parent[S["READER"]])
            with self.assertRaises(ValueError):
                S["render"](BASE,out,True)


if __name__=="__main__":
    unittest.main()
