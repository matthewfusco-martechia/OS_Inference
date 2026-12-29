"""Inert phase records plus an optional in-memory differential against frozen sources."""
from argparse import ArgumentParser
from pathlib import Path
import os
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE/"study.py"))
S,T = F["S"],F["T"]
fixture = F["load"](S["PARENT"]/"test_state.py","f7c07452fafc1d138ecd32107bc61da5b70a9ed6f462f5bc12ad7dda91c51aba")
BUILD = dict(schema=1,stage=S["STAGE_PIN"],sources=S["SOURCE_PIN"],inputs=S["A"]["INPUTS"],
             binaries={"ref":"5"*64,"m5extended":"6"*64,"m5attnl":"7"*64},
             shard_bytes=[4000000000,4299999999])
PLAN = F["registration"](BUILD)
JOBS = PLAN["jobs"]
enc,digest,put = T["enc"],T["digest"],T["put"]
PIN = digest(enc(PLAN))
GiB = 1<<30
PB = None


def restamp(e,j):
    e["side_order"] = sorted(e["state"])
    full = F["state_bytes"](e,j)+F["footprint_bytes"](e["memory"])
    e["stderr_sha256"] = digest(full)
    return full


def event(i,previous=PIN):
    j = JOBS[i]
    e = fixture["event"](i,previous)
    e["process"]["binary_sha256"] = j["binary"]
    state = e["state"]
    tail = state["last_ns"]
    state.update(setup_ns=1000,ready_ns=2000,turn_ns=3000,drained_ns=tail+1000,
                 returned_ns=tail+2000,audit_start_ns=tail+3000,audit_end_ns=tail+100000000)
    ticks = [100,200,1100,1200,1300,1400,1500,3100,3200,3300,tail+4100,
             tail+100003100,tail+100003200,tail+100003300]
    n = j["n"]
    used = [-1]*6+[0,0,n-1,n,n+63,n+63,-1,-1]
    rows = []
    for pos,(name,t) in enumerate(zip(F["SITES"],ticks)):
        # Aliasing example. The Metal counter exceeds the process limit.
        gpu = -1 if pos==0 else 17*GiB
        mlx = [-1]*3 if pos<3 else [8*GiB,4<<20,10*GiB if pos==8 else 0]
        files = [3*GiB,4*GiB] if name in F["MAPPED"] else [-1,-1]
        capacity = 0 if pos==6 else j["allocated"] if 7<=pos<=11 else -1
        counters = [GiB//2,GiB,GiB,GiB*2,GiB//2,GiB//2,0]+mlx+[gpu]+files+[capacity,used[pos],240 if pos==9 else 0]
        rows.append([name,t,t+10,counters])
    e["memory"] = [1,16384,j["mapped_bytes"].copy(),True,rows]
    restamp(e,j)
    return e


def records(root,count=8,change=None):
    root.mkdir(mode=0o700)
    put(root/"plan.json",PLAN)
    previous = PIN
    for i in range(count):
        mark = T["marker"](PIN,previous,i)
        put(root/f"{i:02}.started",mark)
        e = event(i,previous)
        if change:
            change(i,e)
            restamp(e,JOBS[i])
        receipt = dict(marker=mark,event=e)
        put(root/f"{i:02}.json",receipt)
        previous = digest(enc(receipt))
    return previous


class Budget(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(F["mapped"](BUILD["shard_bytes"]),[4000006144,4300013568])
        self.assertEqual(PLAN["timing_eligible"],False)
        self.assertEqual(PLAN["peak_below"],12*GiB)
        self.assertEqual([j["archive"] for j in JOBS],T["JOBS"])
        for original,new in zip(fixture["JOBS"],JOBS):
            for key in set(original)-{"binary"}:
                self.assertEqual(new[key],original[key])
        for x in ([1],[True,10],[10,8589869057],[1.0,4000]):
            self.assertRaises(ValueError,F["mapped"],x)
        for k in ("stage","inputs","sources"):
            self.assertRaises(ValueError,F["registration"],dict(BUILD,**{k:"a"*64}))

    def test_clock_and_non_additivity(self):
        for i in (0,1,4,5):
            row,_ = F["validate"](event(i),JOBS[i],PIN,0)
            memory = row["memory"]
            self.assertEqual(memory["observation_ns"],140)
            self.assertEqual(memory["peak_process_observation_bytes"],10*GiB)
            self.assertEqual(memory["max_metal_counter_bytes"],17*GiB)
            self.assertEqual(memory["intervals"]["multirow"]["mlx_above_endpoints"],2*GiB)
            self.assertEqual(memory["intervals"]["generation"]["mlx_above_endpoints"],0)
            self.assertEqual(memory["observed_prefill_mlx_above_ready_bytes"],2*GiB)
            self.assertEqual(memory["prefill_mlx_residual_if_all_kv_charged"],2*GiB-JOBS[i]["allocated"])
            self.assertIsNone(memory["disjoint_scratch_bound_bytes"])
            self.assertEqual(memory["outer_launch_and_reap_residual_ns"]+memory["native_entry_through_scope_ns"],80*10**9)
            self.assertTrue(memory["under_process_cutoff"])
            self.assertEqual(row["matched_ids"],64)
            self.assertFalse(row["issues"])

    def test_bad_memory(self):
        for mutate in (
                lambda a:a.pop(),lambda a:a[0].__setitem__(0,"changed"),
                lambda a:a[8].__setitem__(1,0),lambda a:a[2].__setitem__(2,5000),
                lambda a:a[7][3].__setitem__(13,0),lambda a:a[9][3].__setitem__(15,239),
                lambda a:a[5][3].__setitem__(9,False),lambda a:a[3][3].__setitem__(11,5),
                lambda a:a[4][3].__setitem__(12,0),lambda a:a[6][3].__setitem__(11,4*GiB),
                lambda a:a[11][3].__setitem__(14,8192+64),lambda a:a[10][3].__setitem__(1,42),
                lambda a:a[6][3].__setitem__(3,GiB),lambda a:a[9][3].__setitem__(10,0),
                lambda a:a[11].__setitem__(1,a[10][2]+1),
                lambda a:a[13].__setitem__(2,81*10**9)):
            e = event(1)
            mutate(e["memory"][4])
            restamp(e,JOBS[1])
            self.assertRaises(ValueError,F["validate"],e,JOBS[1],PIN,0)
        e = event(1)
        e["memory"][2].reverse()
        restamp(e,JOBS[1])
        self.assertRaises(ValueError,F["validate"],e,JOBS[1],PIN,0)

    def test_wire_identity(self):
        e = event(1)
        raw = restamp(e,JOBS[1])
        self.assertEqual(F["wire"](raw,JOBS[1]),(e["state"],e["memory"]))
        for bad in (raw+raw,raw[:-1],raw+b"\n",raw.replace(b"1092",b"1093",1),
                    F["state_bytes"](e,JOBS[1]),raw.replace(b"LAUNCH_FOOTPRINT ",b"X ")):
            self.assertRaises(ValueError,F["wire"],bad,JOBS[1])
        e["memory"][3] = False
        self.assertRaises(ValueError,F["validate"],e,JOBS[1],PIN,0)
        restamp(e,JOBS[1])
        row,_ = F["validate"](e,JOBS[1],PIN,0)
        self.assertFalse(row["memory"]["native_owner_gone_at_scope_exit"])

    def test_prior_sampler(self):
        for change in (dict(swapouts=1),dict(wall_s=81.),dict(attempted=100),dict(binary_sha256="5"*64)):
            e = event(1)
            e["process"].update(change)
            self.assertRaises(ValueError,F["validate"],e,JOBS[1],PIN,0)
        self.assertIs(F["launch"].__globals__["guarded"],T["guarded"])
        self.assertIs(F["launch"].__globals__["reg"]["inspect"],F["attest"])

    def test_inert_capture(self):
        i=1
        j=JOBS[i]
        e=event(i)
        response = dict(engine="oscilla-cpp-metal",prefill="mlx",prompt_ids=[0]*j["n"],kv_bits=4,
                        kv_allocated_bytes=j["allocated"],token_ids=e["token_ids"],reused_tokens=0,text="",
                        ttft_s=e["ttft_s"],first_text_s=e["first_text_s"],decode_tps=e["decode_tps"],
                        phys_footprint_peak_bytes=e["footprint"],resident_bytes=e["resident"])
        with TemporaryDirectory(dir=HERE) as d:
            def measure(tmp,cli,env,base,j,previous,state):
                self.assertEqual(env["OS_LAUNCH_FOOTPRINT"],"1")
                self.assertEqual(env["OS_TIMED_STATE"],"1")
                for k,v in j["settings"].items():
                    self.assertEqual(env[k],v)
                (tmp/"stderr").write_bytes(restamp(e,j))
                (tmp/"stdout").write_bytes(enc(response))
                return e["process"],e["peak_rss"],100,200
            with patch.dict(T,measure=measure), patch.dict(T["lib"]["work"],tokenizer=lambda x:None), \
                 patch.dict(T["capture"].__globals__,stimulus=lambda t,j:response["prompt_ids"]), \
                 patch.dict(T["A"],before_launch=lambda _:e["before"],guard=lambda *a:None), \
                 patch.dict(T["long"],score=lambda *a:e), patch("subprocess.Popen",side_effect=AssertionError):
                receipt,begin,end = F["capture"](Path(d),Path("inert"),Path("unused"),j,PIN,{},0)
                self.assertEqual((begin,end),(100,200))
                self.assertEqual(receipt["stderr_sha256"],e["stderr_sha256"])
                self.assertEqual(receipt["memory"],e["memory"])


class Replay(unittest.TestCase):
    def test_seal_and_prior_link(self):
        with TemporaryDirectory(dir=HERE) as d:
            root,old,new = (Path(d)/x for x in ("live","timed","sealed"))
            records(root)
            doc = F["seal"](root,PIN,new)
            self.assertTrue(doc["complete"])
            self.assertEqual(len(doc["matched_pairs"]),4)
            self.assertTrue(all(not any(p["current_minus_original_bytes"].values()) for p in doc["matched_pairs"]))
            self.assertFalse(doc["adaptive_authority"] or doc["timing_eligible"] or doc["release_qualified"])
            self.assertEqual([x["correct_positions"] for x in doc["rows"]],[8,8,7,7,0,0,4,4])
            fixture["records"](old)
            prior = T["review"](old,fixture["PIN"])[2]
            args = [new,PIN,doc["evidence"],old,fixture["PIN"],prior["evidence"]]
            result = F["link"](*args)
            self.assertEqual(result["linked_timed_state"]["matched_ids"],512)
            for index in (1,2,4,5):
                bad = args.copy()
                bad[index]="e"*64
                self.assertRaises(ValueError,F["link"],*bad)
            def change(i,e):
                if i in (2,3):
                    e["state"]["active_sha256"]="d"*64
            other=Path(d)/"other"
            records(other,change=change)
            changed=F["review"](other,PIN)[2]
            self.assertTrue(changed["complete"])
            self.assertRaisesRegex(ValueError,"different prior state",F["link"],
                                   other,PIN,changed["evidence"],*args[3:])

    def test_launch_cleanup_and_no_retry(self):
        with TemporaryDirectory(dir=HERE) as d:
            root=Path(d)/"trial"
            records(root,0)
            args=SimpleNamespace(folder=root,pin=PIN,index=0,pbench=None,slot=Path(d))
            paths=[]
            def fail(tmp,*rest):
                paths.append(tmp)
                (tmp/"volatile").write_text("inert")
                raise ValueError("timeout")
            fake_reg=dict(T["reg"],inspect=lambda m,c:T["reg"]["registration"](JOBS[0]["binary"]))
            fake_S=dict(S,inventory=lambda *a:BUILD)
            ns=dict(guarded=lambda x:0,reg=fake_reg,S=fake_S,capture=fail)
            env={k:"1" for k in T["GUARD"]}
            with patch.dict(os.environ,**env,OSCILLA_MODEL_DIR=d),patch.dict(F["launch"].__globals__,ns), \
                 patch.dict(T["A"],guard=lambda *a:None),patch.dict(T["driver"],platform=lambda:T["classic"]["HOST"]), \
                 patch("subprocess.Popen",side_effect=AssertionError("unexpected child")):
                doc=F["launch"](args)
                self.assertEqual(doc["failure"]["phase"],"timeout")
                self.assertEqual(len(paths),1)
                self.assertFalse(paths[0].exists())
                self.assertRaises(ValueError,F["launch"],args)
                self.assertEqual(len(paths),1)

    def test_stop_and_denominators(self):
        with TemporaryDirectory(dir=HERE) as d:
            root=Path(d)/"campaign"
            def pressure(i,e):
                if i==1:
                    e["memory"][4][-1][3][3]=12*GiB
            records(root,2,pressure)
            failed=F["review"](root,PIN)[2]
            self.assertEqual(failed["verified"],1)
            self.assertEqual(failed["matched_pairs"],[])
            self.assertEqual(failed["failure"]["issues"],["native_memory_peak"])
            with patch("subprocess.Popen",side_effect=AssertionError):
                self.assertRaises(ValueError,F["launch"],SimpleNamespace(folder=root,pin=PIN,index=2))
            root=Path(d)/"second"
            previous=records(root,4)
            mark=T["marker"](PIN,previous,4)
            put(root/"04.started",mark)
            self.assertRaises(ValueError,F["review"],root,PIN,True)
            put(root/"04.json",dict(marker=mark,failure=dict(phase="timeout",exit_code=None,
                sample_count=20,peak_bytes=GiB)))
            self.assertEqual(F["review"](root,PIN)[2]["failure"]["phase"],"timeout")


class Sources(unittest.TestCase):
    def test_template(self):
        src=S["read"](HERE/"Footprint.swift.in",S["TEMPLATE"]).decode()
        for required in ("OS_LAUNCH_FOOTPRINT","Memory.peakMemory = 0","mincore(",".overlaps(","owner === native"):
            self.assertIn(required,src)
        for banned in ("eval(",".synchronize(","clearCache(","osc_generate(",".item(",".asData("):
            self.assertNotIn(banned,src)
        self.assertRaises(ValueError,S["transform"],"Command.swift",b"// unexpected")

    def test_actual_pinned_sources(self):
        if not PB:
            self.skipTest("Pass --sources to check private parent")
        prior_files,prior_scripts=S["T"]["sources"](PB)
        changed,scripts=S["sources"](PB)
        self.assertEqual(prior_scripts,scripts)
        self.assertEqual(digest(enc(S["hashes"](changed))),S["SOURCE_PIN"])
        for name,raw in prior_files.items():
            proposed=changed[name].decode()
            restored="".join(x for x in proposed.splitlines(keepends=True) if S["HOOK"] not in x)
            if name.endswith("Command.swift"):
                restored=restored.replace("do {\n            try await run()\n        }","do { try await run() }")
            self.assertEqual(restored.encode(),raw)
        for arm in S["NAMES"].values():
            folder="source"+arm+"/"
            for filename,count in (("PromptReader.swift",7),("Oscilla.swift",3),("TimedState.swift",0)):
                self.assertEqual(changed[folder+filename].count(S["HOOK"].encode()),count)
            self.assertEqual(changed[folder+"TimedState.swift"],prior_files[folder+"TimedState.swift"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--sources",type=Path)
    a,extra=p.parse_known_args()
    PB = a.sources.resolve() if a.sources else None
    unittest.main(argv=["test_footprint",*extra])
