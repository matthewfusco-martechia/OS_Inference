"""Synthetic joins on already-public status-checked control traces."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import unittest

HERE=Path(__file__).resolve().parent
Q=runpy.run_path(str(HERE/"review.py"))
D,A,B=Q["D"],Q["A"],Q["B"]
V=HERE.parent/"ProjectTurnCommitTrial/test_trial.py"
A["read"](V,"ab5b602f626dc5d6a85ba6ff86c74876a1b08b696df9c3bfd65fd4e792a8f9c6")
F=runpy.run_path(str(V))
NS=10**9
DOC=dict(proposal=Q["proposal"](),build={"binary":"f"*64})
ORIGIN=F["boundary"](0)
SEALED=list(map(json.loads,B["checked"](B["PUBLISHED"]/"data/rows.jsonl",B["SEAL"]).splitlines()))
SOURCE=False


def event(job,previous):
    """Simulate moving one family's calls. This is never a measured new arm."""
    row=F["event"](job,previous)
    enabled=job["ready"]
    first=deepcopy(SEALED[0]["result"])
    second=deepcopy(SEALED[2 if enabled else 0]["result"]["warm"])
    second["memory"]=deepcopy(SEALED[0]["result"]["warm"]["memory"])
    first["warm"]=second
    r=deepcopy(SEALED[0]["trace"])
    warm=deepcopy(SEALED[2 if enabled else 0]["trace"])
    sep=r["between_ns"] + (500_000_000 if job["audit"] else 0)
    r.update(between_ns=sep,commands=warm["commands"],calibration_ns=[250,1200])
    offer=round(first["first_text_s"]*NS)+1000
    lo=offer+1000 if enabled else 0
    hi=lo+170_000_000 if enabled else 0
    first_calls=[v for v in r["calls"] if v[0]!=2]
    second_calls=[v for v in warm["calls"] if v[0]==2]
    if enabled:
        # The four final calls belong to NAX32, including the nested source API.
        old=r["calls"][-4:]
        shift=lo+100-old[0][3]
        first_calls += [[1,op,h,a+shift,b+shift] for _,op,h,a,b in old]
        second_calls=second_calls[:-4]
        r["requests"][1][3]=1
    r["calls"]=first_calls+second_calls
    for i,t in enumerate([first,second]):
        native=t["phase"]["elapsed_ns"]["native_return"]
        t["phys_footprint_peak_bytes"]=6<<30
        w=t["window"]=row["result"]["warm"]["window"] if i else row["result"]["window"]
        w.update(api_return_ns=native+30000,stop_ns=native-20_000_000,start_offset_ns=sep if i else 0)
    w.update(post_begin_ns=w["api_return_ns"]+20000,post_end_ns=w["api_return_ns"]+450_000_000)
    w["post_mono_ns"]=w["entry_mono_ns"]+sep+w["post_end_ns"]
    r["stop_ns"]=w["post_end_ns"]+20000
    second["phase"]["metal"]=r
    second["phase"]["ready"]=dict(enabled=enabled,offer_ns=offer,begin_ns=lo,end_ns=hi,
            startup_ns=200_000_000,join_begin_ns=sep+100,joined_ns=sep+1000,until_ns=sep+r["stop_ns"]-100,
            cpu_ns=[0,500,1000,2000,2500,3000],jobs=int(enabled),stray=0,
            hits=81 if enabled else 80,calls=81,same=81 if enabled else 0)
    row["result"]=first
    return row


def records():
    rows=[]
    for job in Q["JOBS"]:
        previous=A["sha"](A["enc"](rows[-1] if rows else ORIGIN))
        rows.append(event(job,previous))
    return rows


def first_pair(mutator):
    rows=records()
    r=rows[1]
    q=r["result"]["warm"]
    phase=q["phase"]
    mutator(r,q,phase["metal"],phase["ready"])
    return Q["event"](r,Q["JOBS"][1],DOC,ORIGIN,A["sha"](A["enc"](rows[0])),
                      rows[0]["end"]["monotonic_ns"],[F["ROOTS"],[151645,151645]])


class Check(unittest.TestCase):
    def test_parent(self):
        z=D["context"]()
        self.assertIsNone(z["original_threshold_crossed"])
        self.assertFalse(z["priming_eligible"])
        self.assertEqual([(t["direct_nax32_ns"],t["after_visible_native_ns"]) for t in z["diagnostics"]],
                         [(169264208,295105667),(303541,286083917)])
        self.assertEqual(D["options"](True,False)["OS_TURN_WINDOW"],"0")
        self.assertRaises(ValueError,D["options"],1,0)

    def test_complete(self):
        rows=records()
        result=Q["evaluate"](rows,DOC,ORIGIN)
        self.assertTrue(result["covered_signal"])
        self.assertFalse(result["release"] or result["fresh_credit"] or result["original_pass"])
        self.assertIsNone(result["causal_gain_ns"])
        self.assertEqual([p["signal_bound_ns"] for p in result["pairs"]],[169264208]*2)
        self.assertEqual([p["stock"] for p in result["pairs"]],[0,3])
        self.assertEqual([x["incomplete_gpu"] for x in result["attempts"][:4]],[10,19,19,10])
        self.assertRaises(ValueError,Q["evaluate"],rows[:-1],DOC,ORIGIN)
        self.assertRaises(ValueError,Q["evaluate"],rows,dict(DOC,proposal={}),ORIGIN)
        rows[-1]["result"]["warm"]["window"]["post_roots"][0]="e"*64
        self.assertRaises(ValueError,Q["evaluate"],rows,DOC,ORIGIN)

    def test_reject(self):
        for case in [
            lambda r,w,g,p:p.update(begin_ns=p["offer_ns"]-1),
            lambda r,w,g,p:p.update(joined_ns=p["join_begin_ns"]+5000),
            lambda r,w,g,p:p.update(end_ns=p["offer_ns"]+2*NS+1),
            lambda r,w,g,p:p.update(same=80),
            lambda r,w,g,p:p.update(hits=80),
            lambda r,w,g,p:p.update(stray=1),
            lambda r,w,g,p:p.update(jobs=True),
            lambda r,w,g,p:g["requests"][2].__setitem__(3,82),
            lambda r,w,g,p:g["calls"].append([2,4,3,2000,3000]),
            lambda r,w,g,p:g["commands"][0].__setitem__(0,0),
            lambda r,w,g,p:g["commands"][1].__setitem__(1,99),
            lambda r,w,g,p:w["window"].update(submitted=1),
            lambda r,w,g,p:w["token_ids"].__setitem__(0,42),
            lambda r,w,g,p:w.update(reused_tokens=16387),
            lambda r,w,g,p:r["trace"].update(swapouts=1),
            lambda r,w,g,p:r.update(peak_rss=12<<30),
            lambda r,w,g,p:p.update(cpu_ns=[0,1,2,1,4,5])]:
            with self.subTest(line=case.__code__.co_firstlineno),self.assertRaises(ValueError):
                first_pair(case)

    def test_no_displacement(self):
        a,b=Q["evaluate"](records(),DOC,ORIGIN)["attempts"][:2]
        for change in (dict(worker_direct_ns=0,native_window_direct_ns=0),
                       dict(native_window_direct_ns=Q["GAP"]-1),dict(follow_text_ns=Q["TARGET"]),
                       dict(first_api_ns=a["first_api_ns"]+1),dict(full_stop_ns=a["full_stop_ns"]),
                       dict(process_cpu_ns=a["process_cpu_ns"]+1),dict(idle_ns=a["idle_ns"]+1),
                       dict(sampled_peak_bytes=a["sampled_peak_bytes"]+1)):
            self.assertFalse(Q["compare"](a,dict(b,**change))["pair_signal"])
        self.assertFalse(Q["compare"](dict(a,follow_direct_ns=1000),b)["pair_signal"])

    def test_hooks(self):
        code=D["load"]("ProjectFirstTurnReady/Ready.h").decode()
        self.assertIn("dispatch_group_wait(group, deadline) != 0) _exit(78)",code)
        self.assertEqual(code.count("dispatch_group_async_f("),1)
        self.assertEqual(code.count("p->retain()"),1)
        self.assertEqual(code.count("p->release()"),1)
        build=D["load"]("ProjectFirstTurnReady/Builder.inc").decode()
        self.assertNotIn("get_command_encoder(",build)
        self.assertNotIn("array(",build)

    def test_source(self):
        if not SOURCE:
            self.skipTest("optional public source dry check")
        swift,cpp,manifest=D["sources"]()
        self.assertEqual(manifest["source"],D["STAGE"])
        self.assertFalse(manifest["launch"])
        host=swift["Command.swift"].decode()
        seq=["let start = DispatchTime.now()", "osc_first_join()", "osc_follow_turn(start)",
             "let tokens = try prompt()", "visible = elapsed()", "osc_first_offer("]
        self.assertEqual(sorted(host.index(k) for k in seq),[host.index(k) for k in seq])
        self.assertIn("defer { osc_first_close() }",host)
        self.assertIn("if firstTurn && !Task.isCancelled",host)
        self.assertIn('env["OS_TURN_WINDOW"] == "0"',host)
        self.assertIn('_exit(79)',cpp[D["T"].DEVICE].decode())
        self.assertEqual(cpp[D["QUANT"]].count(D["KEY"].encode()),1)
        self.assertRaises(ValueError,D["cmlx"],dict(cpp,**{D["QUANT"]:b"changed"}))


if __name__=="__main__":
    if "--source" in sys.argv:
        SOURCE=True
        sys.argv.remove("--source")
    unittest.main()
