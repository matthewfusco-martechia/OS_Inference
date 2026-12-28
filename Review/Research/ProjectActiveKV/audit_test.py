"""Exercise the sealed-screen replay with fabricated IDs, process samples and plane digests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy
import unittest

A = runpy.run_path(str(Path(__file__).with_name("audit.py")))
lib,g,s,kv = (A[k] for k in ("lib","g","s","kv"))
encode,digest = A["encode"],A["digest"]
GIB = 1<<30


class Toy:
    def decode(self,ids,skip_special_tokens=True):
        return "x"*len(ids)


def predictions(group):
    return [23 if group==64 else 24]*8 + [151645] + [26]*55


def prompt(n):
    return encode([41]*n)


def inputs(_):
    return {(n,"baseline"):(prompt(n),dict(session="owner"),None,None) for n in kv["PITCH"]}


def parent():
    jobs = [dict(index=i,group=64,n=n,name=name,prompt_file_sha256=digest(prompt(n)),
                 command=["probe",name+".ids.json","--kv-bits","4","--max-tokens","64"],
                 control=dict(ids_sha256=lib["quality"]["stamp"](predictions(64))))
            for i,(n,name) in enumerate(s["ORDER"])]
    return dict(schema=1,runner=s["G32"],checkpoint=kv["CHECKPOINT"],jobs=jobs,
                registered_cli={"64":"a"*64,"32":"b"*64},objects=[digest(k.encode()) for k in g["OBJECTS"]])


def sample(t,peak):
    def col(size):
        return dict(dirty_bytes=size,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=size,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":col(peak-GIB),"mapped file":col(GIB)})


def proof(group,n,change):
    h=digest(prompt(n))
    def stage(rows):
        planes = [digest(f"{group}/{rows}/{i}".encode()) for i in range(240)]
        if change=="different_plane" and rows>n:
            planes[-1]="f"*64
        return kv["mark"](group,h,n,rows,planes)
    begin,end=stage(n),stage(n+63)
    record=dict(schema=1,profile=group,**s["WIDTHS"][group],pitch=kv["PITCH"][n],
                checkpoint=kv["CHECKPOINT"],prompt_sha256=h,prefill=begin,
                prefix_after_decode=begin["sha256"],final=end)
    if change=="prefix":
        record["prefix_after_decode"]=end["sha256"]
    if change=="swapped":
        record["key"],record["value"]=record["value"],record["key"]
    if change=="forged":
        record["final"]["planes"][0]="e"*64
    return record


def fixture(folder,plan,*,fresh=False,count=4,mutations=None):
    folder.mkdir()
    raw=encode(plan)
    pin=prev=digest(raw)
    (folder/"plan.json").write_bytes(raw)
    for i,j in enumerate(plan["jobs"][:count]):
        n,group=j["n"],j["group"]
        change=(mutations or {}).get(i)
        ids=predictions(group)
        if change=="ids":
            ids[-1]+=1
        row=dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,kv_group_size=s["WIDTHS"].get(group,64),
                 kv_allocated_bytes=j["allocated"],dense_prefill=False,split_prefill=False,grouped_prefill=False,
                 prefill_step=2048,reused_tokens=int(change=="reuse"),split_projections=0,overlapped_attention=0,
                 prompt_ids=json.loads(prompt(n)),token_ids=ids,text=Toy().decode(ids),
                 ttft_s=1,first_text_s=1.01,decode_tps=63,phys_footprint_peak_bytes=GIB,resident_bytes=GIB)
        if change=="input":
            row["prompt_ids"][-1]+=1
        if fresh:
            row.update(native_active_rows=n+63+int(change=="cursor"),active_kv=proof(group,n,change))
        raw=g["swift"](row)+b"\n"
        peak=(12 if change=="breach" else 11)*GIB
        stamp=(1+i+int(fresh)*10)*4*10**9 if change!="overlap" else 1
        trace=dict(index=i,command=j["command"],binary_sha256=plan["registered_cli"][str(group)],
                   previous_sha256=prev,checkpoint_sha256=plan["checkpoint"],preflight_swapouts=0,
                   power_start="AC Power",power_end="AC Power",swapouts=int(change=="swap"),
                   elapsed_s=3.1,wall_s=3.1,attempted=3,samples=[sample(t,peak) for t in (1,2,3)],
                   missed=[],exit_poll=False,result_sha256=digest(raw),sampled_peak_bytes=peak,spawn_ns=stamp)
        (folder/f"{i:02}.attempt.json").write_bytes(encode(dict(plan=pin,index=i,previous=prev)))
        (folder/f"{i:02}.result.json").write_bytes(g["substitute"](raw,row,g["EMPTY"]))
        (folder/f"{i:02}.trace.json").write_bytes(encode(trace))
        prev=digest(encode(trace))
    return folder,pin,digest(encode({p.name:digest(p.read_bytes()) for p in folder.iterdir()}))


class Audit(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp=Path(tmp.name)
        self.parent=parent()
        raw=encode(self.parent)
        (self.tmp/"plan.json").write_bytes(raw)
        for obj,kwargs in [(A["Prior"].__init__.__globals__,dict(inputs=inputs)),
                           (lib["work"],dict(tokenizer=lambda _:Toy())),
                           (s,dict(EVIDENCE=self.tmp,PARENT=digest(raw))),
                           (s["Screen"].plan.__globals__,dict(PARENT=digest(raw)))]:
            mock=patch.dict(obj,kwargs)
            mock.start()
            self.addCleanup(mock.stop)

    def original(self,group="k32"):
        # The plan under audit must agree exactly with the unmodified prior runner.
        orig=s["Screen"].__new__(s["Screen"])
        orig.lib,orig.profile,orig.groups,orig.parent=lib,group,(64,group),self.parent
        orig.data={(n,name):(prompt(n),None,predictions(64),None) for n,name in s["ORDER"]}
        plan=orig.plan({64:"a"*64,group:"c"*64},self.parent["objects"])
        self.assertEqual(plan,A["prior_plan"](self.parent,group,"c"*64))
        return plan

    def study(self,group="k32",count=4):
        previous=fixture(self.tmp/group,self.original(group),count=count)
        return A["Study"](None,previous)

    def test_prior_and_both_profiles(self):
        for group in ("k32","v32"):
            study=self.study(group,count=6)
            plan=study.plan("d"*64)
            self.assertEqual([j["prior"]["index"] for j in plan["jobs"]],[1,3,3,1])
            folder,pin,evidence=fixture(self.tmp/("audit_"+group),plan,fresh=True)
            report=study.replay(folder,pin,evidence=evidence)
            self.assertTrue(report["same_profile_repeatable"])
            self.assertFalse(report["release_qualified"])
            self.assertEqual(report["prior"]["rows_bound"],6)
            self.assertEqual([(r["length"],r["repeat"]) for r in report["rows"]],
                             [(8192,False),(32704,False),(32704,True),(8192,True)])
            self.assertFalse(study.replay(folder,pin,partial=True)["same_profile_repeatable"])
            with self.assertRaises(ValueError):
                study.replay(folder,pin,evidence="9"*64)

    def test_source_binding(self):
        plan=self.original()
        folder,pin,receipt=fixture(self.tmp/"old",plan)
        for bad in [(folder,"9"*64,receipt),(folder,pin,"9"*64),
                    fixture(self.tmp/"short",plan,count=3),
                    fixture(self.tmp/"wrong",dict(plan,profile="v32",registered_cli=dict(plan["registered_cli"],v32="c"*64))),
                    fixture(self.tmp/"changed",dict(plan,groups=s["WIDTHS"]["v32"]))]:
            with self.assertRaises(ValueError):
                A["Study"](None,bad)
        for i,change in enumerate(("ids","input","reuse","swap","breach")):
            bad=fixture(self.tmp/change,plan,mutations={i%4:change})
            with self.assertRaises(ValueError):
                A["Study"](None,bad)

    def test_trial_corruptions(self):
        study=self.study()
        plan=study.plan("d"*64)
        for change in ("forged","swapped","cursor","prefix","input","overlap","swap","reuse"):
            folder,pin,_=fixture(self.tmp/change,plan,fresh=True,count=1,mutations={0:change})
            with self.subTest(change=change),self.assertRaises(ValueError):
                study.replay(folder,pin,partial=True)
        folder,pin,_=fixture(self.tmp/"short",plan,fresh=True,count=3)
        with self.assertRaises(ValueError):
            study.replay(folder,pin)
        self.assertFalse(study.replay(folder,pin,partial=True)["same_profile_repeatable"])
        bad=dict(plan,screen=dict(plan["screen"],executable="9"*64))
        folder,pin,_=fixture(self.tmp/"bad",bad,fresh=True)
        with self.assertRaises(ValueError):
            study.replay(folder,pin)

    def test_identity_and_repeat(self):
        study=self.study("v32")
        folder,pin,stamp=fixture(self.tmp/"negative",study.plan("d"*64),fresh=True,
                                 mutations={0:"ids",1:"breach",2:"different_plane"})
        out=study.replay(folder,pin,evidence=stamp)
        self.assertFalse(out["same_profile_repeatable"])
        self.assertEqual(out["rows"][0]["first_changed_id"],63)
        self.assertEqual([f["reasons"][0] for f in out["failures"]],
                         ["prior_prediction_mismatch","sampled_peak_at_or_above_12_gib",
                          "final changed at layer 39 plane VB"])


if __name__=="__main__":
    unittest.main()
