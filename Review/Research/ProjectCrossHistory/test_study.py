"""Portable synthetic receipts and pinned order-01 anchors. No process launches."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
s=runpy.run_path(str(HERE/"study.py"))
src=s["src"]
refs,ids,plan,report,after=s["published"]()
encode,digest=s["encode"],s["digest"]
pins={"k32":"1"*64}
G=1<<30
TOKENIZER=STAGE=None


def fixture():
    parent=SimpleNamespace(tok=SimpleNamespace(decode=lambda *a,**k:""),
        replay=lambda *a:report,old=plan,anchors={"k32":ids["original"]},
        data={(32704,q):(q.encode(),) for q in ids})
    with patch.dict(s["L"],Study=lambda _:parent),patch.dict(
            s["Study"].__init__.__globals__,digest=lambda raw:src["PROMPTS"][raw.decode()]
            if raw in (b"original",b"exchange",b"sham") else digest(raw)):
        return s["Study"](None)


def sample(t,peak):
    def group(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*G)
    return dict(seconds=t,rows={"TOTAL":group(peak-G),"mapped file":group(G)})


def record(j,prev,choice=None,change=None):
    i,k=j["index"],j["supplied_count"]
    x=ids[j["question"]][:k+1]
    if choice is not None:
        x[k]=choice
    if change is not None:
        x[change]+=1
    row=dict(kind="conditional_next_id",proposals=x,supplied_count=k,text=None,prompt_ids=None,
             duration_ns=1500000000,kv_group_size={"key":32,"value":64},
             kv_allocated_bytes=33792*48640,phys_footprint_peak_bytes=9*G,resident_bytes=130000000)
    raw=encode(row)
    info=s["receipt"](j)
    t=dict(index=i,command=j["command"],binary_sha256=pins["k32"],previous_sha256=prev,
           checkpoint_sha256=s["lib"]["assets"]["checkpoint_sha256"],preflight_swapouts=0,
           power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=3.1,wall_s=3.1,
           attempted=3,exit_poll=False,missed=[],samples=[sample(q,10*G) for q in (1,2,3)],
           result_sha256=digest(raw),sampled_peak_bytes=10*G,spawn_ns=after+(i+1)*4*10**9,
           route=info,stderr_sha256=digest(s["PREFIX"]+encode(info)),exit_code=0,
           before=dict(cpu_idle_pct=[45,68],gpu_busy_pct=15))
    return raw,t


class CrossTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.d=Path(temp.name)
        self.r=fixture()

    def save(self,name,count=7,choices=None,change_at=None,torn=False):
        path=self.d/name
        path.mkdir()
        raw=encode(self.r.plan(pins))
        pin=prev=digest(raw)
        (path/"plan.json").write_bytes(raw)
        for i,j in enumerate(self.r.jobs[:count]):
            (path/f"{i:02}.attempt.json").write_bytes(encode(dict(index=i,plan=pin,previous=prev)))
            if torn and i+1==count:
                break
            raw,t=record(j,prev,(choices or {}).get(i),(change_at or {}).get(i))
            (path/f"{i:02}.result.json").write_bytes(raw)
            (path/f"{i:02}.trace.json").write_bytes(encode(t))
            prev=digest(encode(t))
        return path,pin

    def test_explicit_history_digests(self):
        self.assertEqual([j["check_ids"] for j in self.r.jobs],[49,43,49,8,8,8,8])
        for j in self.r.jobs:
            self.assertIn(j["history_sha256"],src["ALLOWED"][j["prompt_file_sha256"]])
            self.assertEqual(s["receipt"](j)["cursors"][-1],32704+j["supplied_count"])
        self.assertEqual(sum(map(len,src["ALLOWED"].values())),7)
        for tag,k in (("original",48),("exchange",48),("sham",42),("sham",41)):
            wrong=deepcopy(ids)
            wrong[tag][k]+=1
            with self.assertRaises(ValueError):
                s["schedule"](wrong)

    def test_three_patterns_and_seal(self):
        for label,moves in (("question",{}),("supplied_history",{3:22,4:17,5:151645,6:220}),
                            ("unresolved",{4:17,5:151643,6:99})):
            root,pin=self.save(label,choices=moves)
            out=self.d/(label+"-copy")
            result=self.r.seal(root,pin,out)
            self.assertTrue(result["complete"] and result["conditional_only"])
            self.assertFalse(result["release_qualified"] or result["eligible_for_unseen"])
            self.assertEqual([x["pattern"] for x in result["contrasts"].values()],[label]*2)
            self.assertEqual(self.r.replay(out,pin,False,result["evidence_sha256"]),result)
            with self.assertRaises(ValueError):
                self.r.replay(out,pin,False,"0"*64)

    def test_full_trajectory_and_first_differing_input(self):
        for i,j in enumerate(self.r.jobs):
            for k in {0,j["check_ids"]-1}:
                raw,t=record(j,"p",change=k)
                r,_=self.r.observation(raw,t,j,"p",after,pins)
                self.assertEqual(r["failures"],["unassisted_prefix_drift"])
            if i>=3:
                raw,t=record(j,"p",change=8)
                r,_=self.r.observation(raw,t,j,"p",after,pins)
                self.assertEqual(r["failures"],[])
                self.assertEqual(r["first_change_from_unassisted"],8)

    def test_fail_stop(self):
        root,pin=self.save("held",count=1,change_at={0:48})
        fail=self.r.seal(root,pin,self.d/"failed",True)
        self.assertTrue(fail["failures"])
        self.assertFalse(fail["contrasts"])
        with self.assertRaises(ValueError):
            self.r.replay(*self.save("past",count=4,change_at={2:48}),partial=True)
        with self.assertRaises(ValueError):
            self.r.seal(*self.save("premature",count=3),self.d/"partial",True)
        root,pin=self.save("interrupted",count=4,torn=True)
        self.assertEqual(self.r.replay(root,pin,True)["failures"][0]["index"],3)
        (root/"04.attempt.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.r.replay(root,pin,True)

    def test_observation_drift(self):
        j=self.r.jobs[4]
        for key,value in (("mode","matched"),("profile","g64"),("prompt_sha256",src["PROMPTS"]["original"]),
                          ("teacher_sha256","0"*64),("echo_sha256","1"*64),("reused",1),
                          ("native_calls",41),("cursors",list(range(32704,32746)))):
            raw,t=record(j,"p")
            t["route"][key]=value
            t["stderr_sha256"]=digest(s["PREFIX"]+encode(t["route"]))
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.r.observation(raw,t,j,"p",after,pins)
        for key,value in (("swapouts",1),("power_start","Battery Power"),("wall_s",5),
                          ("before",dict(cpu_idle_pct=[95,94],gpu_busy_pct=16)),
                          ("missed",[1.2]),("spawn_ns",after),("exit_code",1)):
            raw,t=record(j,"p")
            t[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.r.observation(raw,t,j,"p",after,pins)
        raw,t=record(j,"p")
        t.update(samples=[sample(q,12*G) for q in (1,2,3)],sampled_peak_bytes=12*G)
        self.assertIn("sampled_memory_limit",self.r.observation(raw,t,j,"p",after,pins)[0]["failures"])

    def test_only_49_matched_choices_overlap(self):
        cross=self.r.replay(*self.save("own"))
        matched=dict(conditional_only=True,complete=True,partial=False,release_qualified=False,
            processes=8,attempts=8,failures=[],rows=[dict(failures=[]) for _ in range(8)],
            prior=dict(plan=s["L"]["OLD"],evidence=s["L"]["EVIDENCE"],rows_bound=18,rows_replayed=18))
        row=matched["rows"][3]
        row.update(index=3,case="archive_logbook",arm="k32",prior_index=12,prior_first_error=48,
                   supplied_count=55,prompt_sha256=src["PROMPTS"]["original"],
                   history_sha256=s["M"]["src"]["HISTORY"]["archive_logbook"],
                   proposals=ids["original"][:49]+[100]*7)
        self.assertEqual(s["agreement"](cross,matched)["equal_proposals"],49)
        row["proposals"][48]=220
        with self.assertRaises(ValueError):
            s["agreement"](cross,matched)

    def test_exclusive_driver_and_supplied_prefix(self):
        root,pin=self.save("driver",count=0)
        calls=[]
        def fake(c,study,model,cli,j,binary,prev,folder,state):
            i=j["index"]
            self.assertTrue((root/f"{i:02}.attempt.json").is_file())
            raw=(folder/"teacher.json").read_bytes()
            self.assertEqual(raw,encode(ids[j["donor"]][:j["supplied_count"]]))
            self.assertEqual(digest(raw),j["history_sha256"])
            self.assertEqual(c["stderr"](b"CROSSED "+encode(s["receipt"](j)),j),s["receipt"](j))
            calls.append(i)
            return record(j,prev,change=7 if i==3 else None)
        config=dict(s["lib"],driver=dict(platform=lambda:s["lib"]["classic"]["HOST"]))
        temp=lambda **kw:TemporaryDirectory(dir=self.d,**kw)
        offline=dict(lib=config,device=dict(capture=fake),TemporaryDirectory=temp,builds=lambda *_:pins,
                     os=SimpleNamespace(getenv=lambda _:"1"),
                     shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=20*G)))
        def attempt(i):
            s["run"](self.r,root,pin,i,{"k32":self.d/"fake"},self.d)
        with patch.dict(s["run"].__globals__,**offline),redirect_stdout(StringIO()):
            with self.assertRaises(ValueError):
                attempt(3)
            for i in range(3):
                attempt(i)
            with self.assertRaises(SystemExit):
                attempt(3)
            for i in (3,4):
                with self.assertRaises(ValueError):
                    attempt(i)
            self.assertEqual(calls,[0,1,2,3])

    def test_optional_parent_replay(self):
        if not TOKENIZER:
            self.skipTest("pass --tokenizer to exercise the frozen public replay")
        self.assertEqual(s["Study"](TOKENIZER).plan(pins),self.r.plan(pins))

    def test_optional_stage(self):
        if not STAGE:
            self.skipTest("pass --stage for an in-memory render using local stock blobs")
        files,raw=src["render"]()
        self.assertEqual(digest(raw),s["STAGE"])
        cli=files[src["CLI"]].decode()
        self.assertIn("?.contains(teacherSHA) == true",cli)
        self.assertIn("CROSSED ",cli)
        self.assertNotIn("--matched-history",cli)
        self.assertIn(b"supplied.count == 42 || supplied.count == 48",files[src["READER"]])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--stage",action="store_true")
    parser.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    STAGE,TOKENIZER=args.stage,args.tokenizer
    unittest.main(argv=["test_study","-v"])
