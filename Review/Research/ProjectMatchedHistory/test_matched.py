"""Synthetic offline controls. Optional pinned K32-02 check, Swift fixture and source rendering."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
m=runpy.run_path(str(HERE/"matched.py"))
encode,digest=m["encode"],m["digest"]
PINS=dict(k32="a"*64,g64="b"*64)
GIB=2**30
SWIFT=STAGE=TOKENIZER=SCREEN=None


def answer(n):
    return [220 if i%7==6 else 15+i%10 for i in range(n)]


def opaque(forced,error):
    anchor=forced+[151645]*(64-len(forced))
    if error is not None:
        anchor[error]=151645 if forced[error]==220 else 912
    return anchor


def fixture():
    old=SimpleNamespace(anchors={},data={},tok=SimpleNamespace(decode=lambda *a,**k:""),
                        binding={},objects={},blocked={"c"*64},after=0)
    def teacher(tok,name,case):
        n=27 if name in ("chat","agent_a") else 55
        return answer(n),list("abcdefgh"[:(n+1)//7])
    for i,(name,arm) in enumerate(m["ORDER"]):
        full,_=teacher(None,name,None)
        old.data[32704,name]=(name.encode(),{},None,None)
        check_count=m["EXPECTED"][name][m["ARMS"].index(arm)]
        bad=check_count-1 if check_count<=len(full) else None
        anchor=opaque(full,bad)
        old.anchors[name,arm]=(anchor,dict(index=10+(i^1),score=dict(ids_sha256=digest(encode(anchor)))))
    with patch.dict(m["base"],Prior=lambda *_:old),patch.dict(m["Study"].__init__.__globals__,teacher=teacher):
        return m["Study"](None,None)


def sample(t,peak):
    def group(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":group(peak-GIB),"mapped file":group(GIB)})


def synthetic(study,j,prev,defect):
    forced=study.teachers[j["name"]][0]
    prior=study.old.anchors[j["name"],j["arm"]][0]
    proposals=prior[:j["check_ids"]]+(forced+[151645])[j["check_ids"]:]
    if defect=="drift":
        proposals[j["check_ids"]-1]=100
    row=dict(kind="conditional_next_id",proposals=proposals,supplied_count=len(forced),text=None,prompt_ids=None,
             duration_ns=1500000000,kv_group_size=m["base"]["WIDTH"][j["arm"]],
             kv_allocated_bytes=j["allocated"],phys_footprint_peak_bytes=9*GIB,resident_bytes=9*GIB)
    if defect=="allocation":
        row["kv_allocated_bytes"]+=1
    if defect=="free":
        row["token_ids"]=row.pop("proposals")
    raw=encode(row)
    assert m["g"]["substitute"](raw,row,m["g"]["EMPTY"])==raw
    peak=(12 if defect=="peak" else 10)*GIB
    info=m["receipt"](j)
    if defect=="cursor":
        info["cursors"][3]+=1
    if defect=="echo":
        info["echo_sha256"]="0"*64
    t=dict(index=j["index"],command=j["command"],binary_sha256=PINS[j["arm"]],previous_sha256=prev,
           checkpoint_sha256=m["lib"]["assets"]["checkpoint_sha256"],preflight_swapouts=0,power_start="AC Power",
           power_end="Battery Power" if defect=="power" else "AC Power",swapouts=int(defect=="swap"),
           elapsed_s=3.1,wall_s=3.1,attempted=3,exit_poll=False,missed=[],samples=[sample(q,peak) for q in (1,2,3)],
           result_sha256=digest(raw),sampled_peak_bytes=peak,spawn_ns=(j["index"]+1)*4*10**9,
           route=info,stderr_sha256=digest(m["PREFIX"]+encode(info)),exit_code=0)
    return raw,t


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir=Path(tmp.name)
        self.study=fixture()

    def save(self,name,count=8):
        root=self.dir/name
        root.mkdir()
        plan=self.study.plan(PINS)
        blob=encode(plan)
        (root/"plan.json").write_bytes(blob)
        prev=pin=digest(blob)
        for i,j in enumerate(plan["jobs"][:count]):
            (root/f"{i:02}.attempt.json").write_bytes(encode(dict(index=i,plan=pin,previous=prev)))
            if name=="abort":
                break
            raw,t=synthetic(self.study,j,prev,name)
            (root/f"{i:02}.result.json").write_bytes(raw)
            (root/f"{i:02}.trace.json").write_bytes(encode(t))
            prev=digest(encode(t))
        return root,pin

    def test_shared_prefix_includes_first_error(self):
        for n in (27,55):
            forced=answer(n)
            labels=list("abcdefgh"[:(n+1)//7])
            for i in range(n+1):
                anchor=opaque(forced,i if i<n else None)
                actual=forced+[151645]
                actual[i]=anchor[i]
                out=m["assess"](actual,anchor,forced,labels)
                self.assertTrue(out["matched_prior"])
                self.assertEqual(out["prior_ids_required"],i+1)
                if i<n:
                    actual[i+1]=101
                    self.assertTrue(m["assess"](actual,anchor,forced,labels)["matched_prior"])
                actual[i]=102
                self.assertFalse(m["assess"](actual,anchor,forced,labels)["matched_prior"])
            anchor=opaque(forced,None)
            self.assertFalse(m["assess"](forced+[151643],anchor,forced,labels)["matched_prior"])
            for stream in (forced,forced+[151645]*2,forced+[True],forced+[151936]):
                with self.assertRaises(ValueError):
                    m["assess"](stream,anchor,forced,labels)
            with self.assertRaises(ValueError):
                m["assess"](forced+[151645],anchor,[220]+forced[1:],labels)

    def test_forced_separator_and_terminal(self):
        supplied=answer(55)
        anchor=opaque(supplied,48)
        result=m["assess"](anchor[:56],anchor,supplied,list("abcdefgh"))
        self.assertEqual(result["premature_stop_indices"],[48])
        self.assertTrue(result["matched_prior"] and result["terminal_stop"])
        self.assertEqual(result["conditional"]["separator"],dict(matches=6,tested=7))
        self.assertEqual(result["conditional"]["digit"],dict(matches=48,tested=48))

    def test_complete_and_seal(self):
        root,pin=self.save("full")
        out=self.study.seal(root,pin,self.dir/"sealed")
        self.assertTrue(out["complete"] and out["conditional_only"])
        self.assertFalse(out["release_qualified"])
        self.assertEqual([r["prior_ids_required"] for r in out["rows"]],[56,5,1,49,5,28,28,1])
        self.assertEqual(len(out["pairs"]),4)
        first=out["pairs"][0]
        self.assertEqual(first["by_role"]["later_digit"]["k32_only"],1)
        self.assertEqual(first["after_first_correction"]["later_digit"]["k32_only"],0)
        with self.assertRaises(ValueError):
            self.study.replay(root,pin,evidence="e"*64)
        with self.assertRaises(ValueError):
            self.study.plan(dict(PINS,k32=PINS["g64"]))

    def test_fail_closed(self):
        for defect in ("echo","cursor","allocation","free","power","swap"):
            with self.subTest(defect),self.assertRaises(ValueError):
                self.study.replay(*self.save(defect,1),partial=True)
        for defect in ("drift","abort","peak"):
            root,pin=self.save(defect,1)
            result=self.study.seal(root,pin,self.dir/(defect+"-export"),partial=True)
            self.assertTrue(result["failures"] and not result["complete"])
        with self.assertRaisesRegex(ValueError,"continued after failure"):
            td=TemporaryDirectory()
            self.addCleanup(td.cleanup)
            self.dir=Path(td.name)
            self.study.replay(*self.save("drift",2),partial=True)

    def test_one_attempt(self):
        root,pin=self.save("trial",0)
        calls=[]
        def fake(*args):
            calls.append(1)
            args[-1].update(phase="exit",code=7)
            raise ValueError("synthetic")
        with patch.dict(m["device"],capture=fake),patch.dict(m["run"].__globals__,builds=lambda *_:PINS), \
             patch.dict(m["lib"]["driver"],platform=lambda:m["lib"]["classic"]["HOST"]), \
             patch.dict(m["os"].environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"), \
             patch.object(m["shutil"],"disk_usage",return_value=SimpleNamespace(free=20*GIB)):
            with self.assertRaises(SystemExit):
                m["run"](self.study,root,pin,0,PINS,None)
            for i in (0,1):
                with self.assertRaises(ValueError):
                    m["run"](self.study,root,pin,i,PINS,None)
        self.assertEqual(calls,[1])

    def test_swift_fixture(self):
        if not SWIFT:
            self.skipTest("optional --swift")
        source=(HERE/"Matched.swift").read_bytes()+b"\n"+(HERE/"fixture.swift").read_bytes()
        subprocess.run(["swift","-module-cache-path",str(self.dir),"-"],input=source,check=True)

    def test_stage(self):
        if not STAGE:
            self.skipTest("optional --stage")
        for profile in m["ARMS"]:
            sources,registered=m["src"]["render"](profile)
            self.assertEqual(digest(registered),m["STAGES"][profile])
            for path,data in sources.items():
                if path.endswith(".swift"):
                    subprocess.run(["swiftc","-frontend","-parse","-"],input=data,check=True)

    def test_parent(self):
        if not SCREEN:
            self.skipTest("optional --screen and --tokenizer")
        old=m["Study"](TOKENIZER,SCREEN)
        self.assertEqual([j["check_ids"] for j in old.jobs],[56,5,1,49,5,28,28,1])
        self.assertEqual([j["prior_index"] for j in old.jobs],[11,10,13,12,15,14,17,16])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--screen",nargs=3)
    parser.add_argument("--tokenizer",type=Path)
    parser.add_argument("--swift",action="store_true")
    parser.add_argument("--stage",action="store_true")
    args,extra=parser.parse_known_args()
    SCREEN,TOKENIZER,SWIFT,STAGE=args.screen,args.tokenizer,args.swift,args.stage
    if bool(SCREEN)!=bool(TOKENIZER):
        parser.error("supply both --screen DIR PIN EVIDENCE and --tokenizer")
    unittest.main(argv=["test_matched.py",*extra])
