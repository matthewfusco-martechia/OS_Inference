"""CPU-only adversarial replay. All new measurement rows are synthetic."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

a = runpy.run_path(str(Path(__file__).with_name("recovery.py")))
g,r = a["g"],a["r"]
encode,digest = g["encode"],g["digest"]
GIB = 1<<30


def sample(t,peak):
    def data(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":data(peak-GIB),"mapped file":data(GIB)})


def fake(j,prev,change=None):
    raw,targets,old,_ = study.data[j["n"],j["name"]]
    ids = old.copy()
    if j["arm"]=="restated" and change!="unchanged":
        answer = study.tok.encode(targets[j["question"]],add_special_tokens=False).ids
        ids = answer+[151645]*(64-len(answer))
    if change=="wrong":
        ids[0]=16 if ids[0]!=16 else 17
    if change=="poststop":
        ids[-1]=13 if ids[-1]!=13 else 20
    if change=="foreign":
        ids[-6:]=study.tok.encode("839527",add_special_tokens=False).ids
    if change=="extra_digit":
        ids[6]=20
    if change=="blank":
        ids[0]=151645
    if change=="whitespace":
        ids[6]=198
    if change=="missing":
        ids.pop()
    prompt = json.loads(raw)
    if change=="fact":
        prompt[14058]+=1
    if change=="restore_query":
        prompt = json.loads(study.data[j["n"],f'{j["pair"]:02}_original'][0])
    row = dict(r["STATIC"],prompt_ids=prompt,reused_tokens=30660 if change=="reuse" else 0,
               token_ids=ids,ttft_s=1,first_text_s=1.01 if study.tok.decode(ids).strip() else None,
               decode_tps=63,phys_footprint_peak_bytes=GIB,resident_bytes=GIB,text=study.tok.decode(ids))
    data = g["swift"](row)+b"\n"
    kept = g["substitute"](data,row,g["EMPTY"])
    peak = (12 if change=="cap" else 11)*GIB
    trace = dict(index=j["index"],command=j["command"],binary_sha256=r["CLI"],previous_sha256=prev,
        checkpoint_sha256=plan["checkpoint"],preflight_swapouts=0,power_start="AC Power",power_end="AC Power",
        swapouts=0,elapsed_s=3.1,wall_s=3.1,attempted=3,samples=[sample(t,peak) for t in (1,2,3)],
        missed=[],exit_poll=False,result_sha256=digest(data),sampled_peak_bytes=peak,
        spawn_ns=(j["index"]+1)*4*10**9)
    if change=="swap":
        trace["swapouts"]=1
    if change=="binary":
        trace["binary_sha256"]="0"*64
    if change=="missing_sample":
        trace.update(attempted=4,missed=[3.05])
    return kept,trace


def save(folder,count=24,edits=None):
    previous = PIN
    (folder/"plan.json").write_bytes(encode(plan))
    for i,j in enumerate(plan["jobs"][:count]):
        kept,trace = fake(j,previous,(edits or {}).get(i))
        (folder/f"{i:02}.attempt.json").write_bytes(encode(dict(plan=PIN,index=i,previous=previous)))
        (folder/f"{i:02}.result.json").write_bytes(kept)
        (folder/f"{i:02}.trace.json").write_bytes(encode(trace))
        previous = digest(encode(trace))


class Recovery(unittest.TestCase):
    def run_case(self,edits=None,count=24,partial=False):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder,count,edits)
            return study.replay(folder,PIN,partial=partial)

    def test_schedule_and_archival_controls(self):
        self.assertEqual(PIN,"4c88fb43b2bc435269911d181735689a771ed9310b78b2527642438b98ef7216")
        jobs = plan["jobs"]
        self.assertEqual(len(jobs),24)
        self.assertEqual(len(set(j["prompt_file_sha256"] for j in jobs)),24)
        for correct in (True,False):
            group = [j for j in jobs[::2] if j["control_correct"]==correct]
            self.assertEqual(len(group),6)
            self.assertEqual(sum(j["arm"]=="original" for j in group),3)
        self.assertEqual({(j["document"],j["question"],j["first_index"]) for j in jobs
                          if not j["control_correct"]},
            {("dictionary","Elm",None)}|{("logbook",k,None) for k in ("Elm","Cedar","Alder","Hazel")}|
            {("logbook","Oak",3)})
        self.assertEqual(len(plan["inputs"]),10)

    def test_query_only(self):
        for i in range(12):
            old,new = [json.loads(study.data[32704,f"{i:02}_{arm}"][0]) for arm in a["ARMS"]]
            name=plan["jobs"][i*2]["question"]
            self.assertEqual(old[:32656],new[:32656])
            self.assertEqual(old[-9:],new[-9:])
            self.assertEqual(len(old),len(new))
            self.assertEqual(new[32679],old[32679])
            text=study.tok.decode(new[32656:-9],skip_special_tokens=False)
            self.assertEqual(text.count(name),2)
            self.assertIn("[Station "+name+"] code =",text)
            self.assertFalse(any(c.isdigit() for c in text))
            self.assertEqual(a["restate"](study.tok,old[32656:]),new[32656:])
            bad=old[32656:]
            bad[23]=16
            with self.assertRaises(ValueError):
                a["restate"](study.tok,bad)

    def test_success_requires_both_documents(self):
        report=self.run_case()
        self.assertTrue(report["eligible_for_new_diagnostic"])
        self.assertFalse(report["release_qualified"])
        self.assertEqual(len(report["comparisons"]),12)
        self.assertEqual(sum(t["original"] for t in report["documents"].values()),6)
        for row in report["rows"]:
            self.assertEqual(row["forced_completion_proxy_s"],2.)
            self.assertIsNone(row["time_to_first_stop_s"])
        minimal={i:"unchanged" for i in (4,13,18,21)}
        self.assertTrue(self.run_case(minimal)["eligible_for_new_diagnostic"])
        for edits in ({1:"unchanged"},{8:"unchanged",13:"unchanged",18:"unchanged",21:"unchanged"}):
            self.assertFalse(self.run_case(edits)["eligible_for_new_diagnostic"])

    def test_visible_and_forced_guards(self):
        for edits,reason in (({2:"wrong"},"lost"),({2:"whitespace"},"lost"),({1:"extra_digit"},"changed_miss"),
                             ({2:"blank"},"lost"),({8:"wrong"},"changed_miss")):
            i=next(iter(edits))
            result=self.run_case(edits,i+1,True)
            self.assertEqual(result["rows"][i]["status"],reason)
            self.assertIn(i,result["disqualifying_answer_changes"])
        self.assertFalse(self.run_case({2:"wrong"})["eligible_for_new_diagnostic"])
        for i,fault in ((0,"poststop"),(3,"poststop"),(2,"foreign"),(1,"cap")):
            result=self.run_case({i:fault},i+1,True)
            self.assertEqual(result["failures"][0]["index"],i)

    def test_refusal(self):
        for i,fault in ((0,"reuse"),(1,"missing"),(1,"fact"),(1,"restore_query"),
                        (0,"swap"),(0,"binary"),(0,"missing_sample")):
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                self.run_case({i:fault},i+1,True)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            save(folder,23)
            self.assertFalse(study.replay(folder,PIN,partial=True)["eligible_for_new_diagnostic"])
            with self.assertRaises(ValueError):
                study.replay(folder,PIN)
            with self.assertRaises(ValueError):
                study.replay(folder,PIN,partial=True,evidence="0"*64)
            raw=encode(dict(plan,jobs=plan["jobs"][::-1]))
            (folder/"plan.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                study.replay(folder,digest(raw),partial=True)
        with patch.dict(os.environ,OS_CORE_QUEUE="0",OS_LOCAL_M5_QUEUE="1"):
            with self.assertRaisesRegex(ValueError,"exclusive"):
                a["run"](study,None,None,0,None,None)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--first",type=Path,required=True)
    args=p.parse_args()
    study=a["Study"](args.tokenizer,args.first)
    plan=study.plan()
    PIN=digest(encode(plan))
    unittest.main(argv=[__file__])
