"""CPU tests with real frozen prompts and synthetic native rows and process counters."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

api = runpy.run_path(str(Path(__file__).with_name("first.py")))
g, h = api["g"],api["h"]
encode,digest = g["encode"],g["digest"]
GIB = 1<<30


def sample(t,peak):
    def data(n):
        return dict(dirty_bytes=n,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=n,wired_bytes=2*GIB)
    return dict(seconds=t,rows={"TOTAL":data(peak-GIB),"mapped file":data(GIB)})


def synthetic(j,prev,change=None):
    d,phase,edit = api["ORDER"][j["index"]]
    doc = study.docs[d]
    prompt,_,control,_ = study.data[j["n"],j["name"]]
    ids = list(control)
    if edit=="Maple" or phase=="direct":
        ids[0] = api["LEAD"]
    if change=="unchanged":
        ids = list(control)
    if change=="oak_also" or change=="echo":
        value = doc["edits"]["Oak"]["new"]
        ids[:6] = [15+int(v) for v in value]
    if change=="foreign":
        ids[-6:] = study.tok.encode("839527",add_special_tokens=False).ids
    if change=="poststop_drift":
        ids[-1] += 1
    if change=="suffix":
        ids[4] += 1
    if change=="missing":
        ids.pop()
    row = dict(api["r"]["STATIC"],prompt_ids=json.loads(prompt),reused_tokens=0,token_ids=ids,
               ttft_s=1,first_text_s=1.01,decode_tps=63,phys_footprint_peak_bytes=GIB,
               resident_bytes=GIB,text=study.tok.decode(ids))
    if change=="reuse":
        row["reused_tokens"] = 30660
    if change=="lost_edit":
        row["prompt_ids"] = doc["prompts"][j["question"]]
    if change=="inserted_group":
        row["kv_group_size"] = 64
    raw = g["swift"](row)+b"\n"
    kept = g["substitute"](raw,row,g["EMPTY"])
    peak = (12 if change=="cap" else 11)*GIB
    trace = dict(index=j["index"],command=j["command"],binary_sha256=api["r"]["CLI"],
            previous_sha256=prev,checkpoint_sha256=plan["checkpoint"],preflight_swapouts=0,
            power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=3.1,wall_s=3.1,
            attempted=3,samples=[sample(t,peak) for t in (1,2,3)],missed=[],exit_poll=False,
            result_sha256=digest(raw),sampled_peak_bytes=peak,spawn_ns=(j["index"]+1)*4*10**9)
    if change=="swap":
        trace["swapouts"] = 1
    if change=="unconfirmed":
        trace.update(missed=[3.05],attempted=4)
    if change=="binary":
        trace["binary_sha256"] = "1"*64
    return kept,trace


def save(folder,count=12,edits=None):
    previous = PIN
    (folder/"plan.json").write_bytes(encode(plan))
    for i,j in enumerate(plan["jobs"][:count]):
        kept,trace = synthetic(j,previous,(edits or {}).get(i))
        (folder/f"{i:02}.attempt.json").write_bytes(encode(dict(plan=PIN,index=i,previous=previous)))
        (folder/f"{i:02}.result.json").write_bytes(kept)
        (folder/f"{i:02}.trace.json").write_bytes(encode(trace))
        previous = digest(encode(trace))


class First(unittest.TestCase):
    def run_case(self,edits=None,count=12,partial=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root,count,edits)
            return study.replay(root,PIN,partial=partial)

    def test_history(self):
        hist = h["history"]()
        self.assertEqual([x["first_elm_vs_maple_difference"] for x in hist["archive_singles"].values()],[47,15])
        for x in hist["archive_singles"].values():
            self.assertEqual(x["stop_index"],6)
            self.assertNotEqual(x["expected_first"],x["actual_first"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"prefix"
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                h["history"](path)

    def test_geometry_and_order(self):
        self.assertEqual(PIN,"3d77c364da956ed98eea8539112ff4a6974f0a804ce1d9eeb9caab7cbe9ffee5")
        self.assertEqual(len(plan["inputs"]),10)
        jobs = plan["jobs"]
        self.assertEqual([j["question"] for j in jobs],
                         ["Elm","Elm","Maple","Oak","Elm","Elm","Oak","Maple","Elm","Elm","Elm","Elm"])
        self.assertEqual([j["edit"] for j in jobs if j["phase"]=="test"],["Oak","Maple","Maple","Oak"])
        self.assertEqual(len(set(j["prompt_file_sha256"] for j in jobs)),10)
        for j,(d,_,edit) in zip(jobs,api["ORDER"],strict=True):
            doc = study.docs[d]
            ids = json.loads(study.data[32704,j["name"]][0])
            orig = doc["prompts"][j["question"]]
            self.assertEqual(api["changed"](ids,orig),{None:[],"Maple":[22866],"Oak":[27432]}[edit])
            self.assertEqual(len(ids),32704)
            if edit:
                with self.assertRaises(ValueError):
                    api["verify_edit"](doc,orig,orig,edit)
                with self.assertRaises(ValueError):
                    api["verify_edit"](doc,orig,ids,None)
            ids[14058] += 1
            with self.assertRaises(ValueError):
                api["verify_edit"](doc,orig,ids,edit)

    def test_selective_first_id_only(self):
        report = self.run_case()
        self.assertFalse(report["release_qualified"])
        self.assertFalse(report["failures"])
        self.assertEqual(report["verdict"],"selective_first_id_influence")
        changed = self.run_case({5:"suffix"})
        self.assertEqual(changed["verdict"],report["verdict"])
        self.assertFalse(changed["documents"]["dictionary"]["maple_suffix_preserved"])
        for edits in ({4:"oak_also"},{5:"unchanged"},{8:"unchanged"},{9:"oak_also"}):
            self.assertEqual(self.run_case(edits)["verdict"],"inconclusive")

    def test_positive_controls_and_reversions(self):
        for i,fault in ((0,"poststop_drift"),(2,"unchanged"),(7,"unchanged"),(10,"poststop_drift"),
                        (11,"echo"),(5,"echo"),(4,"foreign"),(5,"cap")):
            with self.subTest(i=i,fault=fault):
                results = self.run_case({i:fault},count=i+1,partial=True)
                self.assertEqual(results["verdict"],"invalid_controls")
                self.assertEqual(results["failures"][0]["index"],i)

    def test_evidence_and_strict_replay(self):
        for i,fault in ((0,"reuse"),(0,"missing"),(0,"inserted_group"),(0,"swap"),
                        (0,"unconfirmed"),(0,"binary"),(2,"lost_edit")):
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                self.run_case({i:fault},count=i+1,partial=True)
        self.assertEqual(self.run_case(count=11,partial=True)["verdict"],"pending")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder,count=11)
            with self.assertRaises(ValueError):
                study.replay(folder,PIN)
            with self.assertRaises(ValueError):
                study.replay(folder,PIN,partial=True,evidence="0"*64)
            forged = encode(dict(plan,jobs=plan["jobs"][::-1]))
            (folder/"plan.json").write_bytes(forged)
            with self.assertRaises(ValueError):
                study.replay(folder,digest(forged),partial=True)

    def test_no_launch(self):
        with patch.dict(os.environ,OS_CORE_QUEUE="0",OS_LOCAL_M5_QUEUE="1"):
            with self.assertRaisesRegex(ValueError,"exclusive"):
                api["run"](study,None,None,0,None,None)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    study = api["Study"](p.parse_args().tokenizer)
    plan = study.plan()
    PIN = digest(encode(plan))
    unittest.main(argv=[__file__])
