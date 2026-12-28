"""Offline G32 runner tests. Only archived control IDs and synthetic measurements."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

api = runpy.run_path(str(Path(__file__).with_name("g32.py")))
encode,digest = api["encode"],api["digest"]
GIB = 1<<30
PINS = {64:"a"*64,32:"b"*64}
OBJECTS = [digest(name.encode()) for name in api["OBJECTS"]]


def sample(t,peak):
    def columns(resident,wired):
        return dict(dirty_bytes=resident,swapped_or_compressed_bytes=0,clean_bytes=0,reclaimable_bytes=0,
                    resident_bytes=resident,wired_bytes=wired)
    return dict(seconds=t,rows={"TOTAL":columns(peak-GIB,2*GIB),"mapped file":columns(GIB,2*GIB)})


def native(job,change=None):
    n,name,g = job["n"],job["name"],job["group"]
    prompt,case,ids,_ = study.data[n,name]
    ids = list(ids)
    if (name,g)==("archive_dictionary",32):
        codes,order = study.lib["quality"]["prior"]["records_for_seed"](case["seed"])
        ids = study.tok.encode(" ".join(codes[i] for i in order),add_special_tokens=False).ids
        ids += [151645]*(64-len(ids))
    if change=="drift":
        ids[-1] = 198 if ids[-1]!=198 else 12
    if change=="loss":
        ids[0] = 151645
    if change=="format":
        ids = [25]+ids[:-1]
    if change=="leak":
        ids[-6:] = study.tok.encode("839527",add_special_tokens=False).ids
    return dict(engine="oscilla-cpp-metal",prefill="mlx",kv_bits=4,kv_group_size=g,
                kv_allocated_bytes=job["allocated"],dense_prefill=False,split_prefill=False,grouped_prefill=False,
                prefill_step=2048,reused_tokens=0,split_projections=0,overlapped_attention=0,
                prompt_ids=study.lib["parse"](prompt),token_ids=ids,text=study.tok.decode(ids),
                ttft_s=1,first_text_s=1.01,decode_tps=63,phys_footprint_peak_bytes=GIB,resident_bytes=GIB)


def synthetic(job,prev,change=None):
    row = native(job,change)
    raw = api["swift"](row)+b"\n"
    kept = api["substitute"](raw,row,api["EMPTY"])
    peak = (12 if change=="breach" else 11)*GIB
    trace = dict(index=job["index"],command=job["command"],binary_sha256=PINS[job["group"]],
                 previous_sha256=prev,checkpoint_sha256=plan["checkpoint"],preflight_swapouts=0,
                 power_start="AC Power",power_end="AC Power",swapouts=0,elapsed_s=3.1,wall_s=3.1,
                 attempted=3,samples=[sample(i,peak) for i in (1,2,3)],missed=[],exit_poll=False,
                 result_sha256=digest(raw),sampled_peak_bytes=peak,spawn_ns=(job["index"]+1)*4*10**9)
    return kept,trace


def save(root,count=18,changes=None):
    data = encode(plan)
    pin = prev = digest(data)
    (root/"plan.json").write_bytes(data)
    for i,job in enumerate(plan["jobs"][:count]):
        kept,t = synthetic(job,prev,(changes or {}).get(i))
        (root/f"{i:02}.attempt.json").write_bytes(encode(dict(plan=pin,index=i,previous=prev)))
        (root/f"{i:02}.result.json").write_bytes(kept)
        (root/f"{i:02}.trace.json").write_bytes(encode(t))
        prev = digest(encode(t))
    return pin


class Groups(unittest.TestCase):
    def test_plan(self):
        jobs = plan["jobs"]
        self.assertEqual([j["group"] for j in jobs],[64,32]+[64,32,32,64,32,64,64,32]*2)
        self.assertEqual([j["control"]["index"] for j in jobs[2::2]],[0,3,5,6,8,11,13,14])
        self.assertEqual([j["allocated"] for j in jobs[:4]],[448266240,498073600,1557135360,1730150400])
        self.assertEqual(len(plan["inputs"]),10)
        for (n,name),(prompt,_,_,_) in study.data.items():
            self.assertEqual(prompt.endswith(b"\n"),name in study.lib["NAMES"])
        with self.assertRaises(ValueError):
            study.plan({64:PINS[32],32:PINS[32]},OBJECTS)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in (dict(jobs=jobs[::-1]),dict(objects=OBJECTS[:-1]),dict(helper="changed"),dict(inputs={})):
                raw = encode(dict(plan,**bad))
                (root/"plan.json").write_bytes(raw)
                with self.assertRaises(ValueError):
                    study.registered(root,digest(raw))

    def test_trust_before_import(self):
        with TemporaryDirectory() as tmp, patch("runpy.run_path") as load:
            root = Path(tmp)
            for key in api["DEPS"]:
                p = root/"scripts"/(key+".py")
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text("forged")
            with self.assertRaises(ValueError):
                api["library"](root)
            load.assert_not_called()
        with patch.dict(os.environ,OS_CORE_QUEUE="0",OS_LOCAL_M5_QUEUE="1"):
            with self.assertRaisesRegex(ValueError,"exclusive"):
                api["run"](study,None,None,None,0,None)

    def test_linked_receipts(self):
        paths,stages = {},{}
        objects = dict(zip(api["OBJECTS"],OBJECTS,strict=True))
        with TemporaryDirectory() as tmp:
            for g in (64,32):
                root = Path(tmp)/str(g)
                root.mkdir()
                paths[g] = root/"dummy"
                paths[g].write_bytes(str(g).encode())
                receipt = encode(dict(output={},kv_group_size=g))
                stages[g] = digest(receipt)
                (root/"stage.json").write_bytes(receipt)
                (root/"build-inputs.json").write_bytes(encode(dict(stage=stages[g],objects=objects)))
            builds = api["builds"]
            with patch.dict(builds.__globals__,STAGES=stages), patch.object(os,"access",return_value=True):
                self.assertEqual(builds(paths,study.lib)[1],OBJECTS)
                objects[api["OBJECTS"][0]] = "f"*64
                (root/"build-inputs.json").write_bytes(encode(dict(stage=stages[32],objects=objects)))
                with self.assertRaisesRegex(ValueError,"different linked"):
                    builds(paths,study.lib)
                with self.assertRaises(ValueError):
                    builds({64:paths[32],32:paths[64]},study.lib)

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = save(root)
            report = study.replay(root,pin)
            self.assertTrue(report["eligible_for_unseen"])
            self.assertFalse(report["release_qualified"])
            self.assertEqual(report["archive_long_control_ids_verified"],512)
            self.assertEqual(report["long"]["control"]["correct"],28)
            self.assertEqual(report["long"]["candidate"]["correct"],36)
            self.assertEqual(report["long"]["fields"],48)
            self.assertEqual(report["long"]["gained"],8)
            self.assertFalse(study.replay(root,pin,True)["eligible_for_unseen"])
            with self.assertRaises(ValueError):
                study.replay(root,pin,evidence="a"*64)
            for path in root.glob("*.result.json"):
                row = study.lib["parse"](path.read_bytes())
                self.assertIsNone(row["prompt_ids"])
                self.assertIsNone(row["text"])
            (root/"02.result.json").write_bytes((root/"03.result.json").read_bytes())
            with self.assertRaises(ValueError):
                study.replay(root,pin)

    def test_diagnostic_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = save(root,2)
            self.assertFalse(study.replay(root,pin,True)["eligible_for_unseen"])
            with self.assertRaises(ValueError):
                study.replay(root,pin)
            pin = save(root,18,{0:"drift",1:"breach",7:"drift",9:"loss",11:"leak",14:"format"})
            report = study.replay(root,pin)
            self.assertFalse(report["eligible_for_unseen"])
            issues = {v for item in report["failures"] for v in item["failures"]}
            self.assertEqual(issues,{"control_id_drift","sampled_at_or_above_12_gib","foreign_ticket","quality_loss"})
            self.assertEqual(report["archive_long_control_ids_verified"],448)
            self.assertEqual(report["short"]["candidate"]["at_or_above_12_gib"],1)
            self.assertTrue(report["pairs"][7]["strict_loss"])
            self.assertEqual(report["pairs"][7]["lost"],[])
            self.assertEqual(report["pairs"][5]["change"],"stop_or_later")
            self.assertTrue(report["pairs"][5]["candidate"]["foreign_markers"])
            self.assertTrue(report["pairs"][4]["lost"])

    def test_bad_outputs(self):
        job = plan["jobs"][3]
        row = native(job)
        for bad in (dict(kv_group_size=64),dict(kv_allocated_bytes=1557135360),dict(kv_bits=16),
                    dict(prompt_ids=[12]*32704),dict(token_ids=[1]*63),dict(token_ids=[True]*64),
                    dict(text="incorrect"),dict(reused_tokens=1),dict(dense_prefill=True),
                    dict(unknown=1),dict(decode_tps=float("inf")),dict(first_text_s=0)):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                study.response(dict(row,**bad),job)

    def test_polls(self):
        job = plan["jobs"][1]
        kept,t = synthetic(job,"f"*64)
        def validate(trace):
            return study.validate(kept,trace,job,PINS[32],"f"*64,0)
        valid = dict(t,samples=t["samples"][:2],missed=[3],exit_poll=True)
        self.assertEqual(validate(valid)[1]["possible_exit_polls"],1)
        corrupted = deepcopy(t["samples"])
        corrupted[0]["rows"]["TOTAL"]["clean_bytes"] += GIB
        for bad in (dict(swapouts=1),dict(power_start="Battery Power"),dict(previous_sha256="x"),
                    dict(binary_sha256=PINS[64]),dict(result_sha256="d"*64),dict(wall_s=7),
                    dict(missed=[3],samples=t["samples"][:2]),dict(spawn_ns=0),dict(samples=corrupted),
                    dict(samples=t["samples"][1:],attempted=2),dict(samples=[],attempted=0),
                    dict(sampled_peak_bytes=1),dict(preflight_swapouts=1),dict(command=[]),
                    dict(exit_poll=True,missed=[1],samples=t["samples"][1:])):
            with self.subTest(fields=list(bad)), self.assertRaises(ValueError):
                validate(dict(t,**bad))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    args = parser.parse_args()
    study = api["Study"](args.repo,args.tokenizer)
    plan = study.plan(PINS,OBJECTS)
    unittest.main(argv=[__file__])
