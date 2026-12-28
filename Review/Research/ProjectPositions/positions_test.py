"""CPU-only counterfactuals and corruption tests. The device runner is mocked."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("positions.py")))
encode = api["encode"]
CASES = ["label_only","position_only","both","neither"]


def ids(answer):
    tokens = study.tok.encode(answer,add_special_tokens=False).ids
    return tokens+[151645]*(64-len(tokens))


def example(i,pattern):
    job,p = study.jobs[i],study.packets[i]
    targets = p["targets"]
    at = {v:k for k,v in job["positions"].items()}
    batch = []
    for j,t in enumerate(job["turns"]):
        name = t["name"]
        if name=="list":
            output = ids(" ".join(targets[n] for n in p["source_job"]["request_order"]))
        elif name=="Elm" and pattern in ("label_only","both"):
            output = ids(targets["Maple"])
        elif name==at[14050] and pattern in ("position_only","both"):
            output = ids(targets[at[22858]])
        elif name=="Oak":
            output = list(p["controls"][j])
        else:
            output = ids(targets[name])
        batch.append(output)
    return batch


def result(i,batch):
    job,p = study.jobs[i],study.packets[i]
    rows = []
    for t,output in zip(job["turns"],batch,strict=True):
        rows.append(dict(study.r["STATIC"],prompt_ids=p["prompts"][t["name"]],token_ids=output,
                         reused_tokens=t["reused"],text=study.tok.decode(output),ttft_s=1,
                         first_text_s=1.01,decode_tps=63,phys_footprint_peak_bytes=1000,resident_bytes=900))
    return encode(dict(rows[0],independent=rows[1:]))


def clocks(i):
    t = study.plan["primary_end"]+i*100+10
    return dict(power_start="AC Power",power_end="AC Power",swapouts=0,started=t,ended=t+20,elapsed_s=20)


def archive(root):
    r = study.r
    r["write"](root/"plan.json",study.plan)
    for i,case in enumerate(CASES):
        attempt = dict(index=i,plan=study.pin)
        r["write"](root/f"{i:02}.attempt.json",attempt)
        compact = r["compact"](study.tok,result(i,example(i,case)),study.jobs[i],study.packets[i])
        r["write"](root/f"{i:02}.result.json",dict(attempt,host=r["HOST"],binary=r["CLI"],
                    profile=api["stamp"](study.plan["profile"]),**clocks(i),**compact))


class Positions(unittest.TestCase):
    def test_balanced(self):
        self.assertEqual(study.total["exact"],24)
        for doc,(control,p) in enumerate(study.controls):
            slots = [5242+doc,14050,22858]
            layouts = [j for j in study.jobs if j["source_document"]==doc]
            for name in ("Birch","Elm","Maple"):
                self.assertEqual(sorted(j["positions"][name] for j in [control]+layouts),slots)
            for j in layouts:
                q = study.packets[j["index"]]
                self.assertEqual([t["reused"] for t in j["turns"]],[0]+[30660]*5)
                self.assertEqual([t["source_index"] for t in j["turns"]],
                                 [0,1,4,5,8,9] if doc==0 else [0,3,5,7,8,9])
                self.assertEqual(j["turns"][0]["prompt_sha256"],j["turns"][-1]["prompt_sha256"])
                for t in j["turns"]:
                    a,b = p["prompts"][t["name"]],q["prompts"][t["name"]]
                    self.assertEqual(len(b),32704)
                    self.assertEqual(a[-48:],b[-48:])
                    self.assertEqual([i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y],
                                     [5245+doc,14053,22861])
                    for old,pos in control["positions"].items():
                        new, = [k for k,v in j["positions"].items() if v==pos]
                        self.assertEqual(q["targets"][new],p["targets"][old])

    def test_mutations(self):
        job,p = study.controls[0]
        for name in ("list","Oak","Elm"):
            before = p["prompts"][name]
            after = study.packets[0]["prompts"][name]
            for offset in (5245,14053,14058,22861,27427,32700):
                changed = after.copy()
                changed[offset] += 1
                with self.subTest(name=name,offset=offset), self.assertRaises(ValueError):
                    api["audit"](study.tok,before,changed,job["positions"],1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"recall"
            shutil.copytree(args.repo/"docs/prefill/project-cycle/evidence/recall",root)
            path = root/"verified.json"
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"original scores"):
                api["originals"](study.r,study.tok,root)
            (root/"records/02.result.json").unlink()
            with self.assertRaises(ValueError):
                api["originals"](study.r,study.tok,root)

    def test_patterns(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive(root)
            report = study.replay(root,study.pin)
            self.assertEqual([x["pattern"]["outcome"] for x in report["trials"]],CASES)
            self.assertEqual(report["changed"]["elm_to_maple"],2)
            self.assertEqual(report["changed"]["middle_to_late"],2)
            self.assertEqual([x["list_positions"] for x in report["originals"]],[0,4])
            self.assertTrue(all(x["list_exact"] for x in report["trials"]))
            self.assertTrue(all(o["identical_ids"] for o in report["oak"].values()))
            self.assertFalse(report["release_qualified"])
            self.assertEqual(study.replay(root,study.pin,report["evidence_sha256"]),report)
            with self.assertRaises(ValueError):
                study.replay(root,study.pin,"0"*64)
            for path in root.glob("*.result.json"):
                self.assertNotIn(b'"prompt_ids"',path.read_bytes())
                self.assertNotIn(b'"text"',path.read_bytes())

    def test_nonbare_and_after_stop(self):
        job,p = study.jobs[0],study.packets[0]
        batch = example(0,"neither")
        batch[1] = ids("Elm: "+p["targets"]["Maple"])
        batch[2][-1] += 1
        report = study.score(job,p,batch)
        self.assertEqual(report["pattern"]["outcome"],"neither")
        self.assertEqual(report["singles"][0]["kind"],"other_station")
        self.assertIsNone(report["singles"][0]["matched_position"])
        self.assertEqual(report["original_comparison"][2]["different_ids"],1)
        self.assertTrue(report["original_comparison"][2]["same_visible"])

    def test_tampered_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive(root)
            path = root/"00.result.json"
            record = study.r["parse"](path.read_bytes())
            for bad in (dict(swapouts=1),dict(unknown=[]),dict(power_end="Battery Power"),
                        dict(profile="x"),dict(elapsed_s=1),dict(rows=record["rows"][:-1])):
                path.write_bytes(encode(dict(record,**bad)))
                with self.assertRaises(ValueError):
                    study.replay(root,study.pin)
            changed = deepcopy(record)
            changed["rows"][2]["reused_tokens"] = 0
            path.write_bytes(encode(changed))
            with self.assertRaises(ValueError):
                study.replay(root,study.pin)
            batch = example(0,"label_only")
            batch[-1][-1] = 123
            altered = study.r["compact"](study.tok,result(0,batch),study.jobs[0],study.packets[0])
            path.write_bytes(encode(dict(record,**altered)))
            with self.assertRaisesRegex(ValueError,"list IDs"):
                study.replay(root,study.pin)
            (root/"00.attempt.json").unlink()
            with self.assertRaises(ValueError):
                study.replay(root,study.pin)

    def test_single_use_mock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            study.r["write"](root/"plan.json",study.plan)
            cli,model = root/"dummy",root/"profile"
            old = study.r["file_hash"]
            seen = []
            def hashed(p):
                if p==cli:
                    return study.r["CLI"]
                return study.plan["profile"][p.name] if p.parent==model else old(p)
            def execute(cmd,m):
                self.assertEqual(cmd[3:-4:2],["--independent-ids"]*5)
                self.assertEqual(cmd[-4:],["--kv-bits","4","--max-tokens","64"])
                seen.extend(cmd[2:-4:2])
                self.assertEqual([old(p) for p in seen],[t["prompt_sha256"] for t in study.jobs[0]["turns"]])
                return result(0,example(0,"position_only")),clocks(0)
            with patch.dict(study.r,execute=execute,file_hash=hashed,host=lambda:study.plan["host"]), \
                 patch.dict(os.environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"):
                study.run(root,study.pin,0,cli,model)
                with self.assertRaises(ValueError):
                    study.run(root,study.pin,0,cli,model)
            self.assertEqual(len(seen),6)
            self.assertTrue(all(not p.exists() for p in seen))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    args = parser.parse_args()
    study = api["Study"](args.repo,args.tokenizer)
    unittest.main(argv=[__file__])
