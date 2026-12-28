"""Offline tests with a pinned tokenizer, original list IDs and synthetic single replies."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

api = runpy.run_path(str(Path(__file__).with_name("recall.py")))
encode,write,verify = (api[k] for k in ("encode","write","verify"))
Invalid = api["Invalid"]


def prediction(text):
    part = tokenizer.encode(text,add_special_tokens=False).ids
    return part+[151645]*(64-len(part))


def reply(job,packet):
    turns = []
    for turn in job["turns"]:
        name = turn["name"]
        ids = packet["control"][:] if name=="list" else prediction(packet["targets"][name])
        turns.append(dict(api["STATIC"],prompt_ids=packet["prompts"][name],token_ids=ids,text=tokenizer.decode(ids),
                          reused_tokens=turn["reused"],ttft_s=1,first_text_s=1.001,decode_tps=63,
                          phys_footprint_peak_bytes=1000,resident_bytes=900))
    return dict(turns[0],independent=turns[1:]) if len(turns)>1 else turns[0]


def clocks(i,start):
    return dict(started=start+i*30,ended=start+i*30+25,elapsed_s=25,power_start="AC Power",
                power_end="AC Power",swapouts=0)


def archive(root,spec,batches):
    write(root/"plan.json",spec)
    pin = api["plan_hash"](spec)
    for i,(job,packet) in enumerate(zip(spec["jobs"],batches,strict=True)):
        attempt = dict(index=i,plan=pin)
        write(root/f"{i:02}.attempt.json",attempt)
        result = api["compact"](tokenizer,encode(reply(job,packet)),job,packet)
        write(root/f"{i:02}.result.json",dict(attempt,host=api["HOST"],binary=api["CLI"],
              profile=api["stamp"](spec["profile"]),**clocks(i,1000 if spec["stage"]=="questions" else 2000),**result))
    return pin


class Recall(unittest.TestCase):
    def test_positions(self):
        names = api["prior"]["NAMES"]
        templates = set()
        for job,packet in zip(plan["jobs"],packets,strict=True):
            original = packet["prompts"]["list"]
            self.assertEqual([t["reused"] for t in job["turns"]],[0]+[30660]*9)
            self.assertEqual([t["name"] for t in job["turns"]],["list",*packet["job"]["request_order"],"list"])
            for name in names:
                prompt = packet["prompts"][name]
                self.assertEqual(len(prompt),32704)
                self.assertEqual(prompt[:32656],original[:32656])
                tail = tokenizer.decode(prompt[32656:],skip_special_tokens=False)
                self.assertNotRegex(tail,"[0-9]")
                self.assertEqual(tail.count(name),1)
                templates.add(tail.replace(name,"_"))
        self.assertEqual(len(templates),1)

    def test_scoring(self):
        targets = packets[0]["targets"]
        code = targets["Alder"]
        for text,kind,exact in [(code,"target",True), ("Alder: "+code,"target",False),
                                (targets["Elm"],"other_station",False), ("000000","unknown_code",False),
                                ("","empty",False), ("No","malformed",False),
                                (code+" 2","multiple_runs",False), (code[:-1],"malformed",False)]:
            ids = prediction(text)
            ids[-6:] = prediction(code)[:6]  # Never give credit for an answer after a stop.
            row = api["grade"](tokenizer,ids,"Alder",targets,1000)
            self.assertEqual((row["kind"],row["exact"],row["stop"]),(kind,exact,"im_end"))
        ids = [198]*59+prediction(code)[:5]
        row = api["grade"](tokenizer,ids,"Alder",targets,1000)
        self.assertEqual((row["kind"],row["stop"]),("unfinished_prefix","limit"))
        ids[0] = 151643
        self.assertEqual(api["grade"](tokenizer,ids,"Alder",targets,1000)["stop"],"endoftext")

    def test_both_stages(self):
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as second:
            root,extra = Path(t),Path(second)
            pin = archive(root,plan,packets)
            answers,evidence,_ = verify(root,pin,plan,packets,tokenizer)
            report = api["report"](tokenizer,plan,packets,answers)
            self.assertEqual([r["list_positions"] for r in report["documents"]],[0,4,8,8])
            self.assertEqual(report["total"]["exact"],32)
            self.assertEqual([r["questions"] for r in report["by_region"].values()],[12,8,12])
            for file in root.iterdir():
                self.assertNotIn(b'"prompt_ids"',file.read_bytes())
                self.assertNotIn(b'"text"',file.read_bytes())
            aux,batches = api["specification"](tokenizer,root)
            self.assertEqual(aux["primary_evidence"],evidence)
            fresh_pin = archive(extra,aux,batches)
            fresh,_,_ = verify(extra,fresh_pin,aux,batches,tokenizer)
            self.assertEqual(api["report"](tokenizer,aux,batches,fresh)["total"]["questions"],4)
            # Even a post-stop disagreement in the optional fresh run must reject.
            path = extra/"00.result.json"
            record = api["parse"](path.read_bytes())
            obj = reply(aux["jobs"][0],batches[0])
            obj["token_ids"][-1] = 151643
            record.update(api["compact"](tokenizer,encode(obj),aux["jobs"][0],batches[0]))
            path.write_bytes(encode(record))
            with self.assertRaisesRegex(Invalid,"singleton mismatch"):
                verify(extra,fresh_pin,aux,batches,tokenizer)

    def test_violations(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pin = archive(root,plan,packets)
            path = root/"00.result.json"
            initial = api["parse"](path.read_bytes())
            for key,value in [("power_end","Battery Power"),("swapouts",1),("profile","x"),("binary","x"),
                              ("elapsed_s",0),("normalized_sha256","0"*64),("rows",initial["rows"][:-1])]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    path.write_bytes(encode(dict(initial,**{key:value})))
                    verify(root,pin,plan,packets,tokenizer)
            job,packet = plan["jobs"][0],packets[0]
            for key,value in [("reused_tokens",30661),("kv_bits",16),("grouped_prefill",True),
                              ("token_ids",[1]*63),("kv_allocated_bytes",0),("ttft_s",-1),("decode_tps",1)]:
                broken = deepcopy(initial)
                broken["rows"][1][key] = value
                path.write_bytes(encode(broken))
                with self.subTest(key=key), self.assertRaises(Invalid):
                    verify(root,pin,plan,packets,tokenizer)
            obj = reply(job,packet)
            obj["independent"][-1]["token_ids"][-1] = 151645
            obj["independent"][-1]["text"] = tokenizer.decode(obj["independent"][-1]["token_ids"])
            changed = dict(initial,**api["compact"](tokenizer,encode(obj),job,packet))
            path.write_bytes(encode(changed))
            with self.assertRaisesRegex(Invalid,"original output drift"):
                verify(root,pin,plan,packets,tokenizer)
            obj["independent"][0]["prompt_ids"] = obj["prompt_ids"]
            with self.assertRaises(Invalid):
                api["compact"](tokenizer,encode(obj),job,packet)
            path.write_bytes(encode(initial))
            with self.assertRaises(Invalid):
                verify(root,"a"*64,plan,packets,tokenizer)
            (root/"03.attempt.json").unlink()
            with self.assertRaises(Invalid):
                verify(root,pin,plan,packets,tokenizer)

    def test_stock_command_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli,model = root/"dummy",root/"model"
            pin = api["plan_hash"](plan)
            write(root/"plan.json",plan)
            invoked = []
            def file_hash(path):
                if path==cli:
                    return api["CLI"]
                return plan["profile"][path.name] if path.parent==model else api["file_hash"](path)
            def execute(command,folder):
                self.assertEqual(folder,model)
                self.assertEqual(command[:2],[cli,"probe"])
                self.assertEqual(command[3:-4:2],["--independent-ids"]*9)
                self.assertEqual(command[-4:],["--kv-bits","4","--max-tokens","64"])
                invoked.extend(command[2:-4:2])
                self.assertEqual([file_hash(p) for p in invoked],[t["prompt_sha256"] for t in plan["jobs"][0]["turns"]])
                return encode(reply(plan["jobs"][0],packets[0])),clocks(0,1000)
            call = api["run"]
            with patch.dict(call.__globals__,host=lambda:api["HOST"],execute=execute,file_hash=file_hash), \
                    patch.dict(os.environ,OS_CORE_QUEUE="1"):
                call(root,pin,plan,packets,tokenizer,0,cli,model)
                self.assertTrue(all(not p.exists() for p in invoked))
                with self.assertRaises(Invalid):
                    call(root,pin,plan,packets,tokenizer,0,cli,model)
                self.assertEqual(len(invoked),10)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--wording",type=Path)
    args = p.parse_args()
    tokenizer = api["Q"]["WORK"]["tokenizer"](args.tokenizer)
    plan,packets = api["prepare"](tokenizer,args.wording)
    unittest.main(argv=[__file__])
