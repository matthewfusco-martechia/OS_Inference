"""Synthetic CPU tests, including mocked collection with the prepared prompt IDs."""
from argparse import ArgumentParser
from copy import deepcopy
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


api = runpy.run_path(str(Path(__file__).with_name("crossover.py")))
encode = api["encode"]


def ids(text):
    prompt = study.tok.encode(text,add_special_tokens=False).ids
    return prompt+[151645]*(64-len(prompt))


def outputs():
    return [ids(j["expected"]) for j in study.plan["jobs"]]


def response(i,answer):
    job = study.plan["jobs"][i]
    capacity = 33792 if job["n"]==32704 else 9728
    return dict(study.r["STATIC"],kv_allocated_bytes=capacity*46080,reused_tokens=0,
                prompt_ids=study.prompts[i],token_ids=answer,text=study.tok.decode(answer),
                ttft_s=1.,first_text_s=1.01,decode_tps=63.,phys_footprint_peak_bytes=1024,resident_bytes=512)


def timing(i):
    return dict(started=i*10+1,ended=i*10+5,elapsed_s=4.,swapouts=0,
                power_start="AC Power",power_end="AC Power")


def simulate(root,answers):
    study.init(root)
    for i,row in enumerate(answers):
        original = response(i,row)
        checksum = api["stamp"](original)
        del original["text"],original["prompt_ids"]
        attempt = dict(index=i,plan=study.pin)
        study.r["write"](root/f"{i:02}.attempt.json",attempt)
        study.r["write"](root/f"{i:02}.result.json",dict(attempt,host=study.r["HOST"],binary=study.r["CLI"],
            profile=api["stamp"](study.plan["profile"]),**timing(i),normalized_sha256=checksum,rows=[original]))


class Crossover(unittest.TestCase):
    def test_exact_pairing(self):
        jobs = study.plan["jobs"]
        self.assertEqual(len(set(x["prompt_sha256"] for x in jobs)),20)
        self.assertEqual([x["n"] for x in jobs],[8192]*2+[32704]*16+[8192]*2)
        self.assertEqual(len({k for d in study.docs.values() for k in d["physical_codes"]}),48)
        for j in range(4):
            self.assertEqual({(k["layout"],k["role"]) for k in jobs[2+j:18:4]},
                             {(name,role) for name in api["LABELS"] for role in api["ROLES"]})
        for key,doc in study.docs.items():
            index = {(j["layout"],j["role"]):j for j in jobs if j["document"]==key}
            n = doc["n"]
            for role in (["target"] if n==8192 else ["target","neighbor"]):
                elm,ash = (index[label,role] for label in ("Elm","Ash"))
                self.assertEqual(elm["expected"],ash["expected"])
                a,b = study.prompts[elm["index"]],study.prompts[ash["index"]]
                sites = [doc["starts"][doc["slot"]]+3]+([n-25] if role=="target" else [])
                self.assertEqual([i for i,(v,w) in enumerate(zip(a,b,strict=True)) if v!=w],sites)
                self.assertEqual([a[p] for p in sites],[64229]*len(sites))
                self.assertEqual([b[p] for p in sites],[14595]*len(sites))
                if role=="neighbor":
                    self.assertEqual(elm["station"],"Hazel")
                    self.assertEqual(ash["station"],"Hazel")
                    self.assertEqual(a[-48:],b[-48:])
                for offset in (0,doc["starts"][doc["slot"]]+8,doc["starts"][7-doc["slot"]]+3,n-2):
                    bad = b.copy()
                    bad[offset] += 1
                    with self.assertRaises(ValueError):
                        api["paired"](a,bad,n,doc["slot"],role)

    def test_scoring_and_units(self):
        rows = outputs()
        rows[2] = ids("852793")
        rows[3] = ids("Code: 718255")
        rows[6] = ids("000000")
        rows[11] = ids("")
        rows[12] = ids("224821 278506")
        rows[14][-1] = 12
        rows[18] = ids("889838")
        result = study.score(rows)
        self.assertEqual(result["target"]["outcomes"],dict(ash_only=1,elm_only=1,both=1,neither=1))
        self.assertEqual(result["target"]["bare_maple_by_layout"],{"Elm":1,"Ash":0})
        self.assertEqual(result["target"]["ash_minus_elm"],0)
        self.assertEqual(result["neighbor"]["ash_minus_elm"],1)
        self.assertEqual(result["neighbor"]["visible_changes"],1)
        self.assertEqual(result["neighbor"]["full_id_changes"],2)
        self.assertEqual(result["neighbor"]["documents"],4)
        self.assertEqual(result["documents"][0]["neighbor"]["Elm"]["kind"],"target")
        self.assertFalse(result["documents"][0]["neighbor"]["Elm"]["exact"])
        self.assertEqual(result["documents"][2]["target"]["Elm"]["kind"],"empty")
        self.assertEqual(result["documents"][2]["target"]["Ash"]["kind"],"multiple_runs")
        self.assertEqual(result["anchors"][1]["target"]["Ash"]["region"],"middle")
        self.assertFalse(result["release_qualified"])

    def test_collector_no_device(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"trial"
            cli,model = Path(tmp)/"fake",Path(tmp)/"weights"
            pin = study.init(root)
            mock_answers = outputs()
            def execute(cmd,folder):
                self.assertEqual(folder,model)
                self.assertEqual(cmd[:2],[cli,"probe"])
                self.assertEqual(cmd[3:],["--kv-bits","4","--max-tokens","64"])
                self.assertEqual(cmd[2].read_bytes(),encode(study.prompts[0]))
                self.assertTrue((root/"00.attempt.json").is_file())
                return encode(response(0,mock_answers[0])),timing(0)
            normal = study.r["file_hash"]
            def check_hash(path):
                if path==cli:
                    return study.r["CLI"]
                if path.parent==model:
                    return study.plan["profile"][path.name]
                return normal(path)
            updates = dict(host=lambda:study.r["HOST"],file_hash=check_hash,execute=execute)
            with patch.dict(study.r,updates),patch.dict(os.environ,OS_CORE_QUEUE="1",OS_LOCAL_M5_QUEUE="1"):
                with self.assertRaises(ValueError):
                    study.run(root,pin,1,cli,model)
                study.run(root,pin,0,cli,model)
                with self.assertRaises(ValueError):
                    study.run(root,pin,0,cli,model)
            self.assertEqual(study.verify(root,pin,1)[0],[mock_answers[0]])
            with self.assertRaises(ValueError):
                study.seal(root,Path(tmp)/"partial",pin)

    def test_package_and_corruption(self):
        with TemporaryDirectory() as tmp:
            root,archive = Path(tmp)/"trial",Path(tmp)/"archive"
            simulate(root,outputs())
            stamp = study.seal(root,archive,study.pin)
            report = study.replay(archive,stamp)
            self.assertEqual(report["target"]["outcomes"]["both"],4)
            self.assertEqual(report["neighbor"]["outcomes"]["both"],4)
            for path in (archive/"records").glob("*.result.json"):
                self.assertNotIn(b'"prompt_ids"',path.read_bytes())
                self.assertNotIn(b'"text"',path.read_bytes())
            with self.assertRaises(ValueError):
                study.replay(archive,"0"*64)
            (archive/"verified.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                study.replay(archive,stamp)
            path = root/"02.result.json"
            obj = study.r["parse"](path.read_bytes())
            for wrong in (dict(index=1),dict(ended=21),dict(started=1),dict(binary="f"*64),dict(hidden=True),
                          dict(swapouts=1),dict(power_end="Battery Power"),dict(normalized_sha256="a"*64)):
                path.write_bytes(encode(dict(obj,**wrong))+b"\n")
                with self.assertRaises(ValueError):
                    study.verify(root,study.pin)
            for wrong in (dict(kv_bits=8),dict(kv_allocated_bytes=9728*46080),dict(reused_tokens=30660),
                          dict(token_ids=[0]*63),dict(resident_bytes=0),dict(text="untrusted")):
                bad = deepcopy(obj)
                bad["rows"][0].update(wrong)
                path.write_bytes(encode(bad)+b"\n")
                with self.assertRaises(ValueError):
                    study.verify(root,study.pin)
            obj["rows"][0]["token_ids"][-1] = 123
            path.write_bytes(encode(obj)+b"\n")
            with self.assertRaisesRegex(ValueError,"CLI digest"):
                study.verify(root,study.pin)
            path.unlink()
            with self.assertRaises(ValueError):
                study.verify(root,study.pin)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo",type=Path,default=api["ROOT"])
    parser.add_argument("--tokenizer",type=Path,required=True)
    args = parser.parse_args()
    study = api["Study"](args.repo,args.tokenizer)
    unittest.main(argv=[__file__])
