"""Red-team the layer preemption report using synthetic boundary receipts."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import json
import runpy
import tempfile
import unittest

here = Path(__file__).resolve().parent
layer = runpy.run_path(str(here/"layer_chat.py"))
prev = runpy.run_path(str(here/"chat_test.py"))
rrows, wrows, emit = (prev[k] for k in ("read_rows", "write_rows", "emit"))


def setUpModule():
    global tok, index
    env = prev["fixture"].__globals__
    env["TOKENIZER"] = TOKENIZER
    prev["setUpModule"]()
    tok, index = env["tok"], env["index"]


def create(root):
    controls, folders = prev["fixture"](root, 8192)
    source, = folders
    plan = json.loads((source/"plan.json").read_bytes())
    out = []
    for phase, matrix in layer["orders"].items():
        folder = root / ("8192-"+phase)
        folder.mkdir()
        out.append(folder)
        (folder/"plan.json").write_bytes(emit(dict(plan, phase=phase, schedule=matrix)))
        rows = []
        for i, (route, *names) in enumerate(matrix):
            exp = route == "chat-layer"
            alt = "chat-yield" if exp else route
            old = next(j for j,(r,*_) in enumerate(plan["schedule"]) if alt == r)
            trace = json.loads((source/f"{source.name}-{old:02}.trace.json").read_bytes())
            stem = f"{folder.name}-{i:02}"
            (folder/f"{stem}.trace.json").write_bytes(emit(dict(trace,command=[route,*names])))
            for r in rrows(source):
                if r["route"] != alt:
                    continue
                r.update(run=f"{stem}-{r['sequence']}",route=route)
                if exp and r["case"]=="ticket":
                    prev["events"](r,.25,.48,1.90)
                    polls = [dict(completed_layers=2*j,kv_layers=2*j+1,ready_s=t)
                             for j,t in enumerate((.1,.2,.25),1)]
                    r.update(layer=6,boundary=0,layer_events=polls,paused_bytes=401080320,resumed_s=1.94)
                rows.append(r)
        wrows(folder,rows)
    return controls, out


class TestLayer(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.control,self.folders = create(Path(scratch.name))
        for d, name, result in ((layer["work"],"tokenizer",tok),(layer["verify"],"fixture",index)):
            undo = patch.dict(d, {name:lambda *args, result=result:result})
            undo.start()
            self.addCleanup(undo.stop)

    def runCheck(self, pin=None):
        return layer["replay"](self.control,self.folders,TOKENIZER,pin)

    def test_screen_and_pin(self):
        report = self.runCheck()
        self.assertEqual((report["matched_ids"],report["matching_caches"]),(896,14))
        self.assertEqual(report["orders_pending"],[])
        self.assertTrue(all(t["correct"]==t["tasks"] for t in report["trials"]))
        self.assertFalse(report["release_qualified"])
        self.assertEqual(report,self.runCheck(report["evidence_sha256"]))
        with self.assertRaises(ValueError):
            self.runCheck("0"*64)
        self.folders.pop()
        self.assertEqual(self.runCheck()["orders_pending"],["layer-reverse"])

    def test_unsubstantiated_yield(self):
        folder = self.folders[0]
        original = (folder/"results.jsonl").read_bytes()
        cases = [(None,dict(layer=4)),(None,dict(boundary=2048)),(None,dict(paused_bytes=0)),
                 (None,dict(resumed_s=1)),(None,dict(resumed_s=3)),(None,dict(layer_events=[])),
                 (None,dict(arrived_s=.16)),(0,dict(ready_s=-.1)),(1,dict(ready_s=.05)),
                 (1,dict(ready_s=.25)), (1,dict(kv_layers=6)),(1,dict(completed_layers=6)),
                 (2,dict(ready_s=.24)),(2,dict(ready_s=.26)),(2,dict(completed_layers=True))]
        for i,what in cases:
            with self.subTest(i=i,**what), self.assertRaises(ValueError):
                (folder/"results.jsonl").write_bytes(original)
                rows = rrows(folder)
                row = rows[-1]
                if i is not None:
                    row = row["layer_events"][i]
                row.update(what)
                wrows(folder,rows)
                self.runCheck()
        (folder/"results.jsonl").write_bytes(original)
        rows = rrows(folder)
        prev["events"](rows[-1],.26,.48,1.9)
        wrows(folder,rows)
        with self.assertRaises(ValueError):
            self.runCheck()

    def test_all_three_caches_and_predictions(self):
        folder = self.folders[0]
        original = (folder/"results.jsonl").read_bytes()
        for i in (-1,-2,-3):
            for key in ("cache_sha256","ids","prompt_sha256","reused","allocated_bytes"):
                with self.subTest(i=i,key=key), self.assertRaises(ValueError):
                    (folder/"results.jsonl").write_bytes(original)
                    rows = rrows(folder)
                    if key=="ids":
                        rows[i]["ids"][-1] += 1
                    else:
                        rows[i][key] = "9"*64 if key.endswith("sha256") else 9
                    wrows(folder,rows)
                    self.runCheck()


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
