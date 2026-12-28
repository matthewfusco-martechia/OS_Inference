"""Protect the synthetic tail-latency registration, event ordering and scoring."""
from argparse import ArgumentParser
from pathlib import Path
import json
import itertools
import runpy
import tempfile
import unittest
from unittest.mock import patch

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"arrivals.py"))
pilot = runpy.run_path(str(here/"layer_chat_test.py"))
emit, rrows, wrows = (pilot[k] for k in ("emit","rrows","wrows"))


def setUpModule():
    global tok, index
    env = pilot["create"].__globals__
    env["TOKENIZER"] = TOKENIZER
    pilot["setUpModule"]()
    tok,index = env["tok"],env["index"]


def fake(root,phases):
    control, (source,_) = pilot["create"](root)
    sample = json.loads((source/"plan.json").read_bytes())
    for f in control.glob("*.trace.json"):
        t = json.loads(f.read_bytes())
        t.update(power_start="AC Power",power_end="AC Power",attempted=1,missed=[])
        f.write_bytes(emit(t))
    result = []
    for phase in phases:
        out = root/("8192-"+phase)
        out.mkdir()
        result.append(out)
        specs = api["commands"](phase)
        (out/"plan.json").write_bytes(emit(dict(sample,phase=phase,schedule=specs)))
        rows = []
        for i,spec in enumerate(specs):
            route = spec[0]
            prior = next(k for k,v in enumerate(sample["schedule"]) if v[0]==route)
            trace = json.loads((source/f"{source.name}-{prior:02}.trace.json").read_bytes())
            trace.update(command=spec, power_start="AC Power",power_end="AC Power",attempted=1,missed=[])
            stem = f"{out.name}-{i:02}"
            (out/f"{stem}.trace.json").write_bytes(emit(trace))
            for r in rrows(source):
                if r["route"]!=route:
                    continue
                r["run"]=f"{stem}-{r['sequence']}"
                if r["case"]=="ticket":
                    start = .02
                    if len(spec)>2:
                        arrival = int(spec[-1].split("/")[0].split("-")[1])/1000
                        r["arrived_s"] = arrival
                        start = 1.82
                        if route=="chat-layer":
                            step = 1 if "/layer1/" in spec[-1] else 2
                            start = arrival+step*.01
                            r.update(layer=step*2,layer_events=[
                                dict(completed_layers=step,kv_layers=step+1,ready_s=arrival-.01),
                                dict(completed_layers=2*step,kv_layers=2*step+1,ready_s=start)],resumed_s=start+.6)
                    pilot["prev"]["events"](r,start,start+.15,start+.45)
                rows.append(r)
        wrows(out,rows)
    return control,result


class Study(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for d,name,ret in ((api["work"],"tokenizer",tok),(api["verify"],"fixture",index)):
            change = patch.dict(d,{name:lambda *args,ret=ret:ret})
            change.start()
            self.addCleanup(change.stop)

    def test_balance(self):
        data = api["plans"]
        for method in ("one","two"):
            times = []
            for j in range(10):
                block = data[f"{method}-{j}"]
                self.assertEqual(len(block),20)
                self.assertEqual(sum(m=="alone" for m,_ in block[::2]),5)
                for a,b in zip(block[::2],block[1::2],strict=True):
                    self.assertEqual(a[1],b[1])
                    self.assertEqual({a[0],b[0]},{method,"alone"})
                    times.append(a[1])
            self.assertEqual(len(set(times)),100)
            self.assertTrue(50<=min(times)<max(times)<=1450)
            self.assertFalse(set(times)&set(api["cohort"]))
        for a,b in itertools.combinations(api["modes"],2):
            self.assertEqual(sum(r.index(a)<r.index(b) for r in api["rotations"]),3)
        self.assertEqual(api["quantile95"](list(range(1,101))),95)

    def test_screen(self):
        c,folders = fake(self.root,[f"screen-{i}" for i in range(6)])
        run = lambda pin=None:api["replay"](c,folders,TOKENIZER,pin)
        x = run()
        self.assertEqual(x["pending"],[])
        self.assertEqual(x["matched_ids"],6*10*64)
        self.assertEqual(x["decision"]["selected"],"one")
        self.assertIsNone(x["results"]["one"]["p95_s"])
        self.assertEqual(x,run(x["evidence_sha256"]))
        with self.assertRaises(ValueError):
            run("f"*64)
        folders.pop()
        self.assertFalse(run()["decision"]["eligible"])

    def test_early_late_or_private(self):
        c,folders = fake(self.root,["screen-0"])
        out = folders[0]
        original = rrows(out)
        run = lambda:api["replay"](c,folders,TOKENIZER)
        run()
        for idx,key,value in ((-1,"layer",4),(-1,"started_s",.06),(-1,"queue_s",0),
                              (-1,"arrival_s",.26),(-1,"arrived_s",.062),(-1,"paused_bytes",1),
                              (-1,"resumed_s",5),(-2,"reused",0),(-3,"cache_sha256","0"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                change = [dict(r) for r in original]
                change[idx][key] = value
                wrows(out,change)
                run()
        for index,changes in ((0,dict(ready_s=.061)),(1,dict(completed_layers=3)),(0,dict(kv_layers=True))):
            with self.subTest(change=changes), self.assertRaises(ValueError):
                change = json.loads(json.dumps(original))
                change[-1]["layer_events"][index].update(changes)
                wrows(out,change)
                run()
        original[-1]["ids"][-1] += 1
        wrows(out,original)
        with self.assertRaises(ValueError):
            run()

    def test_confirmation(self):
        c,folders = fake(self.root,[f"one-{i}" for i in range(10)])
        metrics = api["replay"](c,folders,TOKENIZER)
        self.assertEqual(metrics["matched_ids"],400*64)
        self.assertEqual(metrics["results"]["alone"]["n"],100)
        self.assertEqual(len(metrics["decision"]["sensitivity"]),10)
        self.assertTrue(metrics["decision"]["p95_gate"])
        self.assertFalse(metrics["release_qualified"])
        metrics = api["replay"](c,folders[:-1],TOKENIZER)
        self.assertIsNone(metrics["decision"]["p95_gate"])
        self.assertIsNone(metrics["results"]["one"]["p95_s"])


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer",required=True,type=Path)
    TOKENIZER = ap.parse_args().tokenizer
    unittest.main(argv=[__file__])
