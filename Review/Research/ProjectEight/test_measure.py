"""Counterexample tests only. All derived rows live in temporary directories."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


A = runpy.run_path(str(Path(__file__).with_name("measure.py")))
parse,emit = A["parse"],A["emit"]
BASE = A["BASE"].parent.parent


def setUpModule():
    global tok,spec,meta
    tok = A["S"]["work"]["tokenizer"](TOKENIZER)
    _,meta,manifest = A["S"]["make"](tok)
    spec = A["prepare"](parse((BASE/"plan.json").read_bytes())["binary"],manifest)


def adapt(i):
    mode = A["ORDER"][i]
    old = BASE/("trial-02" if mode=="serial" else "trial-00")
    rows = list(map(parse,(old/"results.jsonl").read_bytes().splitlines()))
    trace = parse((old/"trace.json").read_bytes())
    trace["command"] = spec["schedule"][i]
    for k,r in enumerate(rows):
        r["run"] = f"trial-{i:02}-{k}"
        if mode=="live":
            row = {name:r[name] for name in A["LIVE"]}
            row.update(route="scale-live",allocated_bytes=9728*46080)
            rows[k] = row
    return rows,trace


class Measure(unittest.TestCase):
    def test_reconstruction(self):
        self.assertEqual(A["ORDER"],tuple(reversed(A["ORDER"])))
        for i,mode in enumerate(A["ORDER"]):
            rows,trace = adapt(i)
            t = A["trial"](spec,i,rows,trace,meta,tok)
            self.assertEqual((t["correct"],t["matching_caches"]),(16,16))
            self.assertEqual(t["processed"],131072 if mode=="serial" else 38912)
            self.assertEqual(t["state_count"],{"serial":0,"shared":8,"live":1}[mode])

    def test_identity(self):
        for i in (0,1,2):
            rows,trace = adapt(i)
            for changes in (dict(case="other"),dict(sequence=3),dict(reused=1),dict(allocated_bytes=0),
                            dict(ids=rows[2]["ids"]),dict(cache_sha256=rows[2]["cache_sha256"]),
                            dict(wall_s=0),dict(request_from_spawn_s=.1),dict(visible_s=None)):
                modified = deepcopy(rows)
                modified[1].update(changes)
                with self.assertRaises(ValueError):
                    A["trial"](spec,i,modified,trace,meta,tok)
            with self.assertRaises(ValueError):
                A["trial"](spec,i,rows,dict(trace,swapouts=1),meta,tok)
        rows[-1]["retained_sha256"].pop("0")
        with self.assertRaises(ValueError):
            A["trial"](spec,2,rows,trace,meta,tok)

    def test_thresholds(self):
        base = [dict(route=m,service_s=25 if m=="serial" else 10,retained_bytes=10,correct=16,
                     matching_predictions=1024,matching_caches=16,missed_polls=0,
                     sampled_peak_bytes=11<<30,complete=16) for m in A["ORDER"]]
        self.assertTrue(A["analyze"](base)["continue_screen"])
        for i,change in ((0,dict(service_s=19)),(3,dict(service_s=10.6)),(1,dict(missed_polls=1)),
                         (3,dict(sampled_peak_bytes=12<<30)),(5,dict(correct=15))):
            bad = deepcopy(base)
            bad[i].update(change)
            self.assertFalse(A["analyze"](bad)["continue_screen"])

    def test_pending_input_is_not_a_result(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/"source"
            pin = A["register"](src,spec["binary"],tok)
            with self.assertRaises(ValueError):
                A["load"](src,"f"*64,tok)
            with self.assertRaises(FileExistsError):
                A["register"](src,spec["binary"],tok)
            with self.assertRaises(ValueError):
                A["seal"](src,Path(tmp)/"sealed",pin,tok)
            self.assertFalse((Path(tmp)/"sealed").exists())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--tokenizer",type=Path,required=True)
    TOKENIZER=cli.parse_args().tokenizer
    unittest.main(argv=[__file__])
