"""Light CPU tests. Optional --source and --evidence add read-only pin checks."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"run.py"))
gen,encode,digest = (api[k] for k in ("gen","encode","digest"))
source = evidence = None


def records(rate=60):
    out = []
    for s in api["settings"]()["shapes"]:
        pairs = []
        for m in api["order"]:
            gpu = round(s["useful_ops_per_dispatch"]/1000/(rate if m else 31))
            pairs.append([m,gpu,gpu+1000])
        key = s["name"]
        out.append(dict(name=key,source=api["MSL"],device="Apple M5 Pro",ram_bytes=48<<30,
                        checked_words=22*s["groups"]*4096,dyadic=api["dyadic"](64,s["k"]),
                        mixed=api["ORACLE"][key],trials=pairs))
    return out


def bundle(rows,**changes):
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    times = dict(start_power="AC Power",end_power="AC Power",start_unix=100,end_unix=101,
                 start_uptime_s=7,end_uptime_s=8,swapouts=0,trials_sha256=digest(raw))
    return raw,dict(times,**changes)


def replay(rows,**changes):
    return api["replay"](*bundle(rows,**changes))


class SquareTest(unittest.TestCase):
    def test_mapping_and_step_order(self):
        shared = [((i//16)%64)*32 + (i//1024)*16 + i%16 for i in range(2048)]
        self.assertEqual(sorted(shared),list(range(2048)))
        for method,rows,panels in (("rect",16,2),("square",32,1)):
            output = []
            for group in range(4):
                row = group//(2//panels)*rows
                col = group%(2//panels)*panels*32
                self.assertEqual(rows*panels*32,1024)
                for r in range(row,row+rows):
                    for c in range(col,col+32*panels):
                        output.append(64*r+c)
                for idx in set(range(row,row+rows))|set(range(col,col+32*panels)):
                    order = [shared[(step*64+idx)*16+k] for step in (0,1) for k in range(16)]
                    self.assertEqual(order,list(range(idx*32,idx*32+32)))
            self.assertEqual(sorted(output),list(range(4096)))
            code = gen["kernel"](method)
            inner = code.split("for (uint t = 0; t < steps32; ++t) {\n")[1].split("  }")[0]
            self.assertEqual(inner.strip().splitlines(),[
                ("" if s+j==0 else "    ")+f"op.run(x{s}, w{s}_{j}, sum{j});"
                for s in (0,1) for j in range(panels)])
            self.assertEqual(code.count(".load("),2+2*panels)
            self.assertEqual(code.count(".store("),panels)
            self.assertIn("rows, 32, 16, false, true, true,",code)
            self.assertNotIn("execution_simdgroups<",code)

    def test_stage(self):
        helper = "control stub" if source is None else gen["hot"]["helper"](source)
        files,receipt = gen["generate"](helper)
        if source is not None:
            self.assertEqual(digest(files["hot.metal"]),api["MSL"])
            self.assertEqual(digest(receipt),api["MANIFEST"])
        meta = json.loads(receipt)
        meta["staged"]["hot.metal"]=api["MSL"]
        self.assertEqual(digest(encode(meta)),api["MANIFEST"])
        self.assertEqual(files["hot.metal"].count(b"kernel void "),3)
        self.assertEqual(files["hot.metal"].count(b"HotFrag::mma("),2)
        self.assertIn(b'{"rect","square","helper"}',files["cases.h"])
        self.assertIn(b"execute(2,false,mixed);",files["host.mm"])
        self.assertIn(b"words*(6+times.count)",files["host.mm"])
        self.assertEqual(api["dyadic"](64,5120),
                         "0b80261046b4b66c51cb2e0c198e096eef7af64c94341524cb493ab28e34b144")
        self.assertEqual(api["dyadic"](64,17408),
                         "84fb931ac4e951b852a9e21dc9c1db26c5cac9d5f4e49576b286996ba41d9683")

    def test_decision(self):
        result = replay(records())
        self.assertEqual(result["measurements"],32)
        self.assertEqual(result["checked_words"],230686720)
        self.assertFalse(result["eligible_for_release"])
        for rate,expected in ((44.65,[False,False]),(44.67,[True,False]),
                              (54.48,[True,False]),(54.50,[True,True])):
            info = replay(records(rate))["lengths"]
            self.assertEqual([info[n]["proceed_to_operator_test"] for n in ("8192","32704")],expected)
        changed = deepcopy(result["by_shape"])
        changed["down17408"]["wins"]=5
        self.assertFalse(api["decision"](changed,8192)["proceed_to_operator_test"])
        changed["down17408"]["wins"]=8
        changed["down17408"]["rect"]["median_gpu_ns"]=changed["down17408"]["square"]["median_gpu_ns"]
        self.assertFalse(api["decision"](changed,8192)["proceed_to_operator_test"])

    def test_rejections(self):
        for update in (dict(swapouts=1),dict(swapouts=False),dict(end_unix=102),
                       dict(end_power="Battery Power"),dict(trials_sha256="a"*64)):
            with self.assertRaises(ValueError):
                replay(records(),**update)
        for edit in [lambda d:d.pop(),lambda d:d.reverse(),lambda d:d[1].update(checked_words=1),
                     lambda d:d[0].update(mixed=d[1]["mixed"]),lambda d:d[0].update(dyadic="2"*64),
                     lambda d:d[0].update(source="3"*64),lambda d:d[0]["trials"].pop(),
                     lambda d:d[0]["trials"][0].__setitem__(0,True),
                     lambda d:d[0]["trials"][1].__setitem__(1,0),
                     lambda d:d[0]["trials"][2].__setitem__(2,1),
                     lambda d:d[0]["trials"].append(d[0]["trials"].pop(0))]:
            data = records()
            edit(data)
            with self.assertRaises(ValueError):
                replay(data)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw,times = bundle(records())
            plan = api["layout"]("3"*64)
            pin = digest(encode(plan))
            (root/"plan.json").write_bytes(encode(plan))
            (root/"trials.jsonl").write_bytes(raw)
            (root/"clock.json").write_bytes(encode(times))
            result = api["verify"](root,pin)
            self.assertEqual(result,api["verify"](root,pin,result["evidence_sha256"]))
            with self.assertRaises(ValueError):
                api["verify"](root,pin,"0"*64)
            plan["gate"]["min_wins_per_shape"] = 0
            (root/"plan.json").write_bytes(encode(plan))
            with self.assertRaises(ValueError):
                api["verify"](root,digest(encode(plan)))

    def test_budget_and_prior_oracle(self):
        if evidence is None:
            self.skipTest("Pass --evidence docs/prefill/project-cycle/evidence")
        prior = (evidence/"collective-01/records/trials.jsonl").read_bytes()
        budget = (evidence/"backend-budget.json").read_bytes()
        self.assertEqual((digest(prior),digest(budget)),(api["PRIOR"],api["BUDGET"]))
        for r,s in zip([json.loads(x) for x in prior.splitlines()[:2]],records(),strict=True):
            self.assertEqual([r[k] for k in ("name","mixed","dyadic")],
                             [s[k] for k in ("name","mixed","dyadic")])
        for n,gate in api["CENTI_TOPS"].items():
            b = json.loads(budget)["lengths"][str(n)]
            need = max(b["targets"]["30"]["by_stage"]["projections"]["required_useful_tops"])
            self.assertTrue((gate-1)/100<need<=gate/100)
            self.assertEqual(api["weights"](n),{k:b["proxy_weights"][k] for k in api["ORACLE"]})


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--evidence",type=Path)
    args = parser.parse_args()
    source,evidence = args.source,args.evidence
    unittest.main(argv=["test_square.py"])
