"""CPU only. Optional --parent PATH reads two frozen Swift text files in memory."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import re
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE/"lookahead.py"))
gen, encode, digest = (study[k] for k in ("gen","encode","digest"))
cases = study["CASES"]
names = study["METHODS"]
parent = None


def fixture():
    results = []
    for pos, geo in cases:
        n, start, m = (pos[k] for k in ("n","start","m"))
        # Make the short path artificially slow. It cannot affect the gate.
        durations = [100, 90 if n==32704 else 200]
        results.append(dict(pos,**geo,phase="full",source=study["SOURCE"],unsupported_checks=13,
            kv_words=(start+m)*2048,short_fallback_words=geo["values"] if n==8192 else 0,
            device="Apple M5 Pro",ram_bytes=48<<30,methods=names,
            warmup_bf16_diff_count=dict.fromkeys(names,0),warmup_nonfinite_count=dict.fromkeys(names,0),
            mlx_active_before=[111]*16,mlx_peak_active=[222]*16,
            trials=[dict(method=names[i],ns=durations[i],bf16_diff_count=0,nonfinite_count=0,
                         mlx_peak_growth_bytes=111) for i in study["ORDER"]]))
    return results


def records(rows,pin):
    raw = b"".join(json.dumps(r).encode()+b"\n" for r in rows)
    clock = dict(registration=pin,elapsed_ns=1000000,wall_ns=1000100,start_power="AC Power",
                 end_power="AC Power",swapouts=0,samples_sha256=digest(raw))
    return raw,clock


def validate(rows):
    return study["summarize"](*records(rows,"a"*64),"a"*64)


class LookaheadTest(unittest.TestCase):
    def test_complete_visible_and_masked_ranges(self):
        remainders = set()
        for pos,_ in cases:
            start, m = pos["start"],pos["m"]
            end = start+m
            remainders.add(end % 32)
            for q in range(0,m,64):
                limit = min((end+31)//32,(start+q+95)//32)
                visible = min(limit,(q+start)//32,end//32)
                self.assertEqual(limit,(start+min(q+64,m)+31)//32)
                self.assertLessEqual(visible*32,start+q)
                self.assertLess(start+q,(visible+1)*32)
                # Independent score read order and PV consumption order.
                blocks = list(range(visible))
                reads = ([0] if visible else [])+[i+1 for i in range(visible-1)]
                used = list(range(visible-1))+([visible-1] if visible else [])
                self.assertEqual((reads,used),(blocks,blocks))
                self.assertLess((reads[-1]+1)*32-1,end)
                self.assertEqual(used+list(range(visible,limit)),list(range(limit)))
        self.assertEqual(remainders,{0,4,8,12,16,20,24,28,31})

    def test_equal_threshold_and_pair_coverage(self):
        rows = fixture()
        info = validate(rows)
        self.assertTrue(info["advance_to_first_reads"])
        self.assertFalse(info["eligible_for_release"])
        self.assertEqual((info["pairs"],info["trials"]),(144,288))
        self.assertEqual(info["attention_words_per_pass"],188426240)
        self.assertEqual(info["short_fallback_words"],(2048+2048+2047)*5120)
        self.assertEqual(info["kv_words"],602869760)
        self.assertEqual(study["ROUNDS"].count([0,1]),4)
        self.assertEqual(study["ROUNDS"].count([1,0]),4)
        # Move the second middle sample by one ns. A partial long result
        # cannot be rescued by any number of improved short results.
        chosen = [t for t in rows[-1]["trials"] if t["method"]=="lookahead"]
        for t in chosen[4:]:
            t["ns"] += 1
        self.assertFalse(validate(rows)["advance_to_first_reads"])

    def test_short_long_and_warmup_numerics(self):
        for edit in [lambda r:r[0]["trials"][0].update(bf16_diff_count=1),
                     lambda r:r[1]["trials"][-1].update(nonfinite_count=1),
                     lambda r:r[3]["warmup_nonfinite_count"].update(lookahead=1),
                     lambda r:r[-1]["warmup_bf16_diff_count"].update(resident=7)]:
            rows = fixture()
            edit(rows)
            report = validate(rows)
            self.assertFalse(report["exact"])
            self.assertFalse(report["advance_to_first_reads"])
            self.assertEqual(len(report["failures"]),1)

    def test_invalid_data(self):
        for edit in [lambda r:r.pop(), lambda r:r.reverse(), lambda r:r[2].update(source="a"*64),
                     lambda r:r[1].update(short_fallback_words=0), lambda r:r[0].update(unsupported_checks=12),
                     lambda r:r[3].update(kv_words=1),lambda r:r[4].update(seed=0),
                     lambda r:r[5].update(capacity=32704),lambda r:r[6]["trials"].pop(),
                     lambda r:r[7]["trials"].append(r[7]["trials"].pop(0)),
                     lambda r:r[8]["trials"][0].update(method="lookahead"),
                     lambda r:r[9]["trials"][1].update(ns=True),
                     lambda r:r[10]["trials"][1].update(ns=10**8),
                     lambda r:r[11]["trials"][1].update(nonfinite_count=False),
                     lambda r:r[-1]["trials"][1].update(mlx_peak_growth_bytes=0)]:
            rows = fixture()
            edit(rows)
            with self.assertRaises(ValueError):
                validate(rows)
        pin = "4"*64
        raw, clock = records(fixture(),pin)
        for changes in [dict(swapouts=1),dict(swapouts=False),dict(end_power="Battery Power"),
                        dict(wall_ns=999999999),dict(registration="5"*64),dict(samples_sha256=pin)]:
            with self.assertRaises(ValueError):
                study["summarize"](raw,dict(clock,**changes),pin)
        bad = raw.replace(b'{"n":',b'{"n": 8192, "n":',1)
        with self.assertRaises(ValueError):
            study["summarize"](bad,dict(clock,samples_sha256=digest(bad)),pin)

    def test_source_and_registered_replay(self):
        if parent is None:
            self.skipTest("Use --parent sourcem5attnl to check source and replay pins")
        files = study["generated"](parent)
        extra = files["M5LookaheadSource.swift"].decode()
        control = files[gen["HEADER"]].decode()
        edge = gen["EDGE"]
        self.assertEqual(control[control.index(edge):],extra[extra.index(edge):])
        self.assertEqual(extra.count("kb + 1 < visible"),1)
        self.assertEqual(extra.count("nextK = denseK + (kb + 1)"),1)
        self.assertEqual(extra.count("Stile.elems()[ii] = nextScore.elems()[ii]"),1)
        self.assertEqual(extra.count("nextScore.clear()"),1)
        issued = re.findall(r"const short keyPart = (.*?);",extra)
        self.assertEqual(issued,["0","1","2","3","4 + id / 2"])
        ids = list(map(int,issued[:-1]))+[4+i//2 for i in range(0,8,2)]
        self.assertEqual(ids,list(range(8)))
        self.assertIn(b"M5AttentionNext.convert(mode,",files["M5Lookahead.swift"])
        for key in gen["BASE"]:
            self.assertEqual(files[key],(parent/key).read_bytes())
        manifest = json.loads(files["manifest.json"])
        plan = study["layout"](manifest,"b"*64,study["OBJECTS"])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            root = out/"records"
            root.mkdir()
            pin = digest(encode(plan))
            raw,clock = records(fixture(),pin)
            (root/"plan.json").write_bytes(encode(plan))
            (root/"samples.jsonl").write_bytes(raw)
            (root/"clock.json").write_bytes(encode(clock))
            result = study["replay"](out,pin)
            self.assertTrue(result["advance_to_first_reads"])
            self.assertEqual(result,study["replay"](out,pin,result["evidence_sha256"]))
            for p,e in [(pin,"1"*64),("2"*64,None)]:
                with self.assertRaises(ValueError):
                    study["replay"](out,p,e)
            changed = deepcopy(plan)
            changed["gate"]["minimum_pct"] = 5
            (root/"plan.json").write_bytes(encode(changed))
            with self.assertRaises(ValueError):
                study["replay"](out,digest(encode(changed)))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    parent = parser.parse_args().parent
    unittest.main(argv=["test_lookahead.py"])
