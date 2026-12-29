"""Run with Python only. --parent reads two Swift files for an in-memory regeneration."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE/"panels.py"))
mapping, gen, digest, encode = (study[k] for k in ("mapping","gen","digest","encode"))
PARENT = None


def fixture():
    rows = []
    for pos,geo in study["CASES"]:
        n,start,m = pos["n"],pos["start"],pos["m"]
        arms = ["resident","paired"]
        # The short audit deliberately loses. It must never affect the long gate.
        samples = [dict(method=arms[i],ns=100 if i==0 else 900 if n==8192 else 90,
                        bf16_diff_count=0,nonfinite_count=0,mlx_peak_growth_bytes=123)
                   for i in study["ORDER"]]
        rows.append(dict(pos,**geo,phase="full",device="Apple M5 Pro",ram_bytes=48<<30,
                         methods=arms,source=study["SOURCE"],unsupported_checks=18,
                         kv_words=(start+m)*2048,short_fallback_words=geo["values"] if n==8192 else 0,
                         warmup_bf16_diff_count=dict.fromkeys(arms,0),
                         warmup_nonfinite_count=dict.fromkeys(arms,0),
                         mlx_active_before=[100]*16,mlx_peak_active=[223]*16,trials=samples))
    return rows


def pack(rows,pin):
    raw = b"".join(json.dumps(x).encode()+b"\n" for x in rows)
    clock = dict(registration=pin,start_power="AC Power",end_power="AC Power",swapouts=0,
                 elapsed_ns=1_000_000,wall_ns=1_000_001,samples_sha256=digest(raw))
    return raw,clock


def evaluate(rows):
    return study["summarize"](*pack(rows,"3"*64),"3"*64)


class Paired(unittest.TestCase):
    def test_counts(self):
        proof = study["PROOF"]
        self.assertEqual(proof["output_words"],188426240)
        self.assertEqual(proof["kv_words"],602869760)
        self.assertEqual(proof["seams"],list(range(0,32,4)))
        self.assertEqual(proof["long_qkv_bytes"],[26730140436480,16750442342400])
        c = proof["long_counts"]
        self.assertEqual(c["full_slabs"],405500160)
        self.assertEqual(c["full_past_slabs"],382287360)
        self.assertEqual(c["edge_slabs"],2193360)
        self.assertEqual(c["paired_group_barriers"]-c["plain_group_barriers"],
                         c["groups"]+c["edge_slabs"])
        self.assertEqual([sum(proof["lane_word_equivalents"][k].values())
                          for k in ("resident","paired")],[124,212])
        self.assertGreater(proof["proxy_at_gate"]["required"]["60"],1)
        self.assertAlmostEqual(proof["proxy_at_gate"]["saved_s"],1.594926,places=6)

    def test_corrupt_lane_and_schedule(self):
        coord = mapping["fragment"]
        for f in (lambda l,i:coord(l^1,i),lambda l,i:coord(l,i^4),lambda l,i:coord(l,i)[::-1]):
            with self.assertRaises(ValueError):
                mapping["verify_fragment"](f)
        shape = mapping["shape"]
        tail = list(mapping["cases"]())[-1]
        for change in (lambda sg,panel:16*sg,lambda sg,panel:(sg*2+1-panel)*16,
                       lambda sg,panel:32*sg+16*panel+1):
            with self.assertRaises(ValueError):
                shape(*tail,offset=change)
        for i in range(4):
            bad = list(tail)
            bad[i] += 1
            with self.assertRaises(ValueError):
                shape(*bad)
        for a,b in ((1,0),(-1,0),(0,-1),(0,1)):
            with self.assertRaises(ValueError):
                shape(*tail,limits=lambda start,m,q:((start+q)//32+a,(start+q+95)//32+b))

    def test_mask_and_word_offsets(self):
        # Directly walk the old and new K16 operands, including the
        # streamed panel's zero-filled rows in each of the four widths.
        for m in (2048,2047,2044,2043):
            start = 64*31
            seen = set()
            for band in range(4):
                sg,second = divmod(band,2)
                base = start+mapping["panel"](sg,second)
                for k in range(8):
                    for lane in range(32):
                        for slot in range(8):
                            r,c = mapping["fragment"](lane,slot)
                            oldrow = start+16*band+r
                            before = oldrow*5120+16*k+c if oldrow<m else None
                            after = (base*5120+16*k)+r*5120+c if r<m-base else None
                            self.assertEqual(before,after)
                            if after is not None:
                                self.assertLess(after+39*128,m*5120)
                                seen.add(after)
            self.assertEqual(len(seen),(m-start)*128)
        for n,start,m,capacity in mapping["cases"]():
            for q in (0,64,1984):
                v,l = mapping["bounds"](start,m,q)
                for r in range(q,min(q+64,m)):
                    live = [s for s in range(v*32,l*32) if s<start+m and r+start>=s]
                    self.assertEqual(live,list(range(v*32,r+start+1)))

    def test_threshold(self):
        rows = fixture()
        good = evaluate(rows)
        self.assertTrue(good["advance_to_first_reads"])
        self.assertFalse(good["eligible_for_release"])
        self.assertEqual(good["long_totals"]["saved_pct"],10)
        self.assertEqual(good["short_fallback_words"],6143*5120)
        self.assertEqual((good["trials"],good["pairs"]),(288,144))
        self.assertEqual(study["ORDER"],(0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0))
        for t in rows[-1]["trials"]:
            if t["method"]=="paired":
                t["ns"] += 1
        self.assertFalse(evaluate(rows)["advance_to_first_reads"])
        for first in (0,1):
            rows = fixture()
            for row in rows[3:]:
                for i,order in enumerate(study["ROUNDS"]):
                    row["trials"][2*i+order.index(1)]["ns"] = 100 if order[0]==first else 60
            result = evaluate(rows)
            self.assertEqual(result["long_totals"]["saved_pct"],20)
            self.assertFalse(result["advance_to_first_reads"])
            self.assertIsNone(result["proxy_if_proportional"])

    def test_hard_stops(self):
        for change in (lambda r:r[0]["trials"][0].update(nonfinite_count=1),
                       lambda r:r[-1]["trials"][-1].update(bf16_diff_count=1),
                       lambda r:r[2]["warmup_bf16_diff_count"].update(paired=1),
                       lambda r:r[3]["warmup_nonfinite_count"].update(resident=2)):
            rows = fixture()
            change(rows)
            result = evaluate(rows)
            self.assertFalse(result["advance_to_first_reads"])
            self.assertFalse(result["exact"])
            self.assertEqual(len(result["failures"]),1)
        rows = fixture()
        rows[-1]["mlx_active_before"][1] = (12<<30)-123
        rows[-1]["mlx_peak_active"][1] = 12<<30
        self.assertFalse(evaluate(rows)["advance_to_first_reads"])

    def test_evidence_mutations(self):
        for change in (lambda x:x.pop(),lambda x:x.reverse(),lambda x:x[0].update(short_fallback_words=0),
                       lambda x:x[4].update(source="1"*64),lambda x:x[1].update(kv_words=0),
                       lambda x:x[-1].update(unsupported_checks=17),lambda x:x[9].update(capacity=32768),
                       lambda x:x[1]["trials"].pop(),lambda x:x[2]["trials"][1].update(ns=True),
                       lambda x:x[7]["trials"].insert(1,x[7]["trials"].pop(0)),
                       lambda x:x[8]["trials"][1].update(mlx_peak_growth_bytes=0)):
            rows = fixture()
            change(rows)
            with self.assertRaises(ValueError):
                evaluate(rows)
        pin = "5"*64
        raw,clock = pack(fixture(),pin)
        for edit in (dict(swapouts=1),dict(end_power="Battery Power"),dict(wall_ns=9999999999),
                     dict(elapsed_ns=100),dict(samples_sha256=pin)):
            with self.assertRaises(ValueError):
                study["summarize"](raw,dict(clock,**edit),pin)
        bad = raw.replace(b'"seed":',b'"seed": 0, "seed":',1)
        with self.assertRaises(ValueError):
            study["summarize"](bad,dict(clock,samples_sha256=digest(bad)),pin)

    def test_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            path = Path(folder)/"records"
            path.mkdir()
            plan = study["layout"](study["journal"],"a"*64,study["OBJECTS"])
            self.assertEqual(plan["driver"],digest((HERE/"panels.py").read_bytes()))
            receipt = encode(plan)
            pin = digest(receipt)
            raw,clock = pack(fixture(),pin)
            (path/"plan.json").write_bytes(receipt)
            (path/"clock.json").write_bytes(encode(clock))
            (path/"samples.jsonl").write_bytes(raw)
            replay = study["replay"]
            result = replay(folder,pin)
            self.assertTrue(result["advance_to_first_reads"])
            self.assertEqual(result,replay(folder,pin,result["evidence_sha256"]))
            for p,ev in ((pin,"c"*64),("b"*64,None)):
                with self.assertRaises(ValueError):
                    replay(folder,p,ev)
            for key in ("objects","stage","gate"):
                other = deepcopy(plan)
                other[key]["extra"] = 1
                data = encode(other)
                (path/"plan.json").write_bytes(data)
                with self.assertRaises(ValueError):
                    replay(folder,digest(data))
            (path/"plan.json").write_bytes(receipt)
            (path/"samples.jsonl").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError):
                replay(folder,pin)

    def test_private_transform(self):
        if PARENT is None:
            self.skipTest("Optional --parent sourcem5attnl")
        files = study["generated"](PARENT)
        for name in gen["BASE"]:
            self.assertEqual(files[name],(PARENT/name).read_bytes())
        src = files[gen["HEADER"]].decode()
        dst = files["M5PairedSource.swift"].decode()
        first,edge = gen["FIRST"],gen["EDGE"]
        old = src[src.index(first):src.index(edge)]
        full = dst[dst.index(first):dst.index(edge)]
        for kv in "KV":
            self.assertEqual(full.count(kv+"tile.load("),1)
            self.assertEqual(full.count(kv+"tile.frag_at("),4)
        self.assertEqual(full.count("NAXFrag_t::mma("),4)
        self.assertEqual(full.count("threadgroup_barrier("),1)
        self.assertEqual(full.count("simdgroup_barrier("),1)
        self.assertEqual(full.count("qStep.load_rows("),1)
        self.assertNotIn("qPanelB",full)
        for begin in ("          stile_t::NAXFrag_t::mma(","          otile_t::NAXFrag_t::mma("):
            original = old[old.index(begin):old.index(");\n",old.index(begin))+3]
            second = gen["other"](original).replace("qPanelB.frag_at(0, id)","qStep.frag_at(0, 0)")
            self.assertIn(original,full)
            self.assertIn(second,full)
        suffix = src[src.index(edge):src.index("  // Normalize output",src.index(edge))]
        self.assertIn(suffix,dst)
        self.assertIn(gen["other"](suffix),dst)
        self.assertEqual(dst.count(edge),2)
        self.assertNotIn("return;",dst[dst.index(first):])
        bridge = files["M5Paired.swift"].decode()
        self.assertIn("M5AttentionNext.convert(",bridge)
        self.assertIn("threadGroup: (32, 2, 1)",bridge)
        self.assertIn("== (q.dim(2) >= 2047 ? 9728 : 33792)",bridge)
        self.assertNotIn("slab",bridge)
        harness = files[gen["BENCH"]].decode()
        self.assertIn('["resident", "paired"]',harness)
        self.assertIn("M5Paired.selected(n, q, state",harness)
        self.assertIn("M5AttentionNext.run(method,",harness)
        self.assertIn(study["SOURCE"],harness)
        build = files["build.sh"].decode()
        self.assertNotIn("adjacent",build.lower())
        for name,data in files.items():
            if name.endswith(".swift"):
                self.assertIn(digest(data)+"  pairedpanelsprobe/"+name,build)
                self.assertIn('"$bin/'+name+'"',build)
        with self.assertRaises(ValueError):
            gen["header"](src.replace("Ktile.load(K + K_load_off, 1024);","changed"))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path)
    PARENT = p.parse_args().parent
    unittest.main(argv=["test_panels.py"])
