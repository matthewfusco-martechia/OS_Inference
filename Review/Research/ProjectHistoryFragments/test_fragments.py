"""CPU proof, receipt replay and optional in-memory source reconstruction. No native dispatch."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
study = runpy.run_path(str(HERE/"fragments.py"))
mapping, gen, digest, encode = (study[k] for k in ("mapping","gen","digest","encode"))
methods = study["METHODS"]
PARENT = None


def fixture():
    rows = []
    for pos,geo in study["CASES"]:
        n, start, m = (pos[k] for k in ("n","start","m"))
        trials = []
        for i in study["ORDER"]:
            # A large short-shape slowdown has no weight in the long gate.
            ns = 100 if i==0 else (200 if n==8192 else 90)
            trials.append(dict(method=methods[i],ns=ns,bf16_diff_count=0,nonfinite_count=0,
                               mlx_peak_growth_bytes=123))
        rows.append(dict(pos,**geo,phase="full",device="Apple M5 Pro",ram_bytes=48<<30,
                         methods=methods,source=study["SOURCE"],unsupported_checks=18,
                         aligned_planes=4,fragment_words=start//32*65536,seam_rows=start%32,
                         kv_words=(start+m)*2048,inverse_words=(start+m)*2048,
                         short_fallback_words=geo["values"] if n==8192 else 0,
                         warmup_bf16_diff_count=dict.fromkeys(methods,0),
                         warmup_nonfinite_count=dict.fromkeys(methods,0),
                         mlx_active_before=[100]*16,mlx_peak_active=[223]*16,trials=trials))
    return rows


def pack(rows, pin):
    raw = b"".join(json.dumps(x).encode()+b"\n" for x in rows)
    clock = dict(registration=pin,start_power="AC Power",end_power="AC Power",swapouts=0,
                 elapsed_ns=1_000_000,wall_ns=1_000_001,samples_sha256=digest(raw))
    return raw,clock


def verify(rows):
    return study["summarize"](*pack(rows,"0"*64),"0"*64)


class Fragments(unittest.TestCase):
    def test_lane_map(self):
        proof = study["PROOF"]
        self.assertEqual(proof["verified_words_per_slab"],{"K":32768,"V":32768})
        self.assertEqual(proof["long_visits"],407693520)
        self.assertEqual(proof["long_past_visits"],382287360)
        self.assertEqual(proof["long_vec8"],1565849026560)
        self.assertEqual(proof["packed_words"],527040512)
        self.assertEqual(proof["seam_residues"],list(range(0,32,4)))
        self.assertGreater(proof["at_ten_percent"]["required_frac"]["60"],1)
        self.assertAlmostEqual(proof["at_ten_percent"]["possible_change_s"],1.594926,6)
        # Deliberate orientation swap, row alias, misordering, and bad slab pitch.
        offset = mapping["destination"]
        for broken in (lambda v,r,h,c:offset(not v,r,h,c),
                       lambda v,r,h,c:offset(v,r & ~8,h,c),
                       lambda v,r,h,c:offset(v,r,h,c)^1,
                       lambda v,r,h,c:offset(v,r,h,c)+r//32):
            for value in [False,True]:
                with self.assertRaises(ValueError):
                    mapping["verify_slab"](value,broken)

    def test_synthetic_abi(self):
        # A distinct 16-bit sentinel in every word of the slab. Traverse in
        # physical SIMD order using divmod instead of the producer bit fields.
        for v in [False,True]:
            words = [None]*32768
            for r in range(32):
                for h in range(8):
                    for s in range(8):
                        for i in range(2):
                            for side in range(2):
                                col = 16*s + 8*i + 4*side
                                w = mapping["destination"](v,r,h,col)
                                self.assertEqual((2*w)%8,0)
                                words[w:w+4] = [(r*1024+h*128+col+t) ^ 0x8000 for t in range(4)]
            for word,seen in enumerate(words):
                r,h,c = mapping["from_consumer"](v,word)
                self.assertEqual(seen,(r*1024+h*128+c)^0x8000)
        for n,start,m,capacity in mapping["cases"]():
            self.assertEqual(capacity,9728 if n==8192 else 33792)
            boundary = start//32*32
            # Last transformed offset must be followed by the exact first
            # token-major address. Check the mixed slab even on a masked edge.
            for v in [False,True]:
                seam = range(boundary-1,min(start+m,boundary+32))
                for r in seam:
                    for c in (0,127):
                        if r < boundary:
                            w = mapping["destination"](v,r,7,c)
                            self.assertLess(w,boundary*1024)
                            self.assertEqual(mapping["from_consumer"](v,w),(r,7,c))
                        else:
                            self.assertTrue(boundary*1024 <= r*1024+896+c < (start+m)*1024)

    def test_decision(self):
        rows = fixture()
        answer = verify(rows)
        self.assertTrue(answer["advance_to_first_reads"])
        self.assertFalse(answer["eligible_for_release"])
        self.assertEqual(answer["inverse_words"],602869760)
        self.assertEqual(answer["attention_words_per_pass"],188426240)
        self.assertEqual(answer["short_fallback_words"],6143*5120)
        self.assertEqual((answer["trials"],answer["pairs"]),(288,144))
        self.assertEqual(answer["long_totals"]["saved_pct"],10)
        for order in ([1,0],[0,1]):
            self.assertEqual(study["ROUNDS"].count(order),4)
        for t in rows[-1]["trials"]:
            if t["method"]=="fragments":
                t["ns"] += 1
        self.assertFalse(verify(rows)["advance_to_first_reads"])
        for first in (0,1):
            rows = fixture()
            for row in rows[3:]:
                for i,order in enumerate(study["ROUNDS"]):
                    row["trials"][2*i+order.index(1)]["ns"] = 100 if order[0]==first else 60
            answer = verify(rows)
            self.assertEqual(answer["long_totals"]["saved_pct"],20)
            self.assertFalse(answer["advance_to_first_reads"])
            self.assertIsNone(answer["proxy_if_proportional"])

    def test_invalid_numerics(self):
        for modify in [lambda x:x[0]["trials"][0].update(nonfinite_count=1),
                       lambda x:x[-1]["trials"][-1].update(bf16_diff_count=1),
                       lambda x:x[1]["warmup_bf16_diff_count"].update(fragments=3),
                       lambda x:x[3]["warmup_nonfinite_count"].update(resident=1)]:
            rows = fixture()
            modify(rows)
            result = verify(rows)
            self.assertFalse(result["advance_to_first_reads"])
            self.assertFalse(result["exact"])
            self.assertEqual(len(result["failures"]),1)

    def test_bad_receipts(self):
        for change in [lambda x:x.pop(), lambda x:x.reverse(), lambda x:x[0].update(short_fallback_words=0),
                       lambda x:x[0].update(aligned_planes=2), lambda x:x[4].update(inverse_words=0),
                       lambda x:x[3].update(seam_rows=0), lambda x:x[0].update(seam_rows=False),
                       lambda x:x[8].update(unsupported_checks=13),lambda x:x[4].update(fragment_words=65536),
                       lambda x:x[5].update(source="a"*64), lambda x:x[6].update(capacity=32704),
                       lambda x:x[7]["trials"].pop(),lambda x:x[8]["trials"][0].update(ns=True),
                       lambda x:x[9]["trials"].insert(1,x[9]["trials"].pop(0)),
                       lambda x:x[-1]["trials"][0].update(method="fragments"),
                       lambda x:x[3]["trials"][0].update(mlx_peak_growth_bytes=0)]:
            rows = fixture()
            change(rows)
            with self.assertRaises(ValueError):
                verify(rows)
        pin = "3"*64
        raw,clock = pack(fixture(),pin)
        for edit in [dict(swapouts=1),dict(end_power="Battery Power"),dict(wall_ns=9999999999),
                     dict(elapsed_ns=100),dict(samples_sha256=pin)]:
            with self.assertRaises(ValueError):
                study["summarize"](raw,dict(clock,**edit),pin)
        broken = raw.replace(b'"seed":',b'"seed": 0, "seed":',1)
        with self.assertRaises(ValueError):
            study["summarize"](broken,dict(clock,samples_sha256=digest(broken)),pin)

    def test_offline_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            directory = Path(d)/"records"
            directory.mkdir()
            plan = study["layout"](study["journal"],"b"*64,study["OBJECTS"])
            self.assertEqual(plan["driver"],digest((HERE/"fragments.py").read_bytes()))
            p = encode(plan)
            pin = digest(p)
            raw,clock = pack(fixture(),pin)
            (directory/"plan.json").write_bytes(p)
            (directory/"clock.json").write_bytes(encode(clock))
            (directory/"samples.jsonl").write_bytes(raw)
            replay = study["replay"]
            report = replay(d,pin)
            self.assertTrue(report["advance_to_first_reads"])
            self.assertEqual(report,replay(d,pin,report["evidence_sha256"]))
            for bad,ev in [(pin,"b"*64),("a"*64,None)]:
                with self.assertRaises(ValueError):
                    replay(d,bad,ev)
            for key in ("objects","stage","gate"):
                edited = deepcopy(plan)
                edited[key]["extra"] = True
                payload = encode(edited)
                (directory/"plan.json").write_bytes(payload)
                with self.assertRaises(ValueError):
                    replay(d,digest(payload))
            (directory/"plan.json").write_bytes(p)
            (directory/"samples.jsonl").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError):
                replay(d,pin)

    def test_private_sources_in_memory(self):
        if PARENT is None:
            self.skipTest("Optional --parent sourcem5attnl")
        files = study["generated"](PARENT)
        for name in gen["BASE"]:
            self.assertEqual((PARENT/name).read_bytes(),files[name])
        first, edge = gen["FIRST"],gen["EDGE"]
        base = files[gen["HEADER"]].decode()
        candidate = files["M5HistoryFragmentsSource.swift"].decode()
        self.assertEqual(base[base.index(edge):],candidate[candidate.index(edge):])
        ordinary = base[base.index(first):base.index(edge)]
        self.assertIn(ordinary.replace("kb = kb_start","kb = pastEnd"),candidate)
        packed = candidate[candidate.index("  for (int kb = kb_start; kb < pastEnd;"):
                           candidate.index("  for (int kb = pastEnd; kb < visible;")]
        self.assertNotIn("tile.load(",packed)
        self.assertEqual(packed.count("Ktile.frag_at("),4)
        self.assertEqual(packed.count("Vtile.frag_at("),4)
        self.assertEqual(packed.count("Stile.frag_at("),3)
        self.assertEqual(packed.count("Otile.frag_at("),2)
        self.assertIn("uint(2 * id + 2 * ik) * 32u + fragLane",packed)
        for a,b in [("          stile_t::NAXFrag_t::mma(", "          const int V_load_off"),
                    ("          otile_t::NAXFrag_t::mma(",None)]:
            same = ordinary[ordinary.index(a):ordinary.index(b) if b else None]
            self.assertIn(same,packed)
        self.assertEqual(packed.count("threadgroup_barrier("),1)
        swift = files["M5HistoryFragments.swift"].decode()
        self.assertIn("row < (past & ~31u)",swift)
        self.assertIn("capacity == (m >= 2047 ? 9728 : 33792)",swift)
        self.assertEqual(swift.count("*)dense)[dst+i] = part;"),2)
        build = files["build.sh"].decode()
        self.assertNotIn("adjacent",build.lower())
        self.assertIn("module-cache-path",build)
        for name in ("M5HistoryFragmentsSource.swift","M5HistoryFragments.swift","FragmentAudit.swift"):
            self.assertIn(digest(files[name])+"  fragmentsprobe/"+name,build)
            self.assertIn('"$bin/'+name+'"',build)
        with self.assertRaises(ValueError):
            gen["header"](base.replace("Ktile.load(K + K_load_off, 1024);","changed"))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    PARENT = parser.parse_args().parent
    unittest.main(argv=["test_fragments.py"])
