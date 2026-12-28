"""CPU-only geometry, tamper and route checks. No Metal compilation or inference."""
from hashlib import sha256
import itertools
import json
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
engine = runpy.run_path(str(HERE/"project_frag_run.py"))
probe,paired = engine["probe"],engine["paired"]
encode = probe["encode"]
_,controls = paired["v"]["archive"]()


def fingerprint(*args):
    return sha256(encode(args)).hexdigest()


def fixture():
    rows = []
    for seed,gain in probe["SEEDS"]:
        for m in probe["ROWS"]:
            rows.append(dict(
                device="Apple M5 Pro",ram=48<<30,source=probe["SOURCE"],seed=seed,m=m,gain=gain,
                guards=6,inverse_words=2048*17408,checked_activation_words=(2*m+2048)*17408,
                checked_output_words=22*m*5120,weights=[fingerprint(seed,i) for i in range(9)],
                input=fingerprint(seed,m,0),activation=fingerprint(seed,m,1),output=fingerprint(seed,m,2),
                times=[[arm,[100,95,91][arm]*10000,1234] for triplet in probe["ORDER"] for arm in triplet]))
    return rows


def records(rows):
    raw = "".join(json.dumps(r)+"\n" for r in rows).encode()
    return raw,dict(samples_sha256=sha256(raw).hexdigest(),elapsed_s=2.,wall_s=2.1,swapouts=0,
                    start_power="AC Power",end_power="AC Power")


class FragmentTest(unittest.TestCase):
    def test_reserved_name_and_second_stage(self):
        stage = probe["stage"]
        self.assertEqual((stage["PROBE"],stage["BUILD"],stage["MARK"]),
                         ("fragprobe2","m5frags2","m5frags2-stage.json"))
        plan = probe["layout"]("d"*64)
        self.assertEqual((plan["version"],plan["candidate"],plan["probe"]),(2,"m5frags2","fragprobe2"))
        self.assertEqual(plan["stage"],"34de9ad3c4e0faf6769d2d56d3610f0e1210d806a82725038199c253ee6c3db7")
        self.assertEqual(plan["source"],"b01cd9502a15f4aa579dd6b5b61e73e4007a80d414e90061058ff3841a226751")
        stage["check_identifiers"]("// fragment\n/* fragment */ activationTiles[f*32] = active;")
        for text in ("device frag_t* fragment =", "fragment[f * 32]", "a_cur[s] = fragment[s * 32];",
                     "a_next[s] = fragment[(kn / 16 + s) * 32];"):
            with self.assertRaisesRegex(ValueError,"reserved MSL"):
                stage["check_identifiers"](text)
        source = (HERE/"project_frag.swift").read_text()
        self.assertEqual(source.count("oscilla_frag2_"),2)
        self.assertEqual(source.count("osc_frag2_"),2)

    def test_inverse_layout(self):
        # Independent BaseNAXFrag coordinates versus the Swift inverse.
        physical = (128,1088,2,2,4,2,2,4)
        inverse = (0,6,2,4,1,3,5,7)
        for ti,tj in ((0,0),(0,1087),(91,40),(127,1087)):
            seen = set()
            for lane,entry in itertools.product(range(32),range(8)):
                qid = lane >> 2
                r = 16*ti+((qid&4)|((lane>>1)&3))+(entry//4)*8
                c = 16*tj+((qid&2)|(lane&1))*4+entry%4
                index = (((ti*1088+tj)*32+lane)*8+entry)
                left = index
                axes = []
                for size in reversed(physical):
                    left,x = divmod(left,size)
                    axes.insert(0,x)
                self.assertEqual(left,0)
                flat = 0
                for axis in inverse:
                    flat = flat*physical[axis]+axes[axis]
                self.assertEqual(flat,r*17408+c)
                seen.add((r,c))
            self.assertEqual(len(seen),256)
        source = (HERE/"project_frag_bench.swift").read_text()
        self.assertIn(".reshaped(128,1088,2,2,4,2,2,4)",source)
        self.assertIn(".transposed(0,6,2,4,1,3,5,7)",source)

    def test_coverage_and_tail(self):
        for width in (544,80):
            tiles = {(x,y) for x in range(width) for y in range(32)}
            self.assertEqual(tiles,{((x+width*(y&3))//4,(y&~3)+(x&3)) for x,y in tiles})
        written = {(32*j)//16+f for j in range(544) for f in (0,1)}
        needed = {k//16+s for k in range(0,17408,64) for s in range(4)}
        self.assertEqual(written,needed)
        self.assertEqual(len(written),1088)
        for m in probe["ROWS"]:
            height = m-31*64
            self.assertGreater(height-48,0)
            source = [31*64+min(i,height-1) for i in range(64)]
            self.assertEqual(source,list(range(31*64,m))+[m-1]*(2048-m))
            self.assertLessEqual((2048-m)*2*(5120+17408),225280)

    def test_probe(self):
        rows = fixture()
        self.assertEqual(sorted(map(tuple,probe["ORDER"])),list(itertools.permutations((0,1,2))))
        audit = probe["summarize"](*records(rows))
        self.assertEqual(audit["trials"],216)
        for n in ("8192","32704"):
            self.assertTrue(audit["lengths"][n]["advance"])
        self.assertFalse(audit["eligible_for_release"])
        self.assertEqual(audit["checked_bf16"]["output"],22*5120*3*8182)
        for k,v in (("guards",5),("device","Apple M5"),("checked_output_words",1),
                    ("checked_activation_words",1),("inverse_words",0),("source","a"*64),
                    ("weights",rows[-1]["weights"]),("m",2043),("gain",True),
                    ("output",rows[0]["input"]),("times",rows[0]["times"][::-1])):
            with self.subTest(key=k), self.assertRaises(ValueError):
                probe["summarize"](*records([dict(rows[0],**{k:v})]+rows[1:]))
        with self.assertRaises(ValueError):
            probe["summarize"](*records(rows[:-1]))
        raw,clock = records(rows)
        for k,v in (("wall_s",4),("end_power","Battery Power"),("swapouts",1),
                    ("samples_sha256","a"*64),("elapsed_s",True)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                probe["summarize"](raw,dict(clock,**{k:v}))

    def test_weighted_threshold(self):
        for n,width in ((8192,2048),(32704,2044)):
            rows = [dict(seed=i,m=m,median_ns=dict(fragments=90,fused=100,separate=89))
                    for i in range(3) for m in (width,width-1)]
            self.assertEqual(probe["selection"](rows,n)["advance"],n==32704)
            for r in rows:
                r["median_ns"].update(separate=100,fragments=110 if r["m"]==width else 40)
            self.assertFalse(probe["selection"](rows,n)["advance"])
            rows[0]["median_ns"]["fragments"] = 50
            self.assertFalse(probe["selection"](rows,n)["advance"])
            rows[2]["median_ns"]["fragments"] = 40
            self.assertTrue(probe["selection"](rows,n)["advance"])

    def test_screen_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            screen = Path(folder)
            dest = screen/"records"
            dest.mkdir()
            plan = encode(probe["layout"]("c"*64))
            (dest/"plan.json").write_bytes(plan)
            pin = sha256(plan).hexdigest()
            for fast in (True,False):
                rows = fixture()
                if not fast:
                    for r in rows:
                        for t in r["times"]:
                            if t[0]==2:
                                t[1] *= 2
                raw,clock = records(rows)
                (dest/"samples.jsonl").write_bytes(raw)
                (dest/"clock.json").write_bytes(encode(clock))
                evidence = probe["replay"](screen,pin)["evidence_sha256"]
                with self.assertRaises(ValueError):
                    engine["gate"](screen,8192,pin,"4"*64)
                if fast:
                    self.assertTrue(engine["gate"](screen,8192,pin,evidence)["summary"]["advance"])
                else:
                    with self.assertRaises(ValueError):
                        engine["gate"](screen,8192,pin,evidence)

    def test_strict_counts(self):
        for n in (8192,32704):
            data = engine["layout"](n,"1"*64,"2"*64,dict(bench="3"*64))
            self.assertEqual(len(data["schedule"]),12 if n==8192 else 9)
            timed = [s.split("-")[1] for s in data["schedule"] if not s.startswith("audit-")]
            self.assertEqual(timed,paired["arms"](n)+paired["arms"](n)[::-1])
            for key in data["schedule"]:
                phase,role,size = key.split("-")
                spec = data["builds"][paired["spec_key"](key)]
                row = dict(controls[size,phase],arm=paired["alias"](phase,role),settings=spec["settings"],
                           marker=engine["marker"](n,role,controls),binary_sha256=spec["binary"])
                engine["compare"](row,key,spec,controls)
                if role=="candidate":
                    self.assertEqual(row["marker"][-3:],["fragments","156" if n==8192 else "624","39"])
                    with self.assertRaises(ValueError):
                        engine["compare"](dict(row,marker=row["marker"][:-3]),key,spec,controls)
                if phase=="audit":
                    with self.assertRaises(ValueError):
                        engine["compare"](dict(row,cache_sha256="a"*64),key,spec,controls)
                if role=="fallback":
                    self.assertEqual((row["marker"],spec["settings"],spec["build"]),([],{},"m5frags2diag"))
            with self.assertRaises(ValueError):
                engine["layout"](n,"1"*64,"1"*64,dict(bench="3"*64))


if __name__=="__main__":
    unittest.main()
