"""Public source checks and synthetic receipt counterexamples only."""
from argparse import ArgumentParser
from pathlib import Path
from copy import deepcopy
import runpy
import struct
import sys
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
R=runpy.run_path(str(HERE/"review.py"))
ROOT=S["ROOT"]
wire,record=R["wire"],R["record"]


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files,cls.meta=S["compose"](ROOT)
        cls.prompt=cls.files["PromptReader.swift"].decode()
        cls.graph=cls.files["ReaderWave.swift"].decode()

    def test_identity(self):
        self.assertFalse(self.meta["dispatch"] or self.meta["timing"])
        self.assertEqual(self.meta["scope"],"public-topology")
        self.assertEqual(self.meta["expected_historical"],dict(size=36977,sha256=
                         "e7b33e225ead86f24c99cad91d689a260247769f3eb596e287271e37396e16cc"))
        self.assertEqual(len(self.files),8)
        S["verify"](self.files,False)
        with self.assertRaises(ValueError):
            S["verify"](self.files,True)
        with self.assertRaises(ValueError):
            S["compose"](ROOT,b"unregistered")
        fake=dict(self.files)
        fake["PromptReader.swift"]=b"0"*36977
        with self.assertRaises(ValueError):
            S["verify"](fake,True)
        for name in self.files:
            with self.subTest(name=name), self.assertRaises(ValueError):
                S["verify"]({**self.files,name:self.files[name]+b"\n"},False)

    def test_incomplete_timed_parent(self):
        path=ROOT/"Review/Research/ProjectTimedState/stage.py"
        self.assertIn('SOURCE_PIN = "'+S["TIMED"]+'"',path.read_text())
        fake={"sourcets8/M5Packed.swift":b"a","sourcets8/M5PackedSource.swift":b"b"}
        expected=R["digest"](wire({k:R["digest"](v) for k,v in fake.items()},True)+b"\n")
        self.assertEqual(S["inventory"](fake),expected)
        self.assertEqual(S["inventory"](dict(reversed(fake.items()))),expected)
        with self.assertRaises(ValueError):
            S["integrate"](ROOT,b"historical",fake)
        self.assertEqual(S["inventory"](fake),expected)
        with self.assertRaises(ValueError):
            S["inventory"]({"x":bytearray(b"bad")})
        self.assertEqual(self.meta["expected_swift_sources"],
                         "eca250e114fa34d8d6828f3b7a805c33936efd242cbfacc9abeb3d390d155308")
        fake13={"sourceprompt8/"+k:v for k,v in self.files.items()}
        fake13.update({"sourceprompt8/"+k:b"x" for k in
                       ("Oscilla.swift","TimedState.swift","M5Packed.swift","M5PackedSource.swift")})
        fake13["oscilla/Command.swift"]=b"y"
        self.assertEqual(len(fake13),13)
        with self.assertRaises(ValueError):
            S["verify_final"](fake13)

    def test_only_original_cache_writes(self):
        p=self.prompt
        for expression in ("let (dk,dv) = cache.update(keys:k, values:v)",
                           "guard let query else { return }","if start > 0, let arm = Self.selected",
                           "model.nextTokenLogits(","osc_generate("):
            self.assertEqual(p.count(expression),1)
        self.assertLess(p.index("cache.update(keys:k"),p.index("guard let query else"))
        self.assertLess(p.index("guard let query else"),p.index("if start > 0, let arm"))
        self.assertLess(p.index("guard Bridge8.scope(schedule,4)"),p.index("model.nextTokenLogits("))
        for anchor in ("index == 39 ? nil", "owner.slots == 273", "capacity == 9728",
                       "layers.allSatisfy({ $0.bridgeReady(span.upperBound) })",
                       "processed == 8191","Self.scope(owner,chunk)",'?? "off"',
                       "if !Self.detached { return try body(false,nil) }","#if OSC_PROMPT_COST",
                       "schedule.finish(rem.tokens.size)","return y"):
            self.assertIn(anchor,p)
        for text in (self.graph,self.files["WaveCheck.swift"].decode()):
            self.assertNotIn("cache.update",text)
        for anchor in ("eval(","synchronize(",".item(",".asData(","try append("):
            self.assertNotIn(anchor,self.graph)
        self.assertEqual(self.graph.count("ensureRowContiguous: true"),2)
        self.assertIn("q.transposed(0,2,1,3)",self.graph)

    def test_only_q_axis_changes(self):
        for grid,filename in [(False,"ShortSources.swift"),(True,"WaveText.swift")]:
            src=self.files[filename].decode()
            self.assertEqual(src.count("qStrides[1]"),4)
            self.assertEqual(src.count("qStrides[2]"),1)
            if grid:
                self.assertEqual(src.count("q_shape[1]"),9)
                self.assertEqual(src.count("keyDense_shape[2]"),7)
            with self.assertRaises(ValueError):
                S["token_major"](src+"qStrides[0]",grid)
        for start in (2048,4096,6144):
            m=min(2048,8191-start)
            # Original physical addressing is [head, absolute row, channel].
            # The changed logical view is [absolute row, head, channel].
            covered=0
            for band in range(4):
                for local in range(min(512,m-512*band)):
                    row=band*512+local
                    for head in range(40):
                        old=head*128+row*5120
                        new=(row*40+head)*128
                        self.assertEqual((old,new),(covered,covered))
                        self.assertLess(new+127,m*5120)
                        covered+=128
            self.assertEqual(covered,5120*m)

    def test_actual_call_sequence(self):
        swift=self.files["WaveCheck.swift"].decode()
        self.assertIn("nonRound == referenceNonRound",swift)
        for mode in R["WAVES"]:
            audit=mode.endswith("-check")
            mixed=mode.startswith("mixed")
            expected=record(mode,"",1872 if audit else 0)
            calls=[0]*6
            tails=[0]*6
            for m in (2048,2048,2047):
                ops=[]
                for b in range(4):
                    width=min(m-b*512,512)
                    if not mixed or b==0:
                        ops.append((0,width))
                    ops.append((1,width))
                    if mixed and b!=3:
                        ops.append((5,min(m-(b+1)*512,512)))
                    else:
                        ops.extend([(2,width),(3,width)])
                    ops.append((4,width))
                if mixed:
                    self.assertIn("mixed = ["+",".join(str(op) for op,_ in ops)+"]",swift)
                for j,(op,rows) in enumerate(ops):
                    ragged=m<2048 and (j==(8 if mixed else 15) or j>=len(ops)-4)
                    self.assertEqual(rows,511 if ragged else 512)
                    calls[op]+=39
                    tails[op]+=39*ragged
            self.assertEqual(expected["compact"]["calls"],calls)
            self.assertEqual(expected["compact"]["tails"],tails)
            self.assertEqual(expected["observed"]["fp32"],10794381312 if audit else 0)
            self.assertEqual(expected["compact"]["bf16"],19871474688 if audit else 0)
            self.assertEqual(expected["live_words"],490653696 if audit else 0)
            self.assertEqual(expected["full"],[39,39,39,156,39,156,156])
            self.assertEqual(expected["full_tails"],[0,0,0,39,0,39,39])

    def test_same_bf16_different_fp(self):
        # A widened BF16-only ghost and a real FP32 number can round to the
        # same BF16. A numeric float comparison can also collapse signed zero.
        raw=struct.pack("<I",0x3f800001)
        widen=struct.pack("<I",0x3f800000)
        self.assertEqual(raw[2:],widen[2:])
        self.assertNotEqual(raw,widen)
        self.assertNotEqual(struct.pack("<f",0.0),struct.pack("<f",-0.0))
        text=self.files["WaveCheck.swift"].decode()
        self.assertIn("raw.view(dtype:.uint32) .!= widened.view(dtype:.uint32)",text)
        self.assertIn("x.view(dtype:bits) .!= y.view(dtype:bits)",text)
        self.assertIn("guard count > 0",text)


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=R["Reviewer"](ROOT)

    def sample(self,d,a,counter,elapsed=None):
        lib=self.v.r
        offsets=dict(original=1200,current=1000,off=1001,full=1005,serial=1010,mixed=960)
        first=offsets.get(a,1050) if elapsed is None else elapsed
        ids=list(range(64))
        msg=dict(lib["FIXED"],route="ref" if a=="original" else "m5extended")
        for k in lib["HASHES"]:
            msg[k]=R["digest"]((d+k).encode())
        msg["tokens_sha256"]=R["digest"](wire(ids))
        msg.update(zip(lib["TIMES"],[counter,200,300]+[first+i for i in range(7)]))
        if a in R["WAVES"]:
            proof=record(a,self.v.csv,123456 if a.endswith("-check") else 0)
            tag=b"M5WAVE8 "+wire(proof)+b"\n"
        elif a=="original":
            tag=b""
        else:
            tag=lib["expected"]("off" if a=="current" else a)
        return (tag+b"TIMED_STATE "+wire(msg)+b"\n",ids)

    def panel(self):
        anchors={d:self.sample(d,"current",i+1) for i,d in enumerate(R["DOCS"])}
        audits=[(i,d,a,self.sample(d,a,i+10)) for i,(d,a) in enumerate(R["AUDIT"])]
        arms=[(i+10,d,a,self.sample(d,a,i+30)) for i,(d,a) in enumerate(R["COST"])]
        return anchors,audits,arms

    def test_bad_receipt(self):
        a="mixed-check"
        control=self.sample("dictionary","current",1)
        raw,ids=self.sample("dictionary",a,3)
        line,_,rest=raw.partition(b"\n")
        parsed=R["parse"](line[len(b"M5WAVE8 "):])
        self.v.compare(control,(raw,ids),a)
        for key,value in [("schema",True),("mode","mixed"),("base_sdpa",156),
                          ("observed.nonround",0),("observed.fp32",0),
                          ("observed.nonround",10794381313),("compact.calls",[0]*6),
                          ("observed.tails",[0]*6),("full",[156]*7),("live_words",0),
                          ("compact.slices",1872),("bulk_appends",159)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                proof=deepcopy(parsed)
                path=key.split(".")
                (proof if len(path)==1 else proof[path[0]])[path[-1]]=value
                self.v.compare(control,(b"M5WAVE8 "+wire(proof)+b"\n"+rest,ids),a)
        for bad in (raw+b"noise\n",raw[:-1],rest,raw.replace(b'"pitch":9728',b'"pitch":8192'),
                    raw.replace(b'"history":117',b'"history":117,"history":117'),
                    raw.replace(b'"reused":0',b'"reused":false'),
                    raw.replace(b'"first_ns":1050',b'"first_ns":4050')):
            with self.assertRaises(ValueError):
                self.v.compare(control,(bad,ids),a)
        with self.assertRaises(ValueError):
            self.v.compare(control,(raw,ids[::-1]),a)
        with self.assertRaises(ValueError):
            self.v.compare(control,self.sample("logbook",a,3),a)
        with self.assertRaises(ValueError):
            self.v.compare(control,(raw,ids),"mixed")

    def test_complete_and_failed_budget(self):
        controls,audit,rows=self.panel()
        summary=self.v.budget(controls,audit,rows)
        self.assertTrue(summary["cost_conditions"])
        self.assertEqual(summary["prepared_ns"]["mixed"],3840)
        self.assertFalse(summary["timing_authority"] or summary["dispatch"] or summary["release"])
        for aa,rr in ((audit[:-1],rows),(audit,rows[:-1]),(audit,rows[::-1])):
            with self.assertRaises(ValueError):
                self.v.budget(controls,aa,rr)
        repeated=list(rows)
        repeated[-1]=(*rows[-1][:3],rows[0][-1])
        with self.assertRaises(ValueError):
            self.v.budget(controls,audit,repeated)
        # Losing one order fails even if the pooled saving is >=3%.
        altered=list(rows)
        i,d,a,_=rows[5]
        altered[5]=(i,d,a,self.sample(d,a,180,995))
        weak=self.v.budget(controls,audit,altered)
        self.assertLess(weak["prepared_ns"]["mixed"],3880)
        self.assertFalse(weak["cost_conditions"])

    def test_document_and_serial(self):
        anchors,audit,rows=self.panel()
        for what in ("document","serial"):
            changed=list(rows)
            for i,(idx,d,a,p) in enumerate(rows):
                if what=="document" and a=="mixed":
                    changed[i]=(idx,d,a,self.sample(d,a,100+i,1020 if d=="dictionary" else 890))
                elif what=="serial" and a=="serial":
                    changed[i]=(idx,d,a,self.sample(d,a,100+i,959))
            result=self.v.budget(anchors,audit,changed)
            self.assertFalse(result["cost_conditions"])


if __name__=="__main__":
    cli=ArgumentParser(add_help=False)
    cli.add_argument("--repo",type=Path,default=ROOT)
    args,rest=cli.parse_known_args()
    ROOT=args.repo.resolve(strict=True)
    unittest.main(argv=[sys.argv[0],*rest])
