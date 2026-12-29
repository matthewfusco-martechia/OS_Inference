"""Portable synthetic tests. No kit, captured events, input data or child process."""
import json
from pathlib import Path
import runpy
import struct
import unittest


HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"check.py"))
S = C["S"]
sha, encode = S["digest"], S["encode"]
A, B = "1"*64, "2"*64


def fake_parent():
    n = dict(decision="synthetic_numerical_pass",stage=S["PARENT"],sha256="3"*64,failures=[],
             output_bf16=31452160,fp32=92998656,checked_events=32,expected_events=32,
             timing=False,reader_allowed=False,child_code=0,outer_code=0)
    return dict(verified=True,spent=True,reader_allowed=False,timing=False,plan=A,terminal=B,
                outer_code=0,status=0,reason=None,interrupt=False,exit_code=0,phase="checked",
                sampled_peak=123,samples=1,numerical=n,
                files={"events.private":dict(size=5000,sha256=n["sha256"]),
                       "stderr.private":dict(size=0,sha256=sha(b""))})


class BandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sum = C["plan"]()
        cls.parent = runpy.run_path(str(S["SHORT"]/"stage.py"))["render"]()
        cls.files = S["render"]()

    def rows(self):
        rows = list(C["expected"](self.sum["source"]))
        for i,row in enumerate(rows):
            if "peak" in row:
                row["peak"] = 500+i
            if "fp32_extra" in row:
                row["fp32_extra"] = [row["rows"]*j for j in (1,2,3,4)]
        return rows

    def replay(self,rows,child=0,outer=0,append=b"",sha_override=None):
        raw = b"".join(map(encode,rows))+append
        return C["replay"](raw,self.sum["stage"],sha_override or sha(raw),child,outer)

    def test_route_and_source(self):
        meta = json.loads(self.files["manifest.json"])
        self.assertEqual(sha(self.files["manifest.json"]),self.sum["stage"])
        self.assertNotIn(S["SOURCE"],self.files)
        self.assertEqual(meta["sources"].pop(S["SOURCE"]),S["HEADER"])
        self.assertEqual(meta["origin"],"original-pbench")
        self.assertEqual(meta["external"],{"sourcem5fused/M5PackedSource.swift":S["HEADER"]})
        for name,h in meta["sources"].items():
            self.assertEqual(sha(self.files[name]),h)
            if name.endswith(".swift"):
                self.assertIn((h+"  "+name).encode(),self.files["build.sh"])
        for n in ("ShortSources.swift","M5AttentionNextSource.swift","M5AttentionNext.swift"):
            self.assertEqual(self.parent[n],self.files[n])
        for n in ("M5Packed.swift","BandPacked.swift","BandTotals.swift"):
            text = self.files[n].decode()
            self.assertIn("threadGroup: (tile.threads, 1, 1)",text)
            self.assertIn("(uint(codes_shape[0]) / 64u)",text)
            self.assertEqual("outputDTypes: [.float32]" in text,n=="BandTotals.swift")
        self.assertEqual(meta["sources"]["M5Packed.swift"],
                         "2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f")
        self.assertEqual(self.files["BandPacked.swift"].split(b"source: ")[1].split(b"header:")[0],
                         self.files["M5Packed.swift"].split(b"source: ")[1].split(b"header:")[0])
        text = self.files["Probe.swift"].decode()
        prior = self.parent["Probe.swift"].decode()
        for a,b in (("private enum ShortBand","@main"),("let n = 8192","// Reject at")):
            self.assertIn(prior[prior.index(a):prior.index(b)].rstrip(),text)
        self.assertEqual(text.count("scaledDotProductAttention("),1)
        for key in ("for band in 0..<4", "let full = try chain(ref,hidden,norm,weights,false)",
                    "let part = try chain(y,hidden[0...,span,0...],norm,weights,true)",
                    "compiledSiluProduct(gate,up)", "concatenated(pieces,axis:1)",
                    "view(dtype:.uint32)", "view(dtype: .uint16)", "OS_SERIAL_BAND_GATE"):
            self.assertIn(key,text)
        for key in ("ShortAudit.", "OSCILLA_MODEL_DIR", "@BAND", "@SOURCE@", "DispatchTime"):
            self.assertNotIn(key,text)

    def test_scope(self):
        wrapper = self.files["M5Packed.swift"].decode()
        for token in (S["WIDTH"], "outputDTypes: [.bfloat16]", "enum M5Packed {"):
            with self.assertRaises(ValueError):
                S["specialize"](wrapper.replace(token,""),True)
        for shape in ((2044,80,0),(507,272,1536),(511,80,0),(512,272,256),(512,544,0)):
            with self.assertRaises(ValueError):
                list(C["tiles"](*shape))
        self.assertEqual(self.sum["projection_groups_per_arm"],67584)
        last = list(C["tiles"](511,272,1536))
        self.assertEqual(sum(hi-lo for lo,hi,_ in last),511*272)
        self.assertEqual(max(t[1] for t in last),2047)

    def test_parent_first(self):
        reached = []
        def header(relative):
            self.assertEqual(relative,"sourcem5fused/M5PackedSource.swift")
            reached.append(1)
            return b"synthetic"
        def verify(*args):
            self.assertEqual(args,(A,B,0))
            return fake_parent()
        for key,bad in (("verified",1),("exit_code",False),("sampled_peak",12<<30),
                        ("samples",0),("plan",B),("phase","orphan"),("terminal",A),
                        ("reason","guard"),("interrupt",True),("files",{}),("timing",True)):
            with self.assertRaises(ValueError):
                S["approved"](A,B,0,lambda *_:dict(fake_parent(),**{key:bad}))
        for key,bad in (("fp32",0),("stage",A),("failures",["stop"]),("checked_events",31)):
            row = fake_parent()
            row["numerical"][key]=bad
            with self.assertRaises(ValueError):
                S["approved"](A,B,0,lambda *_:row)
        for pin,rc in ((self.sum["stage"],1),(A,0)):
            with self.assertRaises(ValueError):
                S["compose"](pin,A,B,rc,verify,header)
        self.assertEqual(reached,[])
        with self.assertRaisesRegex(ValueError,"packed source"):
            S["compose"](self.sum["stage"],A,B,0,verify,header)
        self.assertEqual(reached,[1])

    def test_raw_and_coverage(self):
        row = self.replay(self.rows())
        self.assertEqual(row["decision"],"synthetic_chain_match")
        self.assertEqual(row["fp32_extra"],[6143*j for j in (1,2,3,4)])
        self.assertEqual(row["expected_events"],39)
        self.assertEqual(self.replay(self.rows(),outer=1)["failures"],["outer guard"])
        self.assertEqual((row["checked_events"],row["bf16"],row["fp32"]),(39,509524992,276779008))
        self.assertFalse(row["timing"] or row["reader_allowed"])
        for keyword in ({"child":1},{"outer":-1},{"append":b"partial"}):
            self.assertEqual(self.replay(self.rows(),**keyword)["decision"],"stop")
        for keyword in ({"sha_override":A},{"outer":True}):
            with self.assertRaises(ValueError):
                self.replay(self.rows(),**keyword)

    def test_failure_prefixes(self):
        for kind,key in (("full","casts"),("chain","diff16"),("chain","diff32"),("chain","casts"),
                         ("band","guard_diff"),("join","diff"),("dense","diff"),("chain","peak")):
            rows = self.rows()
            i = next(i for i,r in enumerate(rows) if r["event"]==kind)
            if isinstance(rows[i][key],list):
                rows[i][key][-1]=1
            else:
                rows[i][key]=12<<30 if key=="peak" else 1
            stopped = rows[:i+1]+[dict(event="stop",reason=kind)]
            verdict = self.replay(stopped,1,1)
            self.assertEqual(verdict["decision"],"stop")
            self.assertEqual(verdict["checked_events"],i)
            self.assertTrue(any(key in f for f in verdict["failures"]) or key=="peak")
            with self.assertRaises(ValueError):
                self.replay(rows)
        self.assertEqual(self.replay([])["decision"],"stop")

    def test_refuse_tampering_and_tail_drop(self):
        for key,bad in (("band",True),("rows",511),("bf16",[512]*9),("diff32",[0]*3),
                        ("diff16",[0]*8+[False]),("casts",[0]*3+[-1])):
            rows = self.rows()
            next(r for r in rows if r["event"]=="chain")[key]=bad
            with self.assertRaises(ValueError):
                self.replay(rows)
        rows = self.rows()
        self.assertEqual(self.replay(rows[:-1])["decision"],"stop")
        with self.assertRaises(ValueError):
            self.replay(rows[:10]+rows[12:])

    def test_bfloat16_is_insufficient(self):
        def bits(x):
            return struct.unpack("<I",struct.pack("<f",x))[0]
        def store(w):
            return (w+0x7fff+((w>>16)&1))>>16
        x,y = bits(1.0),bits(1.0+2**-12)
        self.assertNotEqual(x,y)
        self.assertEqual(store(x),store(y))
        self.assertNotEqual(store(bits(0.0)),store(bits(-0.0)))

    def test_widened_or_unaccounted_totals_fail(self):
        text = self.files["Probe.swift"].decode()
        self.assertIn("actual[products[i]].asType(.float32)",text)
        self.assertIn("remaining[i] -= sub[i]",text)
        for phase in ("full","chain"):
            for role in range(4):
                rows = self.rows()
                i = next(i for i,r in enumerate(rows) if r["event"]==phase)
                rows[i]["fp32_extra"][role]=0
                self.assertEqual(self.replay(rows[:i+1])["checked_events"],i)
                rows[i]["fp32_extra"][role]=rows[i]["fp32"][role]+1
                with self.assertRaises(ValueError):
                    self.replay(rows[:i+1])
        rows = self.rows()
        i = next(i for i,r in enumerate(rows) if r["event"]=="chain" and r["band"]==3)
        rows[i]["fp32_extra"][1]-=1
        result = self.replay(rows[:i+1]+[dict(event="stop",reason="fp32 partition")],1)
        self.assertEqual(result["checked_events"],i)
        self.assertIn("stop fp32 partition",result["failures"])


if __name__=="__main__":
    unittest.main()
