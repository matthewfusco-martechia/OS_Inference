"""CPU-only tests. Never compile, dispatch, read a model or invoke the native runner."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
R,S=M["R"],M["S"]
F=R["F"]
encode,digest=R["encode"],R["digest"]


class TestOperand(unittest.TestCase):
    @unittest.skipUnless(all((S["ROOT"]/k).is_file() for k in S["STOCK"]),"requires public source checkout")
    def test_verified_source(self):
        files,pin=S["generate"]()
        self.assertEqual(pin,R["STAGE"])
        self.assertEqual(digest(files["stage.json"]),pin)
        m=files["Sources.swift"].decode()
        self.assertEqual(m.count("float4 key = osc_unpack_narrow(kc, ks, kb, index, lane);"),2)
        self.assertEqual(m.count("witness[(group.x * length + t)*32 + lane] = key;"),2)
        self.assertEqual(m.count("device float4 *witness [[buffer(13)]]"),2)
        self.assertEqual(m.count("float4 val = osc_unpack4(vc, vs, vb, index, lane);"),2)
        self.assertIn("if (tid.y == 0) witness",m)
        p=files["Probe.swift"].decode()
        self.assertIn("let part = quantized(x, groupSize: width, bits: 4)",p)
        self.assertIn("let dense = dequantized(rows.0, scales: rows.1, biases: rows.2,",p)
        self.assertIn("dense[.ellipsis, start ..< offset, 0...] = current",p)
        self.assertNotIn("OSCILLA_MODEL_DIR",p)
        self.assertEqual(len(S["releases"]()),20)

    def test_original_and_proposed(self):
        for path in F["PATHS"][1:]:
            a=R["answer"](path)
            self.assertTrue(M["safe"](a,a))
            v=R["verify"](a)
            self.assertEqual(v["prefill_order"],path)
            self.assertFalse(v["timing_eligible"] or v["model_executed"] or v["release_qualified"])
            rows=a["rows"]
            self.assertEqual([r["witness"]["scale"] for r in rows],[15957,15957,15960])
            self.assertEqual(rows[0]["selected"],rows[1]["selected"])
            self.assertEqual(rows[1]["proposed"],rows[2]["proposed"])
            self.assertNotEqual(rows[1]["generic"][3],rows[2]["generic"][3])
            self.assertEqual(rows[0]["witness"]["prefill_uint16"][1],
                             F["bf"](.412109375 if path==F["PATHS"][1] else .40625))

    def test_noop_and_all_guards(self):
        a=R["answer"](F["PATHS"][1])
        b=R["answer"](F["PATHS"][2])
        for k in ("codes","stock","proposed","selected","current","input","prefill","generic","gqa5"):
            x=deepcopy(a)
            old=x["rows"][1][k]
            if type(old) is list:
                old[-1]="f"*64
            else:
                x["rows"][1][k]="f"*64
            with self.subTest(k=k):
                self.assertRaises(ValueError,R["verify"],x)
        x=deepcopy(a)
        x["rows"][1]=b["rows"][1]
        self.assertRaises(ValueError,R["verify"],x)
        for field in ("prefill_uint16","unpack_uint32","codes"):
            x=deepcopy(a)
            x["rows"][2]["witness"][field][-1]^=1
            self.assertRaises(ValueError,R["verify"],x)
        for rows in [a["rows"][:2],a["rows"][::-1],a["rows"]+[a["rows"][2]]]:
            self.assertRaises(ValueError,R["verify"],dict(a,rows=rows))
        self.assertFalse(M["safe"](dict(a,path="private"),a))
        self.assertFalse(M["safe"](dict(a,ram_bytes=True),a))
        self.assertRaises(ValueError,R["parse"],b'{"x":2,"x":1}\n')
        self.assertRaises(ValueError,R["parse"],b'{"x":NaN}\n')
        self.assertRaises(ValueError,R["parse"],b'{}\n{}\n')

    def test_corpus(self):
        totals={}
        for words in S["corpus"]():
            p,s,b,_=S["H"]["oracle"](words)
            (packed,sa,sb),why=F["fit"](words,p,s,b,F["META"],"fit")
            self.assertEqual(tuple(p),packed)
            self.assertEqual((sa,sb)==(s,b),why!="accepted")
            totals[why]=totals.get(why,0)+1
        self.assertEqual(totals,dict(accepted=31,equal=16,degenerate=12,no_dominance=5))
        self.assertEqual(len(set(S["INDICES"])),64)

    def test_complete_replay_and_tampering(self):
        model=R["answer"](F["PATHS"][1])
        driver=digest((HERE/"study.py").read_bytes())
        plan=encode(R["plan"]("d"*64,driver))
        pin=digest(plan)
        record=dict(pin=pin,exit=0,stderr=False,state="captured",response=model)
        raw=encode(record)
        stamp=R["seal"](pin,raw)
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            root=Path(d)
            (root/"plan.json").write_bytes(plan)
            (root/"attempt.json").write_bytes(encode(R["attempt"](pin)))
            self.assertRaises(ValueError,R["replay"],root,pin,stamp)
            (root/"result.json").write_bytes(raw)
            self.assertEqual(R["replay"](root,pin,stamp)["binary"],"d"*64)
            for altered in [dict(record,exit=1),dict(record,stderr=True),dict(record,state="timeout"),
                            dict(record,response=dict(model,schema=True)),dict(record,pin="f"*64)]:
                wrong=encode(altered)
                (root/"result.json").write_bytes(wrong)
                self.assertRaises(ValueError,R["replay"],root,pin,stamp)
                self.assertRaises(ValueError,R["replay"],root,pin,R["seal"](pin,wrong))
            (root/"result.json").write_bytes(raw)
            (root/"attempt.json").write_bytes(encode({"pin":pin}))
            self.assertRaises(ValueError,R["replay"],root,pin,stamp)
            (root/"attempt.json").write_bytes(encode(R["attempt"](pin)))
            (root/"extra").write_bytes(b"")
            self.assertRaises(ValueError,R["replay"],root,pin,stamp)


if __name__=="__main__":
    unittest.main()
