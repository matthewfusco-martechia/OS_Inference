"""Public-source render, integer convention checks and fake, in-memory event streams."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
gate = runpy.run_path(str(HERE/"check.py"))
stage = runpy.run_path(str(HERE/"stage.py"))
pin = gate["STAGE"]


def encode(items):
    return b"".join(json.dumps(i,sort_keys=True,separators=(",",":")).encode()+b"\n" for i in items)


def validate(raw, child=0, supervisor=0):
    return gate["replay"](raw,pin,sha256(raw).hexdigest(),child,supervisor)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source,cls.schedule = gate["identity"]()

    def setUp(self):
        self.events = list(gate["expected"](self.source))
        for i,row in enumerate(self.events):
            if "peak" in row:
                row["peak"] = (1 << 28)+i

    def test_render(self):
        files = stage["render"]()
        manifest = json.loads(files["manifest.json"])
        self.assertEqual(pin,sha256(files["manifest.json"]).hexdigest())
        for name,digest in manifest["sources"].items():
            self.assertEqual(sha256(files[name]).hexdigest(),digest)
        script = files["build.sh"]
        self.assertEqual(script.count(b".o\n"),22)
        self.assertNotIn(b"@SOURCES@",script)
        probe,trace = files["Probe.swift"],files["ShortAudit.swift"]
        for name in ("@SYNTHETIC","@DIFFERENCES","@IDENTITY@"):
            self.assertNotIn(name.encode(),probe)
        self.assertEqual(probe.count(b"MLXFast.scaledDotProductAttention("),1)
        self.assertIn(b"uint3(baseTile + bandLocal, queryHead, 0u)",probe)
        self.assertIn(b"q_shape[2], keyDense_shape[2]",probe)
        self.assertIn(b"uint(headIn[2]) + uint(headIn[3])",trace)
        self.assertIn(b"oracle[0, head, (tile*64)..<(tile*64+rows), 0...]",trace)
        self.assertNotIn(b"staggered",trace)
        self.assertFalse(manifest["timing"])

    def test_order(self):
        files = stage["render"]()
        parent = files[stage["SOURCE"]].decode().split('#line 1 "M5AttentionNext.metal"')[1]
        child = files["ShortSources.swift"].decode().split('#line 1 "Short_band.metal"')[1]
        # Strip addresses and inspect that all other instructions and comments remain in order.
        def math(s):
            remove = ("METAL_FUNC void ", "const constant int64_t* qStrides,",
                      "device T* O =", "const device T* K =", "const device T* V =",
                      "const int K_load_off", "const int V_load_off", "Ktile.load(",
                      "Vtile.load(", "1024,", "BV,", "BD,")
            return [x for x in s.split('"""###')[0].splitlines() if not x.strip().startswith(remove)]
        self.assertEqual(math(parent),math(child))
        self.assertEqual(child.count("tid.x - baseTile"),1)
        self.assertIn("const int qL_off = kL - qL;",child)
        self.assertIn("const int head = int(tid.y) / 5;",child)
        self.assertIn("Otile.store_rows(O, int(5120), lim_rows_q);",child)
        self.assertIn("fg[loc] = (r < c) ? neg_inf : fg[loc];",child)
        with self.assertRaises(ValueError):
            stage["swap_layout"]('#line 1 "M5AttentionNext.metal"'+parent.replace("1024","1023",1))

    def test_geometry(self):
        stats = gate["dry"]()
        self.assertEqual(stats["groups"],3*4*320)
        self.assertEqual(stats["output_bf16"],6143*40*128)
        self.assertEqual(stats["visible_pairs_per_head"],(8191*8192-2048*2049)//2)
        self.assertEqual(stats["dense_bf16"],(4096+6144+8191)*2*8*128)
        self.assertEqual(stats["fp32"],92998656)
        self.assertEqual(self.events[3]["rows"],511)
        self.assertEqual(self.events[4]["slabs"],256)
        self.assertEqual(self.events[4]["tile_bf16"],63*128)
        self.assertEqual(stats["examples"],dict(last_visible=2560, shortened_last=3584,
            impulse_correct=0, impulse_shortened=0x3992, ordered_carry=0x3b00, early_rounding=0))
        for k,bad in (("panels",lambda n,c:[256]*32), ("jobs",lambda *args:[]),
                      ("shape",lambda n,c:(2048,512))):
            with self.subTest(k=k), self.assertRaises(ValueError):
                gate["coverage"](dict(self.schedule,**{k:bad}))

    def test_pass_stays_disabled(self):
        result = validate(encode(self.events))
        self.assertEqual(result["decision"],"synthetic_numerical_pass")
        self.assertEqual(result["output_bf16"],31452160)
        self.assertEqual(result["checked_events"],32)
        self.assertFalse(result["timing"] or result["reader_allowed"])

    def test_first_failure(self):
        for i,k in ((2,"diff"), (3,"diff"), (3,"guard_diff"), (3,"bad"), (4,"bad_route"),
                    (4,"bad32"), (4,"nonfinite"), (4,"resident_diff"), (4,"band_diff")):
            with self.subTest(index=i,metric=k):
                rows = self.events[:i]+[dict(self.events[i],**{k:1}),dict(event="stop",reason="internal")]
                obj = validate(encode(rows),1)
                self.assertEqual(obj["checked_events"],i)
                self.assertIn(f"{i}.{k}=1",obj["failures"])
                self.assertEqual(obj["decision"],"stop")
                with self.assertRaises(ValueError):
                    validate(encode(rows[:-1]+self.events[i+1:]))

    def test_clocks_and_truncation(self):
        raw = encode(self.events)
        for data,child,outer in ((b"",1,1),(raw,0,1),(raw,1,0),(raw[:-1],0,0),(raw[:-55],2,0),
                                 (encode(self.events[:4]),0,0),(raw+b"{",0,0)):
            self.assertEqual(validate(data,child,outer)["decision"],"stop")
        for limit in (0, 1, 12 << 30):
            first = self.events[:3]+[dict(self.events[3],peak=limit)]
            self.assertIn("3.allocator",validate(encode(first))["failures"])
        for key in ("child","supervisor"):
            with self.assertRaises(ValueError):
                validate(raw,**{key:False})

    def test_event_grammar(self):
        for i,k,val in ((0,"source","0"*64),(0,"ram",0),(2,"words",0),(2,"guards",8),
                        (3,"band",1),(3,"rows",512),(3,"guard_diff",False),
                        (4,"head",0),(4,"visible",256),(4,"fp32_words",0)):
            bad = self.events.copy()
            bad[i] = dict(bad[i],**{k:val})
            with self.subTest(index=i,key=k), self.assertRaises(ValueError):
                validate(encode(bad))
        dup = encode(self.events).replace(b'"bad":0',b'"bad":1,"bad":0',1)
        for data in (dup,encode(self.events+self.events[-1:]),encode(self.events[1:]),
                     encode(self.events[:5]+self.events[6:])):
            with self.assertRaises(ValueError):
                validate(data)
        with self.assertRaises(ValueError):
            gate["replay"](b"",pin,"0"*64,0,0)
        with self.assertRaises(ValueError):
            gate["replay"](b"","0"*64,sha256(b"").hexdigest(),0,0)


if __name__ == "__main__":
    unittest.main()
