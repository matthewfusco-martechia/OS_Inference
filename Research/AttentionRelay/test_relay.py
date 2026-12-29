"""No external Metal headers, physical source generation or device activity."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


cpu=runpy.run_path(str(Path(__file__).with_name("oracle.py")))
w=cpu["api"]
m=w["M"]


def dummy():
    """Only public lexical anchors. Deliberately not a kernel or a header."""
    def part(edge):
        return "\n".join((
            m["EDGE"] if edge else m["FIRST"],m["K"],m["V"],m["MASK"] if edge else "",
            "    stile_t Stile;",
            "    stile_t::NAXFrag_t::mma(",
            "              metal::true_type{});",
            "    {",
            "      Stile.elems()[ii] *= float(scale2);",
            "    }",
            "    Stile.template row_reduce<MaxOp>(new_max);",
            "    Stile.template row_bin_op<ExpSubOp>(new_max);",
            "    {",m["MAX"],"    {",
            "      sum_score[i] = sum_score[i] * factor[i];","    }",
            m["ORDER"],"    Otile.template row_bin_op<MulOp>(factor);",
            "    simdgroup_barrier(mem_flags::mem_none);",
            m["MID"]+" { if (id == 4) { "+m["NORM"]+" } }",
            "        STEEL_PRAGMA_UNROLL",
            "    otile_t::NAXFrag_t::mma(",
            "              Vtile.frag_at(0, 1),",
            "              metal::false_type{});","  }\n"))
    return ("void oscilla_q_resident("+m["SIG"]+"\n"
            "resultRows + (tid.x * BQ * 40 + tid.y) * BV;\n"
            "  NAXTile<T, 1, TD> qPanel;\n  if (x) qPanel.load_rows(x); else qPanel.load(x);\n"
            "  const int visible = x;\n"+part(False)+part(True)+m["FINISH"]+"\n  "+
            m["NORM"]+"\n  Otile.template row_bin_op<MulOp>(rcp);\n"
            "int(5120) int(5120) int(5120)\n}")


class Proof(unittest.TestCase):
    def test_shapes(self):
        self.assertTrue(w["proof"]())
        for n in (8192,32704):
            for s,length in w["shapes"](n):
                self.assertEqual(w["enabled"](n,s,length,33792,True),n==32704)
        accept=w["enabled"]
        self.assertFalse(accept(32704,2044,2044,33792))
        for bad in ((32704,0,2044,33792),(32704,2045,2044,33792),
                    (32704,2044,2044,32768),(32704,30660,2044,33792),
                    (32704,2044,2043,33792),(32704,32704,2044,33792)):
            self.assertFalse(accept(*bad,True))

    def test_wrong_mapping(self):
        g=w["proof"].__globals__
        with patch.dict(g,index=lambda gx,sg:(gx//2,sg&1,sg<2)):
            with self.assertRaisesRegex(ValueError,"rows"):
                w["proof"]()
        with patch.dict(g,slot=lambda *args:0):
            with self.assertRaisesRegex(ValueError,"alias"):
                w["proof"]()
        with patch.dict(g,limits=lambda s,n,b:(1,2)):
            with self.assertRaisesRegex(ValueError,"full"):
                w["proof"]()
        for args in ((0,4,1,1),(2,1,1,1),(1,1,32,1),(1,2,2,18)):
            with self.assertRaises(ValueError):
                w["slot"](*args)

    def test_exact_bits_and_drain(self):
        for flip in (True,False):
            for size in (1,2,7):
                self.assertEqual(cpu["wire"](size,flip),1152*size)
        self.assertEqual(cpu["raw"](cpu["value"](0x80000000)),0x80000000)
        for word in (0x7f800000,0xff800000,0x7fbfffff):
            with self.assertRaisesRegex(ValueError,"nonfinite"):
                cpu["value"](word)

    def test_scalar_witness(self):
        for s,n,q,slabs,result in (
            (2044,2044,2044,66,[48641,48394,48507]),
            (2044,2044,2047,66,[48641,48393,48508]),
            (2044,2044,2048,66,[48640,48393,48507]),
            (2044,2044,4087,128,[48602,48295,48471]),
            (30660,2043,32702,1022,[48646,48355,48534])):
            for reverse in (True,False):
                self.assertEqual(cpu["compare"](s,n,q,reverse=reverse),
                                 dict(slabs=slabs,endpoint=result))

    def test_causal_precision_and_bank_traps(self):
        for change in (dict(delta=1),dict(delta=-1),dict(live_offset=1),dict(packet_flip=65536)):
            with self.assertRaisesRegex(ValueError,"FP32 recurrence"):
                cpu["compare"](2044,2044,2044,**change)
        with self.assertRaisesRegex(ValueError,"collision"):
            cpu["compare"](2044,2044,2044,bank_count=1)

    def test_splice(self):
        for diagnostic in (False,True):
            src=m["kernel"](dummy(),True,diagnostic)
            self.assertEqual(src.count(m["RENDEZVOUS"]),1)
            self.assertEqual(src.count(m["NORM"]),1)
            self.assertLess(src.index(m["NORM"]),src.index("if (producer) return;"))
            self.assertEqual(src.count("relayAudit")>0,diagnostic)
            self.assertEqual(src.count("witness[378]"),2*diagnostic)
            self.assertEqual(src.count("witness[379]"),2*diagnostic)
            self.assertEqual(src.count("::NAXFrag_t::mma("),4)
            self.assertEqual(src.count(m["MASK"]),2)
            self.assertEqual(src.count("threadgroup uint* packet"),4)
            self.assertNotIn(m["MID"],src)
            left,right=src.split("} else if (tick>kb_start)")
            self.assertNotIn("otile_t::NAXFrag",left)
            self.assertNotIn("stile_t::NAXFrag",right)
        control=m["kernel"](dummy(),False,True)
        self.assertEqual(control.count(m["NORM"]),3)
        self.assertNotIn("packet",control)
        self.assertNotIn("0xffffffffu",control)

    def test_splice_veto(self):
        for old,new in ((m["MAX"],"sum_score;\n"+m["MAX"]),
                        (m["MID"],"return;\n"+m["MID"]),
                        (m["MID"],m["NORM"]+m["MID"]),(m["MASK"],""),
                        ("if (id == 4)","if (id == 5)")):
            with self.assertRaises(ValueError):
                m["kernel"](dummy().replace(old,new),True,False)
        with self.assertRaisesRegex(ValueError,"digest"):
            w["compose"](dummy().encode(),b"not the bridge")
        with self.assertRaisesRegex(ValueError,"generated source"):
            w["products"]({k:bytes(n) for k,(n,_) in w["PRODUCTS"].items()})

    def test_sampled_traces_not_authority(self):
        rows=[dict(w["trace_fields"](*shape),peak=1) for shape in w["shapes"](32704)]
        result=w["validate_traces"](rows)
        self.assertEqual(result,dict(sampled_words=417680640,tags=2209280,timing_authorized=False))
        for bad in (rows[:-1],rows[::-1],[rows[1]]+rows[1:]):
            with self.assertRaises(ValueError):
                w["validate_traces"](bad)
        for field,bad in (("peak",12<<30),("bad32",False),("relay_diff",1),
                          ("bad_route",1),("nonfinite",1),("fp32_words",0)):
            with self.assertRaises(ValueError):
                w["validate_traces"](rows[:-1]+[dict(rows[-1],**{field:bad})])

    def test_published_basis(self):
        r=w["report"]()
        self.assertFalse(r["eligible"] or r["measured_candidate"] or r["trial_authorized"])
        short,long=(r["lengths"][k] for k in ("8192","32704"))
        self.assertFalse(short["geometry"]["active"])
        self.assertEqual(long["geometry"]["shared_exchange_bytes"],7514606960640)
        self.assertEqual(long["geometry"]["slab_visits"],407693520)
        self.assertEqual(long["scenarios"]["exclusive"]["required_useful_tops"],30.298396)
        self.assertFalse(long["scenarios"]["union"]["sufficient_if_free"]["original_60pct"])
        with patch.object(Path,"read_bytes",lambda path:b"tamper"):
            with self.assertRaisesRegex(ValueError,"digest"):
                w["report"]()


if __name__=="__main__":
    unittest.main()
