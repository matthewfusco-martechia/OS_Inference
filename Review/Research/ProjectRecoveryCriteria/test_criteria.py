"""Synthetic branch tests plus the pinned, published score join."""
from copy import deepcopy
import math
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name("criteria.py")))
F = M["F"]
bf,read,fit = F["bf"],F["read"],F["fit"]
stock = F["pinned"]("ProjectG32Metal/probe.py", F["PACKER"])


class Fields(unittest.TestCase):
    def test_rounding(self):
        for sign,mask in ((1,0),(-1,0x8000)):
            for value,bits in ((0.,0),(1+2**-8,0x3f80),(1+3*2**-8,0x3f82),
                               (2**-134,0),(3*2**-134,2),(read(0x7f7f),0x7f7f)):
                self.assertEqual(bf(value*sign),mask|bits)
        for x in (math.inf,-math.inf,math.nan):
            self.assertRaises(ValueError,bf,x)
        for w in (True,-1,65536,0x7f80,0xff80,0x7fff,0xffff):
            self.assertRaises(ValueError,read,w)
        self.assertRaises(OverflowError,bf,3.4e38)

    def test_byte_order_and_native_affine(self):
        self.assertEqual(F["unpack"]([0x76543210,0xfedcba98]*2), list(range(16))*2)
        for words in list(F["synthetic"]())[:32]:
            codes,s,b,ref = stock["oracle"](words)
            result=F["reconstruct"](F["unpack"](codes),s,b)
            self.assertEqual(list(map(F["bits"],result[0])),ref)
        # Rounding the product loses the tie before adding a cancelling bias.
        direct,single,split=F["reconstruct"]([3],0x3f81,bf(-3))
        self.assertEqual((direct[0],single[0],split[0]),(.0234375,.0234375,.03125))

    def test_type_and_corruption(self):
        words=stock["fixture"](7)
        p,s,b,_=stock["oracle"](words)
        for k,v in [("biases","float16"),("scales","float32"),("codes","uint8"),
                    ("input","float16"),("bits",4.),("group",64),("role","V"),("mode","symmetric")]:
            self.assertRaises(ValueError,fit,words,p,s,b,{**F["META"],k:v},"fit")
        for fields in [([0x7fc0]*32,p,s,b),(words,p,0xff80,b),(words,p,s,0x7fff),
                       (words,p[:3],s,b),(words,[1<<32]*4,s,b),(words[:31],p,s,b)]:
            self.assertRaises(ValueError,fit,*fields,F["META"],"fit")

    def test_noop_constants_saturation_and_bad_slope(self):
        codes=[0xf0f0f0f0]*4
        for words,p,s,b,reason in [
                ([bf(3)]*32,codes,bf(1),0x8000,"degenerate"),
                ([0,bf(1)]*16,[0]*4,bf(1),0,"degenerate"),
                ([0,bf(15)]*16,codes,bf(1),0,"equal"),
                ([bf(15),0]*16,codes,bf(1),0,"sign"),
                ([1,bf(1)]*16,codes,bf(1),0,"range"),
                ([0,0x7f7f]*16,codes,bf(1),0,"range")]:
            old=tuple(p),s,b
            for mode in ("off","shadow","fit"):
                self.assertEqual(fit(words,p,s,b,F["META"],mode),
                                 (old,reason if mode!="off" else "off"))

    def test_device_contract_on_synthetic_receipts_only(self):
        for path in F["PATHS"][1:]:
            rows=[F["fixture_receipt"](mode,path) for mode in ("off","shadow","fit")]
            self.assertEqual(F["verify_operands"](rows),path)
            self.assertEqual([r["scale"] for r in rows],[15957,15957,15960])
            self.assertEqual(rows[0]["prefill_uint16"][1],bf(.412109375 if path==F["PATHS"][1] else .40625))
            for k in ("codes","unpack_uint32","prefill_uint16"):
                bad=deepcopy(rows)
                bad[2][k][0]^=1
                self.assertRaises(ValueError,F["verify_operands"],bad)
            self.assertRaises(ValueError,F["verify_operands"],rows[1:])

    def test_falsification(self):
        x=F["falsify"]()
        self.assertEqual((x["groups"],x["split_rounding_differs"]),(160,129))
        self.assertEqual(x["decisions"],dict(accepted=98,degenerate=12,equal=21,no_dominance=29))
        self.assertTrue(all(v["ratio"]<1 for v in x["synthetic_sse"].values()))
        self.assertEqual(x["groups_with_worse_coordinate_all_paths"],98)
        z=x["one_hot_counterexample"]
        self.assertGreater(abs(z["fit"]-z["exact"]),abs(z["old"]-z["exact"]))


def fake():
    """Invented labels, digit streams and receipts. Never applied to real questions."""
    anchors,rows={},[]
    for n,name in enumerate(M["CASES"]):
        gold={str(i):str(100000*(i+1)+n) for i in range(8)}
        expected=list(gold.values())
        def symbols(fields):
            ids=[220 if c==" " else 15+int(c) for c in " ".join(fields)] + [151645]
            return ids+[13]*(64-len(ids))
        ref=symbols(expected[:6]+[expected[7]] if name=="sham" else
                    expected[:7] if name=="original" else expected)
        roots = [M["digest"]([name,t]) for t in ("prefill","final")]
        anchors[name]=dict(ids=ref,gold=gold,state=None if name=="dictionary" else roots,
                           grade=M["score"](ref,gold),prompt=M["digest"](name))
        for mode in M["MODES"]:
            changed=mode=="fit"
            ids=symbols(expected) if changed else ref.copy()
            rows.append(dict(index=len(rows),name=name,mode=mode,token_ids=ids,binary="e"*64,
                route=dict(M["ROUTE"]),metadata=F["META"],prompt_sha256=anchors[name]["prompt"],
                checkpoint_sha256=M["C"]["CHECKPOINT"],assisted=False,supplied_history=False,
                controls_verified=True,original_scorer_replayed=True,prompt_planes=240,final_planes=240,
                active_bytes=32767*48640,prefill_bytes=32704*48640,changed_codes_same_input=0,
                changed_v_same_input=0,changed_out_of_scope=0,guard_violations=0,
                prefill_layer_writes=680,verified_feedback_ids=63,failures=[],foreign_markers=[],
                original_audit=M["score"](ids,gold),prefill_order="prefill_split_round",
                affine_probe_passed=True,examined_groups=0 if mode=="off" else M["GROUPS"],
                changed_groups=int(changed)*128,prefill_changed_operand_samples=int(changed),
                decode_changed_operand_samples=int(changed),power="AC Power",swapouts=0,
                unconfirmed_misses=0,sampled_peak=100,footprint_peak=200,mlx_peak=150,resident=42,
                samples=5,max_gap_ns=400000000,ttft_s=10.,first_text_s=10.,forced_completion_s=13.,
                elapsed_s=14.,decode_tps=21.,prefill_sha256="c"*64 if changed else roots[0],
                final_sha256="d"*64 if changed else roots[1]))
    return rows,anchors


class Criteria(unittest.TestCase):
    def test_seen_anchors(self):
        cases,r=M["history"]()
        self.assertEqual([cases[c]["grade"]["correct_positions"] for c in M["CASES"]],[6,8,7,8])
        self.assertEqual(r["bf16_dictionary_losses"],["Maple","Elm"])
        self.assertIsNone(cases["dictionary"]["state"])
        self.assertTrue(cases["sham"]["grade"]["anywhere"]["Elm"])
        self.assertFalse(cases["sham"]["grade"]["fields"]["Elm"])
        self.assertEqual([r["eight_32k"][p]["correct_positions"] for p in ("g64","k32","bf16")],
                         [28,47,46])

    def test_coverage(self):
        rows,anchors=fake()
        self.assertEqual(M["_gate"](rows[:2],anchors)["pending"],list(range(2,12)))
        result=M["_gate"](rows,anchors)
        self.assertEqual(result["status"],"complete")
        self.assertFalse(any(result[k] for k in ("release_qualified","timing_eligible","eligible_for_unseen")))
        rows[2]["failures"]=["terminal"]
        self.assertRaises(ValueError,M["_gate"],rows,anchors)
        self.assertEqual(M["_gate"](rows[:3],anchors)["first_failure"]["index"],2)

    def test_controls(self):
        rows,anchors=fake()
        for i,k,v in ((0,"binary","?"),(0,"mode","fit"),(0,"prompt_sha256","1"*64),
                      (1,"prefill_sha256","4"*64),(4,"final_sha256","4"*64),
                      (1,"changed_groups",1),(1,"affine_probe_passed",False),
                      (1,"examined_groups",1),(2,"changed_codes_same_input",1),
                      (2,"changed_v_same_input",1),(2,"changed_out_of_scope",1),
                      (2,"guard_violations",1),(2,"prefill_order","prefill_one_round"),
                      (2,"changed_groups",0),(2,"decode_changed_operand_samples",0),
                      (2,"prefill_changed_operand_samples",0),(2,"assisted",True),
                      (2,"supplied_history",True),(2,"foreign_markers",["example"]),
                      (2,"verified_feedback_ids",62),(2,"binary","f"*64),(2,"max_gap_ns",2_000_000_000),
                      (2,"sampled_peak",12<<30),(2,"swapouts",True),(2,"ttft_s",math.inf),
                      (2,"forced_completion_s",10.),(2,"prefill_layer_writes",640)):
            with self.subTest(i=i,k=k):
                changed=deepcopy(rows[:i+1])
                changed[i][k]=v
                self.assertEqual(M["_gate"](changed,anchors)["first_failure"]["index"],i)

    def test_forced_tail_and_foreign_controls(self):
        rows,anchors=fake()
        rows[1]["token_ids"][-1]+=1
        self.assertEqual(M["_gate"](rows[:2],anchors)["first_failure"]["reason"],"64-ID control")
        self.assertEqual(M["gate"](rows[:1])["status"],"failed")

    def test_semantic_veto(self):
        for i,token,new in [(2,42,23),(2,48,151645),(5,0,15),(8,55,220),(11,55,151643)]:
            with self.subTest(i=i,token=token):
                rows,anchors=fake()
                r=rows[i]
                r["token_ids"][token]=new
                if (i,token)==(8,55): # capped, no stop
                    r["token_ids"][55:]=[220]*9
                r["original_audit"]=M["score"](r["token_ids"],anchors[r["name"]]["gold"])
                self.assertEqual(M["_gate"](rows[:i+1],anchors)["first_failure"]["index"],i)

    def test_budget(self):
        b=M["budget"]()
        self.assertEqual(b["multirow_groups"],41_859_840)
        self.assertEqual(b["with_chat_reserve"],1768161280)
        self.assertIsNone(b["actual_peak"])


if __name__=="__main__":
    unittest.main()
