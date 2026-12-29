"""No model or device. Optional --source checks immutable files in memory."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
D,F = (runpy.run_path(str(HERE/k)) for k in ("decision.py","arithmetic.py"))
SOURCE = None


def h(x):
    return sha256(str(x).encode()).hexdigest()


def fake_state(name,mode,ids):
    a = D["history"]()[0][name]
    w = 32 if mode=="stock" else 16
    p = "k"+str(w)
    if w==32 and name!="dictionary":
        root = D["A"]["BANK"]/"choice-01"
        read = D["A"]["read"]
        key = {"sham":"00","original":"02","exchange":"04"}[name]+".result.json"
        index = read(root/"index.json",D["C"]["INDEX"]["choice-01"])
        return read(root/"data"/key,index["files"][key])["active_kv"]
    k = D["K"] if w==32 else D["K16"]
    def part(n):
        def plane(i):
            same = (mode=="split" and 3<=i<6 and (n==32704 or a["ids"][:63]==ids[:63]))
            return h((name,"shadow" if same else mode,n,i))
        return k["mark"](p,a["prompt"],32704,n,[plane(i) for i in range(240)])
    pre = part(32704)
    return dict(schema=1,profile=p,key=w,value=64,pitch=33792,checkpoint=k["CHECKPOINT"],
                prompt_sha256=a["prompt"],prefill=pre,prefix_after_decode=pre["sha256"],final=part(32767))


def receipt(i,seq=None):
    # Fabricated output streams for the *reviewer*, never used by the staged executable.
    name,mode = D["SCHEDULE"][i]
    a = D["history"]()[0][name]
    if seq is None and mode=="split":
        digits = " ".join(a["gold"].values())
        seq = [220 if x==" " else 15+int(x) for x in digits]+[151645]+[0]*8
    ids = list(a["ids"] if seq is None else seq)
    taps = {k:h((name,mode=="split",k)) for k in D["PROOFS"]}
    probe = dict(mode=mode,steps=[17]*40,commands=D["commands"](mode,ids,256),
                 prompt_sha256=a["prompt"],schema=1,bytes=65536,prefill_order="one",
                 prompt_samples=5120,native_samples=10240,mlx_prefill_peak_bytes=100,
                 canonical_k32=fake_state(name,"stock",ids) if mode=="shadow" else None,**taps)
    out = dict(D["C"]["ROUTE"],token_ids=ids,recall_probe=probe,prompt_ids=None,
               text=None,active_kv=fake_state(name,mode,ids),native_active_rows=32767,
               resident_bytes=800,phys_footprint_peak_bytes=1000,ttft_s=1,first_text_s=1.01,
               callback_ns=[1000000000+j*100000000 for j in range(64)],decode_tps=10)
    if mode!="stock":
        out.update(kv_group_size=dict(key=16,value=64),kv_allocated_bytes=1816657920)
    return dict(index=i,name=name,mode=mode,prompt_sha256=a["prompt"],stage=D["STAGE"],
                binary="1"*64,assisted=False,supplied_history=False,foreign_markers=[],authenticated=True,
                failures=[],power="AC Power",swapouts=0,unconfirmed_misses=0,samples=4,max_gap_ns=900000000,
                elapsed_ns=8000000000,sampled_peak_bytes=2000,result=out,original_audit=D["C"]["score"](ids,a["gold"]))


class TestRepair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [receipt(i) for i in range(12)]

    def test_source(self):
        if SOURCE is None:
            self.skipTest("optional pinned source overlay")
        s = runpy.run_path(str(HERE/"stage.py"))
        files,raw = s["render"](SOURCE)
        self.assertEqual(sha256(raw).hexdigest(),D["STAGE"])
        manifest = json.loads(raw)
        prompts = dict((k.split("/")[1],v) for k,v in manifest["prompts"].items())
        prompts["dictionary"] = prompts.pop("held_out_dictionary")
        self.assertEqual(prompts,{n:a["prompt"] for n,a in D["history"]()[0].items()})
        self.assertEqual(manifest["modes"],["stock","shadow","split"])
        sts = {Path(name).name:v.decode() for name,v in files.items()}
        old,_ = s["L"]["original"](SOURCE)
        prior = {Path(name).name:v.decode() for name,v in old.items()}
        self.assertEqual(prior["build.sh"],sts["build.sh"])
        self.assertEqual(prior["MetalBackend.mm"].count("p->scale ="),sts["MetalBackend.mm"].count("p->scale ="))
        for group in ("PromptReader.swift","LongContext.hpp","MetalBackend.mm"):
            self.assertFalse(any(t in sts[group] for t in ("Birch","Elm","151645","OS_ORDER_SCALE")))
        for src in (prior,sts):
            self.assertEqual(src["PromptReader.swift"].count("write(values, 3, 64)"),1)
        shader = sts["LongContext.hpp"]
        self.assertEqual(shader.count("tap[(t == 0u ? 0u : 32u) + lane] = key;"),2)
        self.assertIn("lane / 4;",shader)
        self.assertIn("tile/2u",shader)
        self.assertIn("8 * index + lane / 4",shader)
        self.assertIn("size(c.kv_heads*2,keyTag ? 5 : 3)",sts["MetalBackend.mm"])
        self.assertIn("RecallLayout.width == 32",sts["PromptReader.swift"])
        self.assertEqual(shader.split("    } else {\n        device const bfloat *row")[1].split(
            "inline float4 osc_unpack_narrow")[0],prior["LongContext.hpp"].split(
            "    } else {\n        device const bfloat *row")[1].split("inline float4 osc_unpack_narrow")[0])

    def test_lanes_and_rounding(self):
        d = F["analyze"]()
        self.assertEqual(d["packed_sha256"],"f768472509cfafffb8e979d17031b3555e2e6b762ff066e5b79942fcce9e52ef")
        for p in d["paths"].values():
            self.assertEqual(p["better"]+p["equal"]+p["worse"],160)
            self.assertEqual(p["dot_better"]+p["dot_equal"]+p["dot_worse"],1280)
            self.assertGreater(p["dot_worse"],0)
            self.assertGreater(p["worse"],0)
            self.assertGreater(p["sse_reduction_pct"],30)
        for w in d["rank_reversal"].values():
            self.assertGreater(*w["stock"])
            self.assertLess(*w["split"])
        for malformed in ([0]*127,[0]*127+[0x7f80],[1]*128):
            self.assertRaises(ValueError,F["append"],malformed,"split")

    def test_addresses_and_cost(self):
        for width in (16,32):
            groups = 128//width
            for pos in (0,2043,2044,32703,32704,32766,33791):
                for head in (0,1,7):
                    for lane in range(32):
                        index = head*33792+pos
                        code_offset = 32*index+lane
                        g = 4*lane//width
                        tile = head*groups+g
                        dst = (tile//groups*33792+pos)*groups+tile%groups
                        self.assertEqual(dst,groups*index + lane//(width//4))
                        self.assertEqual(2*code_offset,dst*width//2+2*(lane%(width//4)))
        m = F["budget"]()["layout"]
        self.assertEqual(m["16"]["key_code_bytes"],m["32"]["key_code_bytes"])
        self.assertEqual(m["16"]["cache_bytes"]-m["32"]["cache_bytes"],165<<20)
        self.assertEqual(m["16"]["total_with_reserve"],1954283520)

    def test_controls_and_unassisted_gate(self):
        report = D["review"](self.rows)
        self.assertEqual(report["status"],"all_seen_checks")
        self.assertFalse(report["eligible_for_unseen"] or report["timing_eligible"] or report["release_qualified"])
        self.assertEqual([r["positions"] for r in report["rows"] if r["mode"]=="stock"],[7,8,6,8])
        self.assertEqual(report["rows"][2]["first_difference"],48)
        self.assertEqual(report["rows"][8]["first_difference"],42)
        self.assertTrue(report["dictionary_passed"] and report["orders_passed"])
        self.assertFalse(D["review"](self.rows[:9])["dictionary_passed"])
        self.assertEqual(D["review"](self.rows[:9])["pending"],[9,10,11])

    def test_stop_and_order_losses(self):
        for i in (2,8):
            wrong = self.rows[i-2]["result"]["token_ids"]
            bad = [*self.rows[:i],receipt(i,wrong)]
            report = D["review"](bad)
            self.assertEqual(report["status"],"scored_negative")
            self.assertIn("incomplete_or_wrong",report["first_failure"]["codes"])
            self.assertRaises(ValueError,D["review"],bad+[self.rows[i+1]])
        for i in (5,11):
            ids = list(self.rows[i]["result"]["token_ids"])
            ids[0] = 15+(ids[0]-14)%10
            report = D["review"](self.rows[:i]+[receipt(i,ids)])
            self.assertEqual(report["orders_passed"],i==11)
            self.assertFalse(report["dictionary_passed"])
            self.assertIn("loss",report["first_failure"]["codes"])
        ids = list(self.rows[2]["result"]["token_ids"])
        ids[55] = 151643
        self.assertIn("stop_changed",D["review"](self.rows[:2]+[receipt(2,ids)])["first_failure"]["codes"])
        ids[55:] = [15]*9
        self.assertEqual(D["review"](self.rows[:2]+[receipt(2,ids)])["status"],"scored_negative")

    def test_control_tail_and_invalid_proof(self):
        ids = list(self.rows[0]["result"]["token_ids"])
        ids[63] ^= 1
        self.assertEqual(D["review"]([receipt(0,ids)])["status"],"hold")
        for i,path,value in (
            (0,["stage"],"a"*64),(0,["authenticated"],False),(0,["assisted"],True),
            (0,["supplied_history"],True),(1,["binary"],"b"*64),(1,["swapouts"],1),
            (2,["max_gap_ns"],1500000001),(2,["unconfirmed_misses"],1),(2,["sampled_peak_bytes"],12<<30),
            (2,["result","recall_probe","commands",3,2],123),(2,["result","recall_probe","commands",8,10],1),
            (1,["result","recall_probe","canonical_k32","final","planes",0],"a"*64),
            (1,["result","kv_allocated_bytes"],1643642880),(2,["result","active_kv","key"],32),
            (2,["result","recall_probe","head0_native"],self.rows[0]["result"]["recall_probe"]["head0_native"]),
            (2,["result","active_kv","prefix_after_decode"],"1"*64),(2,["original_audit","exact"],False),
            (2,["result","recall_probe","prefill_order"],"split"),(2,["result","callback_ns",0],-1)):
            prefix = deepcopy(self.rows[:i+1])
            row = prefix[i]
            for part in path[:-1]:
                row = row[part]
            row[path[-1]] = value
            self.assertEqual(D["review"](prefix)["status"],"hold",path)

    def test_rehashed_changed_layer_zero_values(self):
        prefix = deepcopy(self.rows[:3])
        state = prefix[-1]["result"]["active_kv"]
        planes = state["prefill"]["planes"]
        planes[3] = "2"*64
        state["prefill"] = D["K16"]["mark"]("k16",state["prompt_sha256"],32704,32704,planes)
        state["prefix_after_decode"] = state["prefill"]["sha256"]
        self.assertEqual(D["review"](prefix)["first_failure"]["codes"],["changed layer-zero V"])


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--source",type=Path)
    opt,rest = cli.parse_known_args()
    SOURCE = opt.source.resolve(strict=True) if opt.source is not None else None
    unittest.main(argv=[__file__,*rest])
