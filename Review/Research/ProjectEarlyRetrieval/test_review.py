"""CPU-only layout and receipt probes. No executable, prompt generation or Apple runtime."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
V = runpy.run_path(str(HERE/"review.py"))
PARENT = None


def fixture(case, mode, ids=None):
    """Invented digests for unit tests only. Supply the complete forced stream."""
    old = V["anchors"](case)
    ids = old.copy() if ids is None else list(ids)
    prompt = V["PROMPTS"][case]
    digest = lambda value: V["digest"](V["compact"](value))
    def mark(n, seed):
        planes = [digest([seed,j]) for j in range(240)]
        return V["kv"]["mark"]("k32",prompt,32704,n,planes)
    prefill = mark(32704,"pre"+case)
    final = mark(32767,digest([case,ids[:-1]]))
    active = dict(schema=1,profile="k32",checkpoint=V["kv"]["CHECKPOINT"],key=32,value=64,
                  pitch=33792,prompt_sha256=prompt,prefill=prefill,final=final,prefix_after_decode=prefill["sha256"])
    hashes = (None,None) if mode == "reference" else (digest(["side",case]),digest(["sample",case]))
    return dict(deepcopy(V["ROUTE"]), token_ids=ids, prompt_ids=None, text=None, native_active_rows=32767,
                active_kv=active,early_keys=V["receipt"](case,mode,*hashes))


def change_plane(row, stage, index):
    proof = row["active_kv"]
    planes = proof[stage]["planes"].copy()
    planes[index] = "1"*64
    n = proof[stage]["active_tokens"]
    proof[stage] = V["kv"]["mark"]("k32", proof["prompt_sha256"],32704,n,planes)
    if stage == "prefill":
        proof["prefix_after_decode"] = proof[stage]["sha256"]


class Review(unittest.TestCase):
    def setUp(self):
        self.rows = [fixture("sham",mode) for mode in V["MODES"]]

    def test_order_and_positive_controls(self):
        for case in V["PROMPTS"]:
            r,s,c = [fixture(case,mode) for mode in V["MODES"]]
            result = V["compare"](case,r,s)
            self.assertFalse(result["candidate_checked"])
            self.assertTrue(result["controls_match"])
            result = V["compare"](case,r,s,c)
            self.assertIsNone(result["first_difference"])
            self.assertEqual(result["changed_final_planes"],[])
        self.assertEqual([V["anchors"](case)[42] for case in ("sham","original","exchange")],[22,17,17])

    def test_identity_and_scope(self):
        a,b,c = self.rows
        for rows in ((a,a,c),(a,c,b),(a,b,fixture("original","bf16"))):
            with self.assertRaises(ValueError):
                V["compare"]("sham",*rows)
        for raw in (b"[]",b"[1]\n",b"{}",V["compact"](a["token_ids"])):
            with self.assertRaisesRegex(ValueError,"unauthorized"):
                V["authorize"]("sham",raw)
        for i,path,value in (
            (0,("token_ids",-1),1),(1,("token_ids",54),2),(2,("token_ids",0),0),
            (2,("early_keys","visits"),1290239),(1,("early_keys","bf16_visits"),1),
            (2,("early_keys","first_decode"),32703),(2,("early_keys","last_decode"),32767),
            (1,("early_keys","captures"),[[32640,32703]]),(1,("early_keys","chunks",-1),2),
            (2,("early_keys","sample_sha256"),"1"*64),(2,("early_keys","sidecar_sha256"),"2"*64),
            (2,("early_keys","prompt_sha256"),V["PROMPTS"]["exchange"]),
            (2,("kv_group_size","value"),32),(2,("reused_tokens",),30660),
            (1,("native_active_rows",),32768),(0,("prompt_ids",),[])):
            rows = deepcopy(self.rows)
            obj = rows[i]
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            with self.subTest(i=i,path=path),self.assertRaises(ValueError):
                V["compare"]("sham",*rows)

    def test_rehashed_drift(self):
        for i,stage,j in ((1,"prefill",239),(1,"final",87),(2,"prefill",1),(2,"final",5)):
            rows = deepcopy(self.rows)
            change_plane(rows[i],stage,j)
            with self.subTest(stage=stage,i=i),self.assertRaises(ValueError):
                V["compare"]("sham",*rows)
        change_plane(self.rows[2],"final",6)
        self.assertEqual(V["compare"]("sham",*self.rows)["changed_final_planes"],[6])

    def test_full_trajectory_not_only_visible(self):
        a,b,c = self.rows
        for index in (1,41,42,48,62,63):
            ids = a["token_ids"].copy()
            ids[index] ^= 1
            probe = fixture("sham","bf16",ids)
            report = V["compare"]("sham",a,b,probe)
            self.assertEqual(report["first_difference"],index)
            self.assertEqual(report["same_prefix_to_42"],index >= 42)
            self.assertEqual(report["same_prefix_to_48"],index >= 48)
            self.assertEqual(bool(report["changed_final_planes"]),index < 63)
        c["token_ids"][42] ^= 1
        with self.assertRaises(ValueError):
            V["compare"]("sham",a,b,c)

    def test_key_views(self):
        pos, pieces = 0,[]
        for width in V["CHUNKS"]:
            stop = pos+width
            if stop>32640:
                pieces.append([max(32640,pos),stop])
            pos = stop
        self.assertEqual(pos,32704)
        self.assertEqual(pieces,[[32640,32703],[32703,32704]])
        self.assertEqual(pieces,self.rows[1]["early_keys"]["captures"])
        self.assertEqual(list(range(32640,32704)),[x for lo,hi in pieces for x in range(lo,hi)])
        for blocks in (32,64,128,256):
            for step in range(63):
                n = 32705+step
                # Native pass one partitions every history by t modulo blocks.
                visits = [t for z in range(blocks) for t in range(32640+(z-32640)%blocks,n,blocks)
                          if t < 32704]
                self.assertEqual(sorted(visits),list(range(32640,32704)))
                lane, j = step%32,step//32
                for layer,head,row in ((0,0,0),(10,4,62),(39,7,63)):
                    word = layer*131072+(head*64+row)*256+lane*8+j*2
                    address = layer*129024+((n-32705)*512+head*64+row)*4
                    self.assertEqual(word,2*((((layer*8+head)*64+row)*128)+4*lane+j))
                    self.assertEqual(address,4*(((layer*63+step)*8+head)*64+row))
                    self.assertLess(word,5242880)
                    self.assertLess(address,5160960)
        self.assertEqual(address+4,5160960)
        self.assertEqual(5160960,4*V["VISITS"])

    def test_optional_private_source(self):
        if PARENT is None:
            self.skipTest("pass --parent for the original source pins and generated Metal check")
        files, raw = S["render"](PARENT)
        self.assertEqual(S["digest"](raw),V["STAGE"])
        receipt = json.loads(raw)
        self.assertEqual(receipt["prompts"],{"32704/"+k:v for k,v in V["PROMPTS"].items()})
        self.assertEqual(receipt["key_interval"],[32640,32704])
        self.assertEqual(receipt["decode_interval"],[32704,32767])
        old = (PARENT/"Sources/OscillaEngine/Metal/LongContext.hpp").read_text()
        new = files["Sources/OscillaEngine/Metal/LongContext.hpp"].decode()
        self.assertTrue(new.startswith(old.split(')metal";')[0]))
        self.assertEqual(new.count("osc_cache_attention4_tail("),1)
        self.assertIn("t >= 32640u && t < 32704u",new)
        self.assertIn("as_type<uint>(key[j])",new)
        self.assertEqual(new.count("float4 val = osc_unpack4(vc, vs, vb, index, lane);"),3)
        with self.assertRaises(ValueError):
            S["shader"](old.replace("osc_cache_attention4_gqa5(", "changed("))


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--parent",type=Path)
    opts, rest = parser.parse_known_args()
    PARENT = opts.parent
    unittest.main(argv=[__file__,*rest])
