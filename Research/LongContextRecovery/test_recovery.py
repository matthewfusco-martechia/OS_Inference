"""Small source and byte fixtures. No native actions or private inputs."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE/"components.py"))
L = C["L"]
R = runpy.run_path(str(HERE/"review.py"))
X = L["PROFILE"]


class Capacity(unittest.TestCase):
    def test_charges(self):
        v = L["ledger"]()
        self.assertEqual((v["pitch"],v["future_rows"],v["bytes_per_row"]),(33792,2560,54528))
        self.assertEqual((v["persistent"],v["future"],v["workspace"]),(1842610176,139591680,458489856))
        self.assertEqual(v["required"],2440691712)
        self.assertEqual(v["added_per_full_decode_sweep"],sum((32704+i)*5888 for i in range(1,64)))
        self.assertEqual(v["headroom"],243662848)
        self.assertTrue(L["ledger"](8)["fits"])
        self.assertFalse(L["ledger"](9)["fits"])
        for n in (-1,True,4.0,41):
            with self.assertRaises(ValueError):
                L["ledger"](n)

    def test_allocation_count_no_duplicate_planes(self):
        for profile,count in (("k32",240),(X,232)):
            for n in (33792,2560):
                sizes=[]
                for i in range(40):
                    strides = L["strides"](profile,i)
                    self.assertEqual(strides[:3],(64,8,8))
                    dense = profile==X and i in (5,15,25,35)
                    self.assertEqual(strides[3:],(256,0,0) if dense else (64,4,4))
                    sizes.extend(b*8*n for b in strides if b)
                self.assertEqual(len(sizes),count)
                self.assertEqual(sum(sizes),n*(54528 if profile==X else 48640))
                self.assertTrue(all(b%16384==0 for b in sizes))

    def test_unused_alias_and_layout(self):
        spans=[]; cursor=1<<20
        for i in range(40):
            for width in L["strides"](X,i):
                n=width*8*33792
                spans.append((cursor if n else 0,n))
                cursor += n
        self.assertEqual(L["check_maps"](X,spans),L["ledger"]()["persistent"])
        for idx,repl in ((34,(1<<20,0)),(33,(spans[33][0],64*8*33792)),(1,(spans[0][0],spans[1][1])),
                         (3,(3,spans[3][1])),(0,(2**64-16384,spans[0][1]))):
            bad=spans.copy(); bad[idx]=repl
            with self.assertRaises(ValueError):
                L["check_maps"](X,bad)
        with self.assertRaises(ValueError):
            L["check_maps"]("k32",spans)

    def test_no_warm_or_unfunded_route(self):
        request = dict(profile=X,rows=32704,limit=64,reused=0,shared=False,allocated=0,kv_budget=L["CAP"])
        self.assertTrue(L["admit"](**request)["fits"])
        for change in (dict(profile=None),dict(rows=8192),dict(limit=63),dict(reused=2044),
                       dict(shared=True),dict(allocated=1),dict(kv_budget=2440691711),dict(kv_budget=1<<34)):
            with self.assertRaises(ValueError):
                L["admit"](**(request|change))


class Values(unittest.TestCase):
    def test_all_finite_words(self):
        checked=0
        for i in range(0,65536,1024):
            valid = [j for j in range(i,i+1024) if j & 0x7f80 != 0x7f80]
            values = valid+[0]*(1024-len(valid))
            row = 32703+i//1024
            memory = L["append"](values,row)
            # Read in a different geometry from the writer, five queries per KV head.
            out = [word for h in range(8) for lane in range(32)
                   for word in L["read_lane"](memory,h,row,lane)]
            self.assertEqual(out,values)
            checked += len(valid)
        self.assertEqual(checked,65280)

    def test_boundaries_padding_and_snapshots(self):
        memory = {}
        for row in (0,2043,2044,30659,30660,32702,32703,32704,32766):
            words = [((row*37+i*13)%0x7f80) for i in range(1024)]
            writes = L["append"](words,row)
            self.assertTrue(memory.keys().isdisjoint(writes))
            memory.update(writes)
            for h in range(8):
                self.assertEqual(memory[2*(h*33792*128+row*128+127)],words[h*128+127])
        for row in (32767,33791):
            for h in range(8):
                self.assertNotIn(2*(h*33792*128+row*128),memory)
        for item in (0x7f80,0x7fff,0xff81,-1,0x10000,True):
            with self.assertRaises(ValueError):
                L["append"]([item]+[0]*1023,0)
        for row in (-1,33792,True):
            with self.assertRaises(ValueError):
                L["append"]([0]*1024,row)

    def test_a_real_affine_loss_without_a_model(self):
        # A V64 group containing 0 and 15 uses delta -1, origin 15.
        # Channel 1 holds a quarter. Rounding 14.75 to 15 erases it.
        values = [0,0x3e80,0x4170]+[0]*1021
        memory = L["append"](values,32704)
        self.assertEqual(L["read_lane"](memory,0,32704,0)[1],0x3e80)
        self.assertEqual(15-round(15-.25),0)


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {k:v.decode() for k,v in C["render"]().items()}

    def test_locked_recipe(self):
        receipt = C["receipt"]()
        self.assertFalse(receipt["compiled"] or receipt["model_run"] or receipt["launch_allowed"])
        self.assertEqual(set(self.files),{C[k] for k in ("ENGINE","PROMPT","KERNEL","BACKEND")})
        raw = (json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode()
        self.assertEqual(sha256(raw).hexdigest(),"700898e27dc67ae58b5781186b51e81c687d7f7ac46ac335d9b3769a71edb2b2")
        with self.assertRaises(ValueError):
            C["load"](HERE/"layout.py","0"*64)

    def test_dispatch_shape_and_reduction(self):
        text = self.files[C["KERNEL"]]
        get = lambda name:C["function"](text,name)
        a,b = get("osc_exact_value_append"),get("osc_exact_value_gqa5")
        for s,n in ((a,8),(b,11)):
            self.assertEqual([int(v) for v in re.findall(r"\[\[buffer\((\d+)\)\]\]",s)],list(range(n)))
            self.assertNotIn("isValue",s)
        self.assertIn("device const ushort *value",a)
        self.assertIn("vc[dst+1u] = value[src+1u]",a)
        self.assertIn("float(vc[index*128u + 4u*lane + d])",b)
        self.assertNotIn("osc_unpack4(vc",b)
        ordinary = get("osc_cache_attention4_gqa5")
        for x in (ordinary,b):
            self.assertIn("osc_unpack_narrow(kc, ks, kb, index, lane)",x)
        self.assertEqual(ordinary.split("index, lane);\n        float4 val")[1].split(";",1)[1],
                         b.split("4u*lane + d]);",1)[1])
        backend = self.files[C["BACKEND"]]
        self.assertLess(backend.index("dispatch(exactAppend,"),backend.index("dispatch(exactRead,"))
        self.assertIn("cache[j+4] == nil",backend)
        self.assertEqual(backend.count("size(c.kv_heads*2,3),size(32)"),2)

    def test_native_and_prompt_masks(self):
        swift,cpp = (self.files[C[k]] for k in ("PROMPT","ENGINE"))
        self.assertIn('kvBits == 4, !densePrefill, splitPrefill == .off',swift)
        self.assertIn('flags["OS_RESEARCH_VALUE"] == (exactValues ? "k32-vbf4" : "k32")',swift)
        self.assertIn("[5, 15, 25, 35].contains(Int(i))",swift)
        self.assertEqual(re.findall(r"layer==(\d+)",cpp),["5","15","25","35"])
        self.assertIn("step",self.files[C["BACKEND"]])
        self.assertIn("typed?.writes == 17",swift)
        self.assertIn("kv[i].data==nullptr && kv[i].bytes==0",cpp)
        self.assertIn("prior+kv[j].bytes<=at || at+bytes<=prior",cpp)
        self.assertIn("!project && packed",cpp)
        self.assertIn("exact[] = {64,8,8,256,0,0}",cpp)
        part = swift[swift.index("private final class DenseValueLayer:"):]
        self.assertIn("quantized(keys, groupSize: 32",part)
        self.assertIn("planes[3][.ellipsis, start..<end, 0...] = values",part)
        self.assertNotIn("quantized(values",part)
        self.assertNotIn("QuantizedKVCache",part)
        self.assertIn("withExtendedLifetime((tensors, sink))",swift)


class Evidence(unittest.TestCase):
    def test_reviewed_ceiling(self):
        d = R["review"]()
        self.assertEqual(d["measured"]["deduplicated"],dict(questions=10,right=61,fields=64,strict_stopped=8))
        self.assertEqual(d["upper_bound_on_seen_gains"],dict(positions=3,answers=2))
        self.assertEqual(d["measured"]["gaps_at_correct_histories"]["sham"],dict(index=42,raw_gap=4.5))
        self.assertEqual(d["measured"]["digit_43_birch_minus_cedar"],[5.25,-4.0])
        self.assertIsNone(d["accuracy"])
        self.assertIsNone(d["physical_peak"])
        self.assertFalse(d["launch_allowed"])

    def test_all_orders_preserved_and_no_forced_credit(self):
        controls = R["controls"]()
        d = R["read"](R["EVIDENCE"]/"choice-01/verified.json",R["PINS"]["choice-01"])
        for case in d["cases"]:
            name = case["name"]
            base = controls[name]
            ids = case["token_ids"]
            grade = lambda reply:R["answer"](base,ids,reply,base["prompt"])
            self.assertEqual(grade(ids)["through_stop_exact"],name=="exchange")
            tail_only = ids[:-1]+[ids[-1]+1]
            self.assertIsNone(grade(tail_only)["first_changed_visible"])
            self.assertEqual(grade(tail_only)["through_stop_exact"],name=="exchange")
            capped = ids[:base["stop"]]+[198]*(64-base["stop"])
            self.assertFalse(grade(capped)["through_stop_exact"])
            self.assertIsNone(grade(capped)["stop_index"])
            # Synthetic fully correct reply, never an observed candidate.
            full = [220 if c==" " else 15+int(c) for c in " ".join(base["expected"])]+[151645]+[198]*8
            self.assertTrue(grade(full)["through_stop_exact"])
            self.assertEqual(grade(full)["first_changed_visible"],{"original":48,"sham":42,"exchange":None}[name])
            for i in (0,42,48,54,55):
                bad = full.copy()
                bad[i] = 151645 if i<55 else 151643
                self.assertFalse(grade(bad)["through_stop_exact"])
            with self.assertRaises(ValueError):
                R["answer"](base,ids[:-1]+[ids[-1]+1],full,base["prompt"])
            with self.assertRaises(ValueError):
                R["answer"](base,ids,full,controls["baseline"]["prompt"])


if __name__=="__main__":
    unittest.main()
