"""CPU-only evidence, scalar indexing and source guards. No MLX or Metal execution."""
from copy import deepcopy
from pathlib import Path
import runpy
import struct
import sys
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"review.py"))
M = R["STAGE"]
STAMP = "8e14486f5aa896f52c2ef0b7237b19d2b28aadb6bacf66a9fe6cda011f4e79f7"
PARENT = None
if "--parent" in sys.argv:
    i = sys.argv.index("--parent")
    PARENT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.short = R["published"]("rc-8192-01")
        cls.original = R["published"]("rs-8192-01")

    def test_replay(self):
        d=R["review"]()
        self.assertFalse(d["allocation_credit"])
        self.assertIsNone(d["peak_savings_bytes"])
        self.assertEqual(d["original_32k"]["excess_bytes"],57100736)
        self.assertIsNone(d["original_32k"]["phase"])
        self.assertEqual(d["original_32k"]["agent_failures"],["fresh-a","fresh-edited-a","fresh-edited-b"])
        self.assertEqual(d["cap_8k"]["standalone_chat_delta_bytes"],1265115176)
        self.assertEqual([x["all_maxima_before_first"] for x in d["original_8k"]],[True,True,False,False])
        for case,k in zip(d["cap_8k"]["cases"],(3,3,6,6),strict=True):
            self.assertTrue(case["process"]["all_maxima_before_first"])
            self.assertEqual(case["process"]["before_first_samples"],k)
            self.assertEqual(case["mlx_peak_first_seen"],"chat_end")
            self.assertEqual(case["difference_from_standalone_chat_bytes"],0)
            self.assertEqual(set(case["kv_model_residual_bytes"].values()),{0})
            self.assertGreater(case["max_cache_at_marks_bytes"],192<<20)

    def test_fail_closed(self):
        ix=self.short[3]
        with self.assertRaises(ValueError):
            R["sealed"](R["ARCHIVE"]/"rc-8192-01/data",ix["pin"],"f"*64)
        for name in ("cache","pointer","sample","ledger","active","id","offset"):
            s=deepcopy(self.short[:3])
            r=s[2][6]
            if name=="cache": r["phases"]["marks"][6]["limit"]+=1
            if name=="pointer": s[0]["original"]["stamp"]="f"*64
            if name=="sample": r["phases"]["poll_ns"]+=1
            if name=="ledger": r["row"]["admissions"][3]["held_private_bytes"]-=1
            if name=="active": r["row"]["turns"][-1]["usage"]["cache_sha256"]="a"*64
            if name=="id": r["row"]["turns"][-1]["ids"][-1]+=1
            if name=="offset": r["row"]["entry_offset_ns"]=r["elapsed_ns"]
            with self.subTest(name=name), self.assertRaises(ValueError):
                R["summarize"](s,8192,self.original)

    def test_admission_and_batched_volume(self):
        for n,i,required,held,packed,dense in (
            (8192,6,720,607.5,9436032,33550336), (8192,8,900,787.5,7077888,25165824),
            (8192,9,810,697.5,7077888,25165824), (32704,6,1800,1687.5,37673856,133951488),
            (32704,8,3060,2205,0,0), (32704,9,2430,2317.5,21192192,75350016)):
            g=R["geometry"](n,i)
            self.assertEqual(g["kv_required_bytes"],required*2**20)
            self.assertEqual(g["retained_kv_bytes"],held*2**20)
            self.assertEqual(g["concatenation_pair_bytes"],packed)
            self.assertEqual(g["unchanged_dense_pair_bytes"],dense)
            self.assertEqual(g["nominal_39_layer_volume_bytes"],39*packed)
            self.assertEqual(g["served"],required<=2560)
        self.assertLess(37673856,12942002624-(12<<30))

    def synthetic(self,i,arm):
        record=deepcopy(self.short[2][i])
        b=next(t for t in record["row"]["turns"] if t["role"]=="b")
        a,c=record["phases"]["marks"][8:10]
        marks=[[t,m["active"],m["cache"],m["peak"]] for t,m in
               ((b["start_ns"]+1,a),(b["first_ns"]-1,c))]
        record["row"]["history"]=dict(M["expected"](8192,i,arm),marks=marks)
        return record

    def test_new_receipt(self):
        for i in (6,7,8,9):
            for arm in M["ARMS"]:
                r=self.synthetic(i,arm)
                prior=self.short[2][i]
                self.assertEqual(M["strip_history"](r["row"],8192,i,arm),prior["row"])
                d=R["trial_window"](r,prior,8192,i,arm)
                self.assertEqual(d["timing"],arm!="audit")
                self.assertEqual(d["window_bytes"],d["process"]["process_bytes"])
        r=self.synthetic(6,"history")
        r["row"]["history"]["marks"][1][0]=r["row"]["history"]["marks"][0][0]+1
        self.assertIsNone(R["trial_window"](r,self.short[2][6],8192,6,"history")["window_bytes"])

    def test_bad_trials(self):
        for key,val in (("prefix_capacity",6143),("chunk_rows",2048),("slot",True),
                        ("candidate_graphs",39),("compared_bytes",0),("marks",[]),("arm","history")):
            r=self.synthetic(6,"audit")
            r["row"]["history"][key]=val
            with self.subTest(key=key), self.assertRaises(ValueError):
                M["strip_history"](r["row"],8192,6,"audit")
        r=self.synthetic(6,"history")
        r["row"]["history"]["marks"][0][0]=r["row"]["turns"][-1]["start_ns"]
        with self.assertRaises(ValueError):
            M["strip_history"](r["row"],8192,6,"history")
        r=self.synthetic(6,"history")
        r["row"]["snapshots"][-1]["0"]="b"*64
        with self.assertRaises(ValueError):
            R["trial_window"](r,self.short[2][6],8192,6,"history")

    def test_refused_job_observes_zero(self):
        proof=M["expected"](32704,8,"history")
        self.assertEqual([proof[k] for k in ("sites","candidate_graphs","compared_bytes")],[0,0,0])
        obj=dict(size=32704,run="32704-service-08",action="stock-edited",fit=False,
                 turns=[dict(slot=1,role="b",status="deferred",start_ns=50)],history=dict(proof,marks=[]))
        self.assertNotIn("history",M["strip_history"](obj,32704,8,"history"))
        obj["history"]["sites"]=40
        with self.assertRaises(ValueError):
            M["strip_history"](obj,32704,8,"history")


def bf16(x):
    u,=struct.unpack("<I",struct.pack("<f",x))
    return (u+0x7fff+((u>>16)&1))>>16


class Scalar(unittest.TestCase):
    """Independent byte decoder vs word indices, poison padding, mixed BF16 live strides."""
    def test_g64_vectors(self):
        heads,prior,capacity,live=8,5,7,3
        end=prior+live
        for side in (0,1):
            raw=bytearray([255])*heads*capacity*64
            scales=[None]*(heads*capacity*2)
            biases=list(scales)
            for h in range(heads):
                for r in range(prior):
                    slot=h*capacity+r
                    for i in range(64):
                        raw[slot*64+i]=(h*7+r*17+i*43+side*29)&255
                    for g in (0,1):
                        scales[2*slot+g]=(1-2*g)*(1+h+side)*0.125
                        biases[2*slot+g]=(r-h+g)*0.25
            # Head-major K and transposed, padded V.
            sh,sr=(128*live,128) if not side else (128,128*(heads+3))
            current=[None]*(heads*sh+live*sr)
            def value(h,r,d):
                return (0x8000 if d==0 else 0x3f00+((h*93+r*57+d*53+side*23)&255))
            for h in range(heads):
                for r in range(live):
                    for d in range(128):
                        current[h*sh+r*sr+d]=value(h,r,d)
            expected=[]
            for h in range(heads):
                for r in range(end):
                    for d in range(128):
                        if r >= prior:
                            expected.append(value(h,r-prior,d))
                            continue
                        slot=h*capacity+r
                        q=(raw[64*slot+(d//2)]>>(4*(d%2)))&15
                        a=slot*2+(d//64)
                        expected.append(bf16(scales[a]*q+biases[a]))
            actual=[None]*(heads*end*128)
            for x in range(16*end):
                word=x&15
                row=x>>4
                for h in range(heads):
                    target=h*end*16+x
                    if row<prior:
                        addr=h*capacity*16+row*16+word
                        k,=struct.unpack_from("<I",raw,addr*4)
                        a=h*capacity*2+row*2+(word>>3)
                    for lane in range(8):
                        out=(bf16(scales[a]*((k>>(4*lane))&15)+biases[a]) if row<prior else
                             current[h*sh+(row-prior)*sr+word*8+lane])
                        self.assertIsNone(actual[target*8+lane])
                        actual[target*8+lane]=out
            self.assertEqual(expected,actual)
            self.assertNotEqual(actual[(prior-1)*128:prior*128],actual[prior*128:(prior+1)*128])
            self.assertEqual(actual[prior*128],0x8000)

    def test_large_geometry_without_allocating_it(self):
        for n in (8192,32704):
            for i in (6,7,8,9):
                x=M["expected"](n,i,"audit")
                extent=x["prefix_rows"]+x["chunk_rows"]
                pitch=x["prefix_capacity"]
                self.assertGreaterEqual(pitch,x["prefix_rows"])
                self.assertLess(extent,n)
                self.assertEqual(8*16*extent*16*2*x["sites"],x["compared_bytes"])
                for width in (16,2):
                    last=7*pitch*width+(x["prefix_rows"]-1)*width+width-1
                    self.assertLess(last,8*pitch*width)
                    self.assertLess(last,2**31)


class Source(unittest.TestCase):
    def test_frozen_source_and_nonalias(self):
        self.assertEqual(M["digest"](M["encode"](M["receipt"]())),STAMP)
        p=M["proof"]().decode()
        self.assertIn("ensureRowContiguous: false",p)
        self.assertIn("mapping === candidate",p)
        self.assertIn("!entered",p)
        self.assertIn("group == 64, bits == 4",p)
        self.assertIn("a.data == b.data",p)
        self.assertIn("withExtendedLifetime((x,y))",p)
        for name in ("keyCodes","valCodes","keyScales","valScales","keyBias","valBias","currentK","currentV"):
            for axis in (1,2,3):
                self.assertIn(f"{name}_strides[{axis}]",p)
        self.assertEqual(p.count("device vec<bfloat16_t, 8>*"),2)
        self.assertNotIn("Memory.clearCache",p)
        self.assertNotIn("Memory.peakMemory =",p)
        self.assertNotIn("packed.update",p)

    @unittest.skipUnless(PARENT,"pass --parent to check the exact reader")
    def test_native_render_only(self):
        inputs=M["F"]["inventory"](PARENT)
        base=M["C"]["render"](inputs)
        new=M["overlay"](base)
        self.assertEqual({k for k in base if base[k]!=new[k]},{M["READER"],M["HOST"]})
        self.assertEqual(M["tree"](new),M["SOURCE"])
        old=base[M["READER"]].decode()
        reader=new[M["READER"]].decode()
        host=new[M["HOST"]].decode()
        for region,end in (("let matched =","var lastService"),("if creating {","let part ="),
                           ("func boundary(","if creating {"), ("let output = withPreparedCache","let active =")):
            self.assertEqual(reader.split(region,1)[1].split(end,1)[0],old.split(region,1)[1].split(end,1)[0])
        for item in ("packed.updateQuantized(","MLXFast.scaledDotProductAttention(",
                     "Memory.clearCache()", "try checkpoint()", "osc_project_budget(",
                     "osc_generate_project(", "dense[.ellipsis, start ..< offset, 0...] = live"):
            self.assertEqual(reader.count(item),old.count(item))
        sequence=["let reserved = try admit(", "let trial = agent == 1 ? history : nil",
                  "try trial.begin(", "let tail = try ProjectTail(", "eval(tail.layers)",
                  "trial?.endChunk()", "try trial?.check()", "try boundary(range.upperBound)",
                  "model.nextTokenLogits(", "osc_generate_project("]
        self.assertEqual(sorted(sequence,key=reader.index),sequence)
        self.assertLess(reader.index("packed.updateQuantized("),reader.index("if let history, start == shared"))
        self.assertLess(host.index('try run("a",0,agentA,interrupt:true)'),host.index("try runner.armHistory("))
        self.assertLess(host.index("try runner.armHistory("),host.index('try run("b",1,agentB,refusal:'))
        for k in (M["READER"],M["HOST"],M["BUILD"]):
            with self.assertRaises(ValueError):
                M["overlay"](dict(base,**{k:base[k]+b" "}))


if __name__=="__main__":
    unittest.main()
