"""Public source composition and fabricated metadata only."""
import argparse
from copy import deepcopy
import json
from math import prod
from pathlib import Path
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
S = R["S"]
p = argparse.ArgumentParser(add_help=False)
p.add_argument("--repo",type=Path,default=S["ROOT"])
args,rest = p.parse_known_args()
ROOT = args.repo.resolve(strict=True)


def synthetic(style, ids=None, **changes):
    tokens = list(range(64)) if ids is None else ids
    packed = lambda value: json.dumps(value,separators=(",",":")).encode()
    state = dict(R["FIXED"],prompt_sha256="a"*64,prompt_after_sha256="b"*64,active_sha256="c"*64,
                 tokens_sha256=S["sha"](packed(tokens)),**dict(zip(R["TIMES"],range(10,110,10))))
    state.update(changes)
    return R["expected"](style)+b"TIMED_STATE "+packed(state)+b"\n",tokens


def views(start):
    result = {}
    base = 0x400000
    for name,(shape,strides,dtype) in R["specs"](start).items():
        size = prod(shape)*(4 if dtype=="u32" else 2)
        result[name] = [shape,strides,dtype,size,base]
        base += size
    posts = []
    for i in range(4):
        m=min(512,8191-start-i*512)
        posts.append([(1,m,5120),(5120,1),"bf16",m*10240,result["post"][4]+i*512*10240])
    return result,posts


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=S["inputs"](ROOT)
        cls.parent=S["shadow"](cls.src)
        cls.out=S["_compose"](cls.src,cls.parent,False).decode()

    def test_public_identity(self):
        report=S["dry"](ROOT)
        self.assertEqual(report["public_shadow"],"38f5d3f7d1212fd7a71292a8265ae01005c547156d716e00b57fc9cd7eab0535")
        self.assertFalse(any(report[k] for k in ("tested_numerically","mixed","dispatch","checked_historical")))
        self.assertRaises(ValueError,S["historical"],ROOT,self.parent.encode())
        self.assertRaises(ValueError,S["historical"],ROOT,b"")

    def test_original_route(self):
        text=self.out
        self.assertIn(S["literal"](self.src[S["EXT"]],"PROJECTIONS"),text)
        self.assertEqual(text.count("M5Packed.run("),1)
        self.assertIn("wrapper.wired(owner,7*l+r,modes[r],widths[r])",text)
        self.assertIn("installed === owner",text)
        self.assertIn("guard !(p is M5ExtendedProjection)",text)
        self.assertIn("let query = index == 39 ? nil",text)
        self.assertLess(text.index("try Bridge8.checkRequest("),text.index(S["RESERVE"]))
        self.assertLess(text.index("try d.hashes"),text.index("guard let proof = bridgeProof"))
        self.assertEqual(text.count("try bridge.prepare("),1)
        self.assertLess(text.index(S["FINISH"]),text.index("model.nextTokenLogits("))
        self.assertIn(S["timed"](self.parent,self.src[S["TIMED"]]).split(S["FINISH"])[1],text)
        for token in ("M5Unified.", "metalKernel(", "ReaderWave.", "BandPacked.run("):
            self.assertNotIn(token,text)

    def test_shadow_cannot_skip_owner_or_append(self):
        for a in ("private let packed: QuantizedKVCache", "try M5ExtendedProjection.install(",
                  "projection.slot = changes.count","packed.updateQuantized(keys: keys, values: values)",
                  "dense[.ellipsis,", S["FINISH"], "model.nextTokenLogits("):
            self.assertRaises(ValueError,S["_compose"],self.src,self.parent.replace(a,""),False)

    def test_inline_topology_without_historical_bytes(self):
        # A source-only structural double. The hash gate must reject it.
        old=self.parent
        a=S["section"](old,S["REMAIN"],S["FINISH"])
        old=old.replace(a,S["INLINE"]).replace("native.promptModel(directory, densePrefill: densePrefill, split: splitCount)",
                                              "native.promptModel(directory)")
        old=old.replace("let prefillStep = prefill.resolvedStepSize()", "let prefillStep = 2048")
        old=old.replace("let input = LMInput(tokens: MLXArray(prompt.dropFirst(independent ? 0 : reused).map(Int32.init)))",
                        "let suffix = MLXArray(prompt.dropFirst(reused).map(Int32.init))").replace("input.text.tokens.size","suffix.size")
        self.assertRaises(ValueError,S["historical"],ROOT,old.encode())
        plan=S["_compose"](self.src,old,True).decode()
        self.assertIn("let input = LMInput(tokens: suffix)",plan)
        self.assertEqual(plan.count("try model.prepare("),2)
        self.assertIn("rem = originalRem",plan)
        self.assertRaises(ValueError,S["_compose"],self.src,old.replace("chunking: .balanced","chunking: .other"),True)

    def test_symbolic_all_producers(self):
        total=0
        for start in (2048,4096,6144):
            a,b=views(start)
            for _ in range(39):
                total+=R["verify_layout"](start,a,b)
        self.assertEqual(total,490653696)
        self.assertEqual(R["expected"]("stride").splitlines()[1],b"BRIDGE8 stride 160 156 117 117 490653696")

    def test_layout_drift(self):
        check=R["verify_layout"]
        a,b=views(6144)
        self.assertRaises(ValueError,check,0,a,b)
        self.assertRaises(ValueError,check,4096,a,b)
        for key,idx,value in (("q",1,(2047*128,128,1)),("k",1,(9728*128,128,1)),
                              ("v",1,(128,1024,1)),("heads",0,(1,2047,40,128)),
                              ("gw",1,(641,1)),("gs",2,"u32"),("ub",3,0),
                              ("dw",4,2**64-16),("hidden",4,123),("ow",4,a["gw"][4])):
            bad=deepcopy(a)
            bad[key][idx]=value
            self.assertRaises(ValueError,check,6144,bad,b)
        for idx,value in ((0,(1,512,5120)),(4,b[3][4]+16),(4,b[2][4]),(3,512*10240)):
            bad=deepcopy(b)
            bad[-1][idx]=value
            self.assertRaises(ValueError,check,6144,a,bad)
        self.assertRaises(ValueError,check,6144,a,b[:3])

    def test_pair_numeric_only(self):
        anchor=synthetic("off")
        for mode in ("off","full","stride"):
            result=R["compare"](anchor,synthetic(mode,turn_ns=101),mode)
            self.assertEqual(result["ids"],64)
            self.assertFalse(result["dispatch"] or result["timing"])
        for key,val in (("key_group",32),("route","ref"),("active_rows",8256),
                        ("reused",False),("prompt_sha256","1"*64),("tokens_sha256","2"*64),
                        ("prompt_after_sha256","3"*64),("active_sha256","4"*64),("first_ns",1000)):
            self.assertRaises(ValueError,R["compare"],anchor,synthetic("full",**{key:val}),"full")
        self.assertRaises(ValueError,R["compare"],anchor,synthetic("full",list(range(1,65))),"full")
        self.assertRaises(ValueError,R["compare"],anchor,synthetic("off"),"full")
        raw,tokens=synthetic("stride")
        for bad in (raw.replace(b"490653696",b"490653695"),raw.replace(b"1092",b"1091"),
                    raw+b"\n",raw[:-1],raw.replace(b'"count":64',b'"count":64,"count":64')):
            self.assertRaises(ValueError,R["compare"],anchor,(bad,tokens),"stride")

    def test_rates_are_conditional(self):
        data=R["bounds"](ROOT)
        self.assertEqual(data[8192]["old30"]["min_effective_tops_free_other_work"],32.9202)
        for n in (8192,32704):
            x=data[n]
            self.assertFalse(x["candidate_measured"])
            self.assertLess(x["proxy_effective_tops"],x["old30"]["min_effective_tops_free_other_work"])
            self.assertLess(x["conditional_only_pct"]["hot"],x["old30"]["required_current_cut_pct"])
            self.assertGreater(x["current30"]["min_effective_tops_free_other_work"],40)


if __name__=="__main__":
    unittest.main(argv=[__file__,*rest])
