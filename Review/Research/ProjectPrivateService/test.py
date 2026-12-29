"""No checkout or native execution required for replay and geometry tests."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
D=runpy.run_path(str(HERE/"diagnose.py"))
S=D["S"]
H,ST=S["Head"],S["STAGE"]
orig=runpy.run_path(str(HERE.parent/"ProjectPathCheck/test_service.py"))
PIN=sha256(bytes(151936*2)).hexdigest()
parser=ArgumentParser(add_help=False)
parser.add_argument("--base",type=Path)
parser.add_argument("--xcode",type=Path)
parser.add_argument("--swift",action="store_true")
opt,rest=parser.parse_known_args()


def fixture(n,arm,route="agent_a"):
    args=list(orig["example"](n,"conventional",route))
    if route=="alone": args=list(orig["example"](n,"conventional",route,"alone"))
    m=args[3]
    t=m["service"]["eval_end_ns"][-1]
    a=S["NROWS"][n]
    m["projection"]=dict(arm=arm,issued=2,checked=2,preload_rows=a,forward_rows=a,
                        projected_rows=32 if arm=="tail32" else a,words=151936,
                        full_sha256=PIN,measured_sha256=PIN,check_start_ns=t+1,check_end_ns=t+3)
    args[5]=arm
    return args


def rows(n):
    r=[]
    for job,arm in zip(*H.schedule(n,"screen"),strict=True):
        item=H.verify(*fixture(n,arm,"alone" if job[2]=="alone" else "agent_a"))
        # Synthetic realistic scale for the policy only, no counterfactual gain.
        delay=170_000_000 if arm=="tail32" else 176_000_000
        item.update(command=job,arm=arm,value=int(job[3]),missed_polls=0,swapouts=0,
                    sampled_peak_bytes=10<<30,sampled_below_12_gib=True,
                    private_ns=delay,submit_ns=delay+10,intended_ns=delay+100,first_callback_ns=delay+5)
        r.append(item)
    return r,dict(n=n,profile="screen")


class Check(unittest.TestCase):
    def test_previous(self):
        p=D["report"]()
        self.assertAlmostEqual(p["service_ratio"],1.2896562754362646)
        self.assertEqual(p["input_ratio"],1.25)
        self.assertEqual(p["service_short"]["admission_to_buffers_active_bytes"],62488580)
        self.assertFalse(p["physical_gain_measured"] or p["gpu_dispatch_observed"])
        self.assertEqual(p["warm_short"]["ids"],p["warm_long"]["ids"])
        self.assertNotEqual(p["warm_short"]["active_sha256"],p["warm_long"]["active_sha256"])

    def test_shapes(self):
        self.assertEqual(D["qmm"](1)["route"],"vector")
        self.assertEqual(D["qmm"](12)["route"],"vector")
        self.assertEqual({D["qmm"](n)["groups"] for n in range(13,33)},{2374})
        self.assertEqual(D["qmm"](33)["bm"],64)
        for n,count in [(128,2),(160,3)]:
            r=D["geometry"](n)
            self.assertEqual(r["original"]["groups"],2374*count)
            self.assertEqual(r["tail32"]["split"],1)
            self.assertEqual(r["omitted_logits_bytes"],(n-32)*151936*2)
            self.assertEqual(r["kv_reserved_bytes"],23592960)
        for n in (0,True,2049):
            self.assertRaises(ValueError,D["qmm"],n)

    def test_natural(self):
        self.assertEqual(H.options("tail32"),dict(H.options("full"),OS_PROJECT_PRIVATE_HEAD="tail32"))
        self.assertRaises(ValueError,H.options,"one")
        self.assertEqual(H.files()["earlier"]["policy"],S["PIN"])
        for n in (8192,32704):
            for arm in S["ARMS"]:
                for route in ("agent_a","alone"):
                    r=H.verify(*fixture(n,arm,route))
                    self.assertEqual((r["word_count"],r["vector_check_ns"]),(151936,2))
                    self.assertEqual(r["eval_wait_ns"],[5,10])
                    self.assertEqual(r["on_time_service"],route=="agent_a")

    def test_reject(self):
        for what in ("arm","sliced","preload","sample","word","miss","before","after",
                     "prior","wrong_model","issuer","eval","cache","nested","reserve","narrow"):
            a=fixture(32704,"tail32")
            m,e=a[3],a[2]
            v=m["projection"]
            if what=="arm": v["arm"]="full"
            if what=="sliced": v["forward_rows"]=32
            if what=="preload": v["preload_rows"]=32
            if what=="sample": v["projected_rows"]=1
            if what=="word": v["words"]-=1
            if what=="miss": v["measured_sha256"]="0"*64
            if what=="before": v["check_start_ns"]-=3
            if what=="after": v["check_end_ns"]+=30
            if what=="prior": m["preload"]["ids"][-1]-=1
            if what=="wrong_model": e["agent_a"]["ids"][0]+=1
            if what=="issuer": v["issued"]=1
            if what=="eval": m["service"]["eval_counts"]=[241]
            if what=="cache": e["chat"]["cache_sha256"]="0"*64
            if what=="nested": e["agent_b"]["reused"]=0
            if what=="reserve": e["chat"]["admission"]["tail"]+=1
            if what=="narrow": m["service"]["forward_rows"]=32
            with self.subTest(what=what),self.assertRaises((ValueError,AssertionError)):
                H.verify(*a)

    def test_complete(self):
        for n in (8192,32704):
            r,p=rows(n)
            result=H.outcome(r,p)
            self.assertTrue(result["complete"] and result["measured_gate"])
            self.assertEqual(result["advance"],n==8192)
            self.assertEqual((result["matched_vectors"],result["matched_active_states"]),(16,32))
            self.assertFalse(result["paired_p95_established"] or result["release_qualified"])
            self.assertFalse(H.outcome(r[:15],p)["advance"])
            r[-1]["preload_vector_sha256"]="a"*64
            self.assertRaises(ValueError,H.outcome,r,p)

    def test_hold(self):
        r,p=rows(8192)
        for reason in ("memory","defer","short","full","idle","swap","receipt","callback"):
            t=deepcopy(r)
            for x in t:
                if x["arm"]!="tail32": continue
                if reason=="memory": x["sampled_peak_bytes"]+=1
                if reason=="defer": x["on_time_service"]=False
                if reason=="short": x["private_ns"]+=4_000_000
                if reason=="full": x["finish_ns"]*=2
                if reason=="idle" and x["mode"]=="alone": x["submit_ns"]*=2
                if reason=="swap": x["swapouts"]=1
                if reason=="receipt": x["missed_polls"]=1
                if reason=="callback": x["first_callback_ns"]*=2
            with self.subTest(reason=reason):
                self.assertFalse(H.outcome(t,p)["advance"])

    @unittest.skipUnless(opt.base,"supply pinned root with --base")
    def test_source(self):
        before,after=ST["inventory"](opt.base),ST["generate"](opt.base)
        self.assertEqual({k for k in before if before[k]!=after[k]},
                         {ST[k] for k in ("READER","SERVICE","WARM","BUILD")})
        self.assertEqual(ST["digest"](after),H.source)
        reader=after[ST["READER"]].decode()
        order=["let head = agent == 2 ? privateHead", "try head.project(", "let finalRow =",
               "try service.evaluate(", "try head.confirm(", "let buffers = try tail.buffers(",
               "let sink = TokenSink"]
        places=[reader.index(q,reader.index(order[0])) for q in order]
        self.assertEqual(places,sorted(places))
        self.assertIn(ST["ORIGINAL"],reader)
        self.assertNotIn("head.project",before[ST["READER"]].decode())
        code=after[ST["SERVICE"]].decode()
        self.assertIn("let hidden = model.model(input.tokens, cache: cache)",code)
        self.assertIn("let tail = hidden[0..., (rows - 32)..<rows, 0...]",code)
        self.assertIn("let small = live && mode == .tail32",code)
        with tempfile.TemporaryDirectory(dir=HERE) as t:
            out=Path(t)/"out"
            ST["stage"](opt.base,out,xcode=opt.xcode)
            ST["stage"](opt.base,out,True)
            subprocess.run(["/bin/bash","-n",str(out/ST["BUILD"])],check=True)
            self.assertRaises(FileExistsError,ST["stage"],opt.base,out)
            (out/ST["WARM"]).write_text("wrong")
            self.assertRaises(ValueError,ST["stage"],opt.base,out,True)
            self.assertRaises(ValueError,ST["generate"],out)

    @unittest.skipUnless(opt.swift,"--swift for model-free Swift word tests")
    def test_bf16(self):
        with tempfile.TemporaryDirectory(dir=HERE) as t:
            s=Path(t)/"test.swift"
            s.write_text((HERE/"ProjectionWords.swift.in").read_text()+"""
enum LiveError: Error { case boundary }
var bytes = Data(repeating: 0, count: 2 * 151936)
let expected = try ProjectionWords.proof(bytes, count: 151936)
print(expected)
for offset in [0, 75555, 151935] {
    bytes[2 * offset + 1] = 128
    let changed = try ProjectionWords.proof(bytes, count: 151936)
    precondition(expected != changed)
    bytes[2 * offset + 1] = 0
}
for word: UInt16 in [0x7f80, 0xff80, 0x7fc1] {
    bytes[2] = UInt8(truncatingIfNeeded: word)
    bytes[3] = UInt8(word >> 8)
    precondition((try? ProjectionWords.proof(bytes,count: 151936)) == nil)
}
precondition((try? ProjectionWords.proof(Data(bytes.prefix(10)), count: 5)) == nil)
""")
            env=dict(os.environ,TMPDIR=t,CLANG_MODULE_CACHE_PATH=t+"/clang")
            out=subprocess.check_output(["swift","-swift-version","5","-module-cache-path",
                  t+"/modules","-DOS_PROJECT_SERVICE",str(s)],env=env,text=True)
            self.assertEqual(out.strip(),PIN)


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*rest])
