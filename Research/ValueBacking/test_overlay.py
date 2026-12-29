from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE=Path(__file__).resolve().parent
with patch("subprocess.Popen",side_effect=AssertionError("native work")):
    R=runpy.run_path(str(HERE/"review.py"))
    O=R["O"]
    S,P=O["parent"]()
    C=O["prior_review"](S)
    F,D=O["compose"]()
    OLD=S["sources"]()
    path=O["OLD"]/"test_stage.py"
    assert O["sha"](path.read_bytes())=="8d1239592da6b0e1d7088ac245567653f8dede52f68754143fa58215fd7755a7"
    SYNTH=runpy.run_path(str(path))
PIN=O["pin"](D)
MiB=1<<20
SIZES=(4_900_000_201,3_410_000_301)   # synthetic metadata only
W=R["weights"](SIZES)
NATIVE=[25,11341592,11567104,483,0]


def source(name):
    a,=[v for k,v in F.items() if k.endswith("/"+name)]
    return a.decode()


def example(i):
    d=64 if i<2 else 32
    b=P["controls"][str(d)]["budget"]["parts"]
    pitch=b["prompt"]
    tape=33792*(576 if i<2 else 640)
    end0=W+MiB
    end1=W+R["HIDDEN"]+MiB
    end2=end1+pitch
    end3=W+pitch+MiB
    top=W+MiB*2480
    receipt=dict(schema=1,weights=W,pool_limit=0,pool_end=0,held_min=R["HELD"],
         held_checks=680,plane_checks=40,layer_bytes=pitch//40+tape,prompt_bytes=pitch,
         native=NATIVE.copy(),peak=top,windows=[
              [0,end0,W+20*MiB],[end0,end1,end1+16*MiB],[end1,end2,top],[end2,end3,0]])
    return dict(layer=dict(p=d,d=d,mlx_peak=top,backing=receipt,tape_peak=tape),counts=dict(
                observe=i%2,tail_bytes=b["tail"],tap_bytes=MiB+i%2*311296))


def cost(pkt,i=0,sizes=SIZES):
    return R["_account"](i,pkt,sizes,D["controls"]["64" if i<2 else "32"]["budget"])


def synthetic():
    rows,anchors=SYNTH["simulated"]()
    for i,x in enumerate(rows):
        pkt=x["packet"]
        p=example(i)
        pkt["layer"].update(p["layer"])
        x["ledger_peak"]=cost(pkt,i)["ledger_peak"]
        x["stage"]=PIN
        assert R["packet"](O["encode"](pkt))==pkt
    return rows,anchors


class Source(unittest.TestCase):
    def test_integrity(self):
        self.assertEqual(len(F),13)
        self.assertEqual(set(F),set(OLD))
        self.assertEqual({Path(k).name for k in F if F[k]!=OLD[k]},
                         {"PromptReader.swift","MetalBackend.mm"})
        self.assertEqual(O["PARENT"],O["pin"](P))
        self.assertFalse(D["cross_authorized"] or D["launch_allowed"])
        self.assertEqual(D["files"],{k:O["sha"](v) for k,v in F.items()})
        self.assertEqual(len(D["objects"]),20)
        self.assertEqual(D["commands"][-1][-1],D["exe"])
        self.assertEqual(D["release"],P["release"])
        self.assertEqual(PIN,"0d9cf7e3d0b9694d883a826346a3cbcb112a036ffe4cf128876154cc470fc0f8")

    def test_existing_arithmetic(self):
        a=source("PromptReader.swift")
        b=source("MetalBackend.mm")
        prior,=[v.decode() for k,v in OLD.items() if k.endswith("/MetalBackend.mm")]
        self.assertEqual(b[b.index("void MetalBackend::submit"):],prior[prior.index("void MetalBackend::submit"):])
        self.assertIn("cache.update(keys:k,values:v)",a)
        self.assertIn("let p = quantized(v,groupSize:width,bits:4)",a)
        self.assertIn("if index == 39 && !one",a)
        self.assertIn("mask:one ? .none : .causal",a)
        self.assertIn("promptWidth == layout.decoderWidth",a)
        self.assertIn("if (taps && failure.empty())",b)
        self.assertIn("1048576-sizeof(proof)",b)
        self.assertIn("1048576-40+j*8",a)
        self.assertIn("40*24576)..<(1048576-40)",a)

    def test_allocation_and_lifetime_guards(self):
        a=source("PromptReader.swift")
        b=source("MetalBackend.mm")
        self.assertEqual(b.count("= allocate("),25)
        for match in ("b.contents==data && b.length==bytes","b.allocatedSize>=bytes"):
            self.assertIn(match,b)
        for match in ("Memory.bufferSize(tensors+files)","Memory.bufferSize(state+tape+files)",
                      "Memory.bufferSize(held + files)","Memory.bufferSize([raw,data.array])",
                      "guard end >= pinned","Memory.cacheLimit = 0","Memory.cacheMemory == 0",
                      "withExtendedLifetime(hidden)","withExtendedLifetime(held)",
                      "phase.append([start,end,raw])","if expected < 3 { Memory.peakMemory = 0 }"):
            self.assertIn(match,a)
        self.assertNotIn("asData(access:.copy)",a)
        self.assertLess(a.index("try backing.begin()"),a.index("reserve(prompt.count + limit"))
        self.assertLess(a.index("try accounting.boundary(1)"),a.index("try pass(i,&hidden"))
        self.assertLess(a.index("let result = argMax"),a.index("try accounting.boundary(2)"))

    def test_wrong_scope(self):
        with self.assertRaises(ValueError):
            O["parent"](HERE)
        for i in range(4):
            env=R["environment"](i)
            self.assertEqual(env["OS_VALUE_OBSERVE"],str(i%2))
            self.assertEqual(env["OS_VALUE_PHASE"],"64-64" if i<2 else "32-32")
            self.assertEqual(env["OS_VALUE_CASE"],"original")
        for i in (True,4,-1):
            with self.assertRaises(ValueError):
                R["environment"](i)


class Backing(unittest.TestCase):
    def test_control_cost(self):
        for i in range(4):
            r=cost(example(i),i)
            floor=(2368.546875 if i<2 else 2458.546875)*MiB
            self.assertEqual(r["ledger_peak"],floor)
            self.assertEqual(r["within_cap"],True)
            self.assertEqual(r["nonweight_upper"][1],R["rounded"](2480*MiB-R["HELD"]))
            self.assertEqual(r["nonweight_upper"][2],R["HIDDEN"]+MiB+example(i)["layer"]["backing"]["prompt_bytes"])
            self.assertEqual(r["mlx_peak"],W+2480*MiB)
            self.assertEqual(r["direct_native"],NATIVE[2])

    def test_tight_cap(self):
        for i in range(4):
            p=example(i)
            r=cost(p,i)
            limit=R["CAP"]-r["reserve_and_guards"]-r["private_arena"]-r["direct_native"]
            for j in (1,2,3):
                for delta in (0,1):
                    x=deepcopy(p)
                    q=x["layer"]["backing"]
                    q["windows"][j][2]=W+limit+(R["HELD"] if j==2 else 0)+delta
                    q["peak"]=x["layer"]["mlx_peak"]=max(max(v) for v in q["windows"])
                    bill=cost(x,i)
                    self.assertEqual(bill["within_cap"],delta==0)
                    self.assertEqual(bill["ledger_peak"],R["CAP"]+delta*16384)

    def test_no_bleed_between_epochs(self):
        p=example(2)
        q=p["layer"]["backing"]
        # Simulated high before reservation, retained as an outer guard.
        q["peak"]=p["layer"]["mlx_peak"]=q["windows"][0][2]=12*1024*MiB-1
        self.assertTrue(cost(p,2)["within_cap"])
        q["peak"]=p["layer"]["mlx_peak"]=q["windows"][0][2]=12*1024*MiB
        with self.assertRaises(ValueError):
            cost(p,2)

    def test_no_forgiveness(self):
        p=example(0)
        baseline=cost(p)
        for name,wrong in [
                (("schema",),True),(("weights",),W+16384),(("held_min",),R["HELD"]+1),
                (("held_checks",),679),(("plane_checks",),39),(("pool_limit",),1),
                (("pool_end",),1),(("layer_bytes",),0),(("prompt_bytes",),0),
                (("native",0),24),(("native",1),0),(("native",2),NATIVE[2]-16384),
                (("native",3),482),(("native",4),1),(("windows",1,0),W+2*MiB),
                (("windows",2,2),0),(("windows",3,1),W),(("windows",0,2),12<<30),
                (("peak",),W+1800*MiB),(("windows",),[])]:
            with self.subTest(name=name):
                x=deepcopy(p)
                a=x["layer"]["backing"]
                for step in name[:-1]:
                    a=a[step]
                a[name[-1]]=wrong
                with self.assertRaises(ValueError):
                    cost(x)
        for bad in ([True,123],[],[SIZES[0]+MiB,SIZES[1]]):
            with self.assertRaises(ValueError):
                cost(p,0,bad)
        p["layer"]["backing"]["native"][4]=16384
        self.assertEqual(cost(p)["ledger_peak"],baseline["ledger_peak"]+16384)

    def test_canonical(self):
        for bad in (b'{}',b'{"a":0,"a":1}\n',b'{}\n{}\n',b'{"a":NaN}\n',b'[]\n'):
            with self.assertRaises(ValueError):
                R["packet"](bad)

    def test_all_four_and_first_failure(self):
        rows,refs=synthetic()
        def synthetic_prior(s):
            return dict(audit=lambda raw,parent:C["_audit"](raw,parent,refs))
        with patch.dict(O,compose=lambda root:(F,D),parent=lambda root:(S,P),prior_review=synthetic_prior):
            result=R["audit"](rows,PIN,SIZES)
            self.assertTrue(result["reproduced_diagonals"])
            self.assertFalse(result["device_authorized"])
            self.assertEqual(len(result["charges"]),4)
            self.assertIn("backing",rows[0]["packet"]["layer"])
            for i in range(4):
                failed=dict(rows[i],supervised=False,packet=None,failures=["resource"])
                subset=rows[:i]+[failed]
                result=R["audit"](subset,PIN,SIZES)
                self.assertEqual(result["failed"]["index"],i)
                self.assertEqual(len(result["charges"]),i)
                self.assertFalse(result["reproduced_diagonals"])
                with self.assertRaises(ValueError):
                    R["audit"](subset+[rows[i]],PIN,SIZES)
            rows[1]["ledger_peak"]-=16384
            with self.assertRaises(ValueError):
                R["audit"](rows,PIN,SIZES)
            rows,refs=synthetic()
            rows[1]["packet"]["ids"][-1]=-1
            with self.assertRaises(ValueError):
                R["audit"](rows,PIN,SIZES)
            with self.assertRaises(ValueError):
                R["audit"]([],O["PARENT"],SIZES)

    def test_unmodified_review_refuses_mock_roots(self):
        rows,_=synthetic()
        with patch.dict(O,compose=lambda root:(F,D),parent=lambda root:(S,P)):
            with self.assertRaises(ValueError):
                R["audit"](rows,PIN,SIZES)


if __name__=="__main__":
    unittest.main()
