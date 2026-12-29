"""Offline tests. No Metal libraries, private vector dumps or generated builds."""
import argparse
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"probe.py"))
enc,sha,analyze=(P[k] for k in ("enc","digest","analyze"))
STAGE="921f48eabf341584d552abc5a18f652ddde66b60498aed685d8b97af6c0a29cb"


def encode_panel(w,s,b,n,k):
    # Mirror the paired-column forward loop on small independent integers.
    g=k//64
    out=bytearray(n*k//2)
    scales,offsets=[None]*(n*g),[None]*(n*g)
    for group in range(g):
        for col in range(0,n,2):
            for lane in range(2):
                to,src=group*n+col+lane,(col+lane)*g+group
                scales[to],offsets[to]=s[src],b[src]
            for j in range(8):
                idx=(col*g+group)*8+j
                lo,hi=w[idx],w[idx+k//8]
                for lane in range(8):
                    row=group*64+j*8+lane
                    addr=row*(n//2)+col//2
                    out[addr]=(lo&15)|((hi&15)<<4)
                    lo>>=4
                    hi>>=4
    return out,scales,offsets


def inverse(raw,s,b,n,k):
    words=[]
    for i in range(n*k//8):
        col,w=divmod(i,k//8)
        u=0
        for h in reversed(range(8)):
            flat=(8*w+h)*n+col
            u=(u<<4)|((raw[flat>>1]>>((flat&1)*4))&15)
        words.append(u)
    return [words]+[[plane[g*n+c] for c in range(n) for g in range(k//64)] for plane in (s,b)]


def fixture():
    events=[dict(device=P["P"]["DEVICE"],ram=48<<30,source=P["P"]["METAL"])]
    for i,(m,k,n) in enumerate(P["SHAPES"]):
        ids=[sha(bytes([i,j])) for j in range(9)]
        if not i:
            ids[:6]=P["FIRST"]
        events.extend([
            dict(begin=i,m=m,k=k,n=n),
            dict(inputs=ids[:4],oracle=ids[4:6],words=m*n,witness=5),
            dict(reordered=ids[6:],new_bytes=50135040,code_words=n*k//8,bf16_words=2*n*k//64,
                 alloc_ns=5,pack_ns=100,inverse_ns=170),
            dict(affine=True,class_ns=3),
            dict(views=0,group=64,shape_kn=[k,n],shape_gn=[k//64,n],descriptor_ns=9),
            dict(encoded=True),
            dict(submitted=True),
            dict(guards=True,inputs_unchanged=True,candidate=ids[4:6],
                 bad32=0,bad16=0,nonfinite=0,witness_misses=[]),
        ])
    return events+[dict(complete=True)]


class Tests(unittest.TestCase):
    def test_bit_mapping_and_mutations(self):
        for n,k in ((2,128),(6,192),(16,256)):
            # Independent logical code grid and raw BF16 words with signed zero, NaN and odd payloads.
            a=[[(col*7+j*13+j//8)%16 for j in range(k)] for col in range(n)]
            w=[sum(row[start+i]<<(4*i) for i in range(8)) for row in a for start in range(0,k,8)]
            s=[(0x8000+517*i)&0xffff for i in range(n*k//64)]
            b=[(0x7f81-427*i)&0xffff for i in range(n*k//64)]
            out,sc,bi=encode_panel(w,s,b,n,k)
            self.assertEqual(out,bytes(r[t]+16*r[t+1] for r in zip(*a) for t in range(0,n,2)))
            self.assertEqual(inverse(out,sc,bi,n,k),[w,s,b])
            for target,idx,mask in ((out,0,1),(out,-1,128),(sc,1,0x8000),(bi,-1,1)):
                target[idx]^=mask
                self.assertNotEqual(inverse(out,sc,bi,n,k),[w,s,b])
                target[idx]^=mask

    def test_real_geometry_and_memory(self):
        for m,k,n in P["SHAPES"]:
            self.assertEqual((k//64*8-1)+(n-1)*k//8,n*k//8-1)
            self.assertEqual((k-1)*(n//2)+(n-2)//2,n*k//2-1)
            self.assertEqual((k//64-1)*n+n-1,n*k//64-1)
            self.assertEqual(P["allocation"](m,k,n)["extra_allocated_bytes"],50135040+1536)
        self.assertEqual(P["allocation"](*P["SHAPES"][0])["explicit_buffer_bytes"],549066240)

    def test_source_guard(self):
        self.assertEqual(sha(P["manifest"]()),STAGE)
        text=P["host"]().decode()
        for key in ("arrayView","transposeDimension","times addObject"):
            self.assertNotIn(key,text)
        for key in ("denseW,MPSDataTypeUInt4,k,n","denseS,MPSDataTypeBFloat16,groups,n",
                    "denseB,MPSDataTypeBFloat16,groups,n","reconstructed==codes[i]",
                    "MPSNDArrayQuantizedMatrixMultiplication alloc","dispatch(1,nil,out16)"):
            self.assertEqual(text.count(key),1)
        self.assertLess(text.index("reconstructed==codes[i]"),text.index("MPSNDArrayQuantizedMatrixMultiplication alloc"))
        self.assertEqual(P["files"]()["build.sh"],P["P"]["BUILD"])
        with self.assertRaises(ValueError):
            P["replace"]("a a","a","b")

    def test_full_diagnostic_and_stops(self):
        clean=analyze(fixture(),0)
        self.assertTrue(clean["all_shapes_exact"])
        self.assertFalse(clean["release_qualified"] or clean["timing_study"])
        self.assertEqual(clean["setup_ns"],287*8)
        for end,phase in enumerate(("control_setup","control","inverse_reorder","mps_init",
                                    "contiguous_layout","mps_encode","cast_or_submit","completion_or_guards"),1):
            out=analyze(fixture()[:end],-6)
            self.assertFalse(out["all_shapes_exact"])
            self.assertEqual(out["failure"],"stopped_at_"+phase)
            self.assertEqual(out["rows"][0]["layout_bound"],end>=6)
            self.assertEqual(out["rows"][0]["submitted"],end>=8)
            self.assertEqual(out["rows"][1]["status"],"not_run")
            with self.assertRaises(ValueError):
                analyze(fixture()[:end],0)
        data=fixture()[:9]
        data[-1].update(bad32=1,witness_misses=[1])
        data[-1]["candidate"][0]=sha(b"changed fp32")
        miss=analyze(data,0)
        self.assertTrue(miss["rows"][0]["command_completed"])
        self.assertEqual(miss["failure"],"numerical_failure")
        with self.assertRaises(ValueError):
            analyze(data+fixture()[9:],0)

    def test_drift(self):
        for idx,key,value in [(0,"source",sha(b"wrong")),(1,"m",2047),(2,"witness",True),
                              (2,"oracle",[sha(b"new"),sha(b"other")]),(3,"code_words",2),
                              (3,"new_bytes",99),(3,"pack_ns",False),(3,"inverse_ns",0),(4,"affine",1),
                              (5,"shape_kn",[17408,5120]),(5,"views",3),(6,"encoded",False),(7,"submitted",0),
                              (8,"guards",False),(8,"inputs_unchanged",False),(8,"bad32",1),(8,"nonfinite",1)]:
            data=fixture()
            data[idx][key]=value
            with self.assertRaises(ValueError):
                analyze(data,0)

    def test_replay(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)
            box=root/"records"
            box.mkdir()
            raw=P["plan"](sha(b"mock executable"))
            pin=sha(raw)
            events=b"".join(enc(e) for e in fixture()[:6])
            (box/"plan.json").write_bytes(raw)
            (box/"events.jsonl").write_bytes(events)
            clock=dict(pin=pin,elapsed_ns=1000,wall_ns=1002,power=["AC Power"]*2,exit=12,swapouts=0,
                       events=sha(events))
            (box/"clock.json").write_bytes(enc(clock))
            stamp=P["replay"](root,pin)["evidence_sha256"]
            self.assertEqual(P["replay"](root,pin,stamp)["failure"],"stopped_at_mps_encode")
            for change in (dict(swapouts=1),dict(elapsed_ns=100),dict(exit=0),dict(power=["Battery Power"]*2)):
                (box/"clock.json").write_bytes(enc(dict(clock,**change)))
                with self.assertRaises(ValueError):
                    P["replay"](root,pin)
            (box/"clock.json").write_bytes(enc(dict(clock,wall_ns=999)))
            with self.assertRaises(ValueError):
                P["replay"](root,pin,stamp)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--pbench",type=Path)
    a.add_argument("--mlx",type=Path)
    args=a.parse_args()
    if args.pbench or args.mlx:
        if not (args.pbench and args.mlx):
            a.error("supply both local source paths")
        print("control",sha(P["P"]["material"](args.pbench,args.mlx)))
    print("stage",sha(P["manifest"]()))
    unittest.main(argv=[__file__])
