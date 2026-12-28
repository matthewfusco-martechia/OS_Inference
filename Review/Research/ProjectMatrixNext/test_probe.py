"""CPU-only source, synthetic witness and offline record checks."""
import argparse
import json
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
p=runpy.run_path(str(HERE/"probe.py"))
enc,sha,analyze=(p[k] for k in ("enc","digest","analyze"))


def fp(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def bf(x):
    i,=struct.unpack("<I",struct.pack("<f",x))
    return struct.unpack("<f",struct.pack("<I",(i+0x7fff+((i>>16)&1))&0xffff0000))[0]


def fixture(alt=6_000_000):
    events=[dict(device=p["DEVICE"],ram=48<<30,source=p["METAL"])]
    for i,(m,k,n) in enumerate(p["SHAPES"]):
        ids=[sha(bytes([i,j])) for j in range(6)]
        times=[[a,t,t+3000] for a in p["ORDER"] for t in [(alt if a else 11_000_000)]]
        events.extend([
            dict(begin=i,m=m,k=k,n=n),
            dict(inputs=ids[:4],oracle=ids[4:],words=m*n,witness=5),
            dict(aliases=3,group=64,dtype="bf16_u4_bf16_bf16_f32"),
            dict(candidate=ids[4:],bad32=0,bad16=0,nonfinite=0,witness_misses=[]),
            dict(guards=True,inputs_unchanged=True,times=times),
        ])
    return events+[dict(complete=True)]


class Tests(unittest.TestCase):
    def test_witness_separates_bf16_from_postscale_and_reordered_sum(self):
        q=[(0xfe10>>(4*i))&15 for i in range(4)]
        values=[bf(1+bf(-137/2048)*v) for v in q]
        self.assertEqual([2048*x for x in values],[2048,1912,130,-7])
        self.assertEqual(q[0]-q[1],q[2]-q[3])
        self.assertNotEqual(bf(values[0]-values[1]),bf(values[2]-values[3]))
        self.assertEqual(fp(fp(4096+1/8192)-4096),0)
        self.assertNotEqual(bf(fp(4096-4096)+1/8192),0)
        self.assertEqual(bf((0xc0000000>>28)/128-7/128),5/128)

    def test_sdk_formats_and_geometry(self):
        # A legal test group with all codes. Even permuting the codebook
        # cannot remove a zero when every code is needed and one equals zp.
        scaled={int(2048*bf(1+bf(-137/2048)*q)) for q in range(16)}
        self.assertEqual(len(scaled),16)
        self.assertNotIn(0,scaled)
        for lo in (0,-8):
            codes=range(lo,lo+16)
            for zp in codes:
                self.assertIn(0,{q-zp for q in codes})
        odd=lambda x:abs(x)//(abs(x)&-abs(x))
        self.assertIn(1912,scaled)
        self.assertEqual(odd(1912),239)
        # A UE8M0 factor can only change exponents. A nibble cannot hold 239.
        self.assertGreater(odd(1912),max(odd(x) for x in range(1,16)))
        # Moving a UE8M0 scale to a second 32-lane half does not fix this lane.
        for width in (16,32):
            self.assertIn(1912,[int(2048*bf(1+bf(-137/2048)*(q%16))) for q in range(width)])
        for m,k,n in p["SHAPES"]:
            self.assertEqual((m+63)//64,32)
            self.assertEqual(k%64+n%64,0)
            self.assertLess(m*n,2**31)
            coords=[(y//4*4+ix%4,ix//4) for y in range(32)
                    for x in range(n//64) for ix in [x+n//64*(y%4)]]
            self.assertEqual(sorted(coords),[(r,c) for r in range(32) for c in range(n//64)])
            self.assertEqual((k-1)//64,k//64-1)
            self.assertEqual((k-1)%8,7)
        self.assertEqual(p["files"]()["layout.h"].count(b"2044"),2)

    def test_stage_pins_and_dtypes(self):
        self.assertEqual(sha(p["stage_manifest"]()),
                         "81df2e30c45ffc389ed166137eb6927e7801acecafe5459fe0fd081b1295d6d4")
        source=p["files"]()["probe.mm"].decode()
        for part in ("MPSNDArrayQuantizedMatrixMultiplication alloc",
                     "initWithDataType:MPSDataTypeUInt4","hasZeroPoint:NO hasMinValue:YES",
                     "view(x,MPSDataTypeBFloat16,m,k,false)",
                     "view(weights,MPSDataTypeUInt4,n,k,true)",
                     "view(scales,MPSDataTypeBFloat16,n,groups,true)",
                     "view(biases,MPSDataTypeBFloat16,n,groups,true)",
                     "view(out32,MPSDataTypeFloat32,m,n,false)"):
            self.assertEqual(source.count(part),1)
        self.assertLess(source.index("encodeToCommandBuffer:"),source.index("setComputePipelineState:cast"))
        self.assertLess(source.index("setComputePipelineState:cast"),source.index("waitUntilCompleted"))
        self.assertEqual(p["ORDER"][2:],[0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0])

    def test_threshold_and_equal_block_weighting(self):
        a=p["budget"]()
        self.assertAlmostEqual(a["8192"]["cuts"]["30"]["need_tops"],38.0113441357)
        self.assertAlmostEqual(a["32704"]["cuts"]["30"]["need_tops"],46.1739822958)
        self.assertIsNone(a["32704"]["cuts"]["60"]["need_tops"])
        obj=analyze(fixture(),0)
        self.assertTrue(all(y["advance"] for y in obj["lengths"].values()))
        self.assertFalse(obj["release_qualified"])
        self.assertAlmostEqual(obj["lengths"]["8192"]["gpu_tops"][1],
                               2*8191*5120*17408/(4*6_000_000*1000))
        mid=analyze(fixture(8_800_000),0)["lengths"]
        self.assertTrue(mid["8192"]["advance"])
        self.assertFalse(mid["32704"]["advance"])
        self.assertFalse(analyze(fixture(11_000_000),0)["lengths"]["8192"]["advance"])

    def test_negative_results_are_specific_and_fail_closed(self):
        for count,phase in enumerate(("control_setup","control","mps_layout","mps_command","timed_verification"),1):
            obj=analyze(fixture()[:count],-6)
            self.assertEqual(obj["failure"],"stopped_at_"+phase)
            self.assertFalse(obj["complete"])
            self.assertFalse(any(x["advance"] for x in obj["lengths"].values()))
            self.assertEqual(obj["rows"][-1]["status"],"not_run")
            with self.assertRaises(ValueError):
                analyze(fixture()[:count],0)
        data=fixture()[:5]
        data[-1].update(bad32=1,witness_misses=[2])
        data[-1]["candidate"][0]=sha(b"wrong f32, unchanged bf16")
        out=analyze(data,0)
        self.assertEqual(out["failure"],"numerical_failure")
        self.assertFalse(out["lengths"]["8192"]["advance"])
        with self.assertRaises(ValueError):
            analyze(data+fixture()[5:],0)

    def test_adversarial_records(self):
        for idx,key,value in [(0,"source","invalid"),(1,"k",5119),(2,"words",0),(2,"witness",True),
                              (3,"group",32),(3,"aliases",2),(4,"bad32",1),(4,"witness_misses",[4]),
                              (5,"guards",1),(5,"inputs_unchanged",False),(-1,"complete",False)]:
            data=fixture()
            data[idx][key]=value
            with self.assertRaises(ValueError):
                analyze(data,0)
        for col,value in [(0,1),(1,0),(2,True),(2,1)]:
            data=fixture()
            data[5]["times"][0][col]=value
            with self.assertRaises(ValueError):
                analyze(data,0)
        with self.assertRaises(ValueError):
            p["parse"](b'{"m":2048,"m":2048}')

    def test_replay_and_drift(self):
        with TemporaryDirectory(dir=HERE) as root:
            box=Path(root)/"records"
            box.mkdir()
            raw=p["plan"](sha(b"imaginary executable"))
            events=b"".join(enc(row) for row in fixture())
            pin=sha(raw)
            (box/"plan.json").write_bytes(raw)
            (box/"events.jsonl").write_bytes(events)
            clock=dict(pin=pin,elapsed_ns=2_000_000_000,wall_ns=2_000_000_005,power=["AC Power"]*2,
                       swapouts=0,exit=0,events=sha(events))
            (box/"clock.json").write_bytes(enc(clock))
            stamp=p["replay"](Path(root),pin)["evidence_sha256"]
            self.assertTrue(p["replay"](Path(root),pin,stamp)["complete"])
            (box/"clock.json").write_bytes(enc(dict(clock,swapouts=1)))
            with self.assertRaises(ValueError):
                p["replay"](Path(root),pin)
            (box/"clock.json").write_bytes(enc(dict(clock,elapsed_ns=2_000_000_001)))
            with self.assertRaises(ValueError):
                p["replay"](Path(root),pin,stamp)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--pbench",type=Path)
    args.add_argument("--mlx",type=Path)
    a=args.parse_args()
    if a.pbench or a.mlx:
        if not (a.pbench and a.mlx):
            args.error("supply both local source paths")
        print("control",sha(p["material"](a.pbench,a.mlx)))
    print("stage",sha(p["stage_manifest"]()))
    unittest.main(argv=[__file__])
