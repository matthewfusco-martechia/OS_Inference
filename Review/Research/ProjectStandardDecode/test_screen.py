"""No device, model, disk staging or benchmark launch."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

D = runpy.run_path(str(Path(__file__).with_name("screen.py")))
G, digest, encode = D["G"], D["digest"], D["encode"]


def mock_report():
    rows = []
    for n in range(16385,16448):
        ids = [digest(f"{n}-{j}".encode()) for j in range(4)]
        times = [[arm, 550000 if arm else 700000, 850000] for arm in D["ORDER"]]
        rows.append(dict(n=n, input=ids[:3], oracle=ids[-1], words=D["WORDS"], times=times))
    return dict(schema=1, device=D["HOST"], partition="s", blocks=256, pitch=17664,
                heads=40, batch=40, sources=D["METAL"].copy(), rows=rows)


class Screen(unittest.TestCase):
    def test_source(self):
        files = G["files"](ROOT)
        self.assertEqual(digest(G["manifest"](files)), D["STAGE"])
        self.assertEqual([digest(files[k+".metal"]) for k in ("stock","planes")], D["METAL"])
        alt = files["planes.metal"].decode()
        self.assertEqual(alt.count("threadgroup_barrier("),1)
        self.assertIn(alt, files["opt-in.diff"].decode().replace("\n+","\n"))
        base = G["extract"](G["read"](ROOT))[2]
        # Everything from the row offsets through the 8 ordered updates is byte-identical.
        prefix = "const int row = row_base"
        begin = base.index(prefix,base.index("[[kernel]] void sdpa_two_pass_2("))
        stable = base[begin:base.index("outputs[simd_lid * BD + simd_gid]",begin)]
        self.assertIn(stable,alt)
        self.assertIn("!packedCache && !p->prefix && planeMerge && p->blocks == 256", files["opt-in.diff"].decode())
        with self.assertRaises(ValueError):
            G["candidate"]("",base.replace(" * BD + simd_gid"," * BD + 31"))

    def test_all_lane_maps(self):
        # Old shared square had one barrier after writing and another before the
        # next channel reused it. Four disjoint tiles let the reads run freely.
        new = {}
        for channel in range(4):
            for lane in range(32):
                for sg in range(32):
                    addr = channel*32*33+lane*33+sg
                    self.assertNotIn(addr,new)
                    self.assertLess(addr,4*32*33)
                    new[addr]=(sg,lane,channel)
        for j in range(4):
            for group in range(32):
                self.assertEqual([new[j*32*33+group*33+lane] for lane in range(32)],
                                 [(lane,group,j) for lane in range(32)])
        self.assertEqual(len(new),4096)
        for n in range(16385,16448):
            counts = [len(range(i,n,256)) for i in range(256)]
            self.assertEqual((sum(counts),min(counts),max(counts)),(n,64,65))
        self.assertEqual(((16384+64+1024+255)//256)*256,17664)

    def test_gate(self):
        a = D["analyze"]
        report = mock_report()
        good = a(report)
        self.assertTrue(good["allow_full_comparison"])
        self.assertEqual((good["wins"],good["compared_bf16"],good["saved_batch_us"]),(504,232243200,150))
        # A small or order-specific win cannot advance.
        for ns in (600001,700001):
            example = deepcopy(report)
            for r in example["rows"]:
                for t in r["times"]:
                    if t[0]: t[1]=ns
            self.assertFalse(a(example)["allow_full_comparison"])
        for change in (lambda r:r["rows"].pop(), lambda r:r["rows"][0]["times"].pop(),
                       lambda r:r["rows"][1].update(n=16385), lambda r:r["rows"][2].update(words=0),
                       lambda r:r["rows"][1].update(input=r["rows"][0]["input"]),
                       lambda r:r["rows"][1]["times"][0].__setitem__(0,True),
                       lambda r:r["rows"][1]["times"][2].__setitem__(1,9999999),
                       lambda r:r.update(blocks=128), lambda r:r["sources"].reverse()):
            bad=deepcopy(report)
            change(bad)
            with self.assertRaises(ValueError):
                a(bad)
        for row in report["rows"]:
            for i in range(0,16,2):
                if row["times"][i][0]:
                    row["times"][i][1]=710000
        self.assertFalse(a(report)["allow_full_comparison"])

    def test_offline_receipt(self):
        samples = encode(mock_report())
        plan = D["plan"]("a"*64)
        pin = digest(plan)
        clock = dict(elapsed_ns=2*10**9,wall_ns=2*10**9,power=["AC Power"]*2,
                     swapouts=0,pin=pin,samples=digest(samples))
        data={"samples.json":samples,"plan.json":plan,"clock.json":encode(clock)}
        root=Path("virtual")
        with patch.object(Path,"iterdir",lambda p:(p/k for k in data)), \
             patch.dict(D["replay"].__globals__,get=lambda p:data[p.name] if p.name in data else D["get"](p)):
            stamp=D["replay"](root,pin)["evidence"]
            self.assertTrue(D["replay"](root,pin,stamp)["allow_full_comparison"])
            with self.assertRaises(ValueError):
                D["replay"](root,pin,"b"*64)
            for change in (dict(swapouts=1),dict(wall_ns=7*10**9),dict(samples="c"*64)):
                data["clock.json"]=encode(dict(clock,**change))
                with self.assertRaises(ValueError):
                    D["replay"](root,pin)


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("--engine",type=Path,required=True)
    ROOT=parser.parse_args().engine
    unittest.main(argv=["test_screen.py","-v"])
