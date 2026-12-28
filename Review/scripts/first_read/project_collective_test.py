"""CPU-only tensor geometry, registration, oracle and rejection tests."""
import copy
import json
from pathlib import Path
import runpy
import unittest


api = runpy.run_path(str(Path(__file__).with_name("project_collective_run.py")))
stage = api["stage"]
digest,encode = api["digest"],api["encode"]


def records():
    cases = []
    for s in stage["settings"]()["shapes"]:
        timestamps = []
        for method in stage["base"]["ORDER"]:
            # M5 arithmetic rates in these fixtures are fictitious.
            gpu = round(s["useful_ops_per_dispatch"] / (50000 if method else 30000))
            timestamps.append([method,gpu,gpu+10000])
        cases.append(dict(name=s["name"],source=api["MSL"],device="Apple M5 Pro",ram_bytes=48<<30,
                          dyadic=api["dyadic"](s["n"],s["k"]),mixed=digest(s["name"].encode()),
                          checked_words=20*64*s["groups"]*s["n"],trials=timestamps))
    return cases


def replay(data,**extra):
    raw = "".join(json.dumps(x)+"\n" for x in data).encode()
    clocks = dict(start_power="AC Power",end_power="AC Power",start_unix=10,end_unix=14,
                  start_uptime_s=2,end_uptime_s=6,swapouts=0,trials_sha256=digest(raw))
    return api["replay"](raw,dict(clocks,**extra))


class Collective(unittest.TestCase):
    def test_shared_panels(self):
        for n,transpose in ((64,True),(32,True),(128,False)):
            cols = n if transpose else 32
            # Shader packing loop and independent strided view addressing.
            physical = []
            for i in range(n*32):
                s,offset = divmod(i,n*16)
                c,k = divmod(offset,16) if transpose else (offset % n,offset // n)
                physical.append(c*32+s*16+k)
            self.assertEqual(sorted(physical),list(range(n*32)))
            for c in range(n):
                for k in range(32):
                    base = k//16*n*16
                    off = (c*16+k%16) if transpose else c//cols*cols+(k%16)*n+c%cols
                    self.assertEqual(physical[base+off],c*32+k)
            for subgroup in range(4):
                for r in range(16):
                    row = subgroup*16+r
                    for k in range(32):
                        i = (k//16*64+row)*16+k%16
                        self.assertEqual((i//16)%64*32+i//1024*16+i%16,row*32+k)
            scatter = [r*n+p+j for p in range(0,n,cols) for r in range(64) for j in range(cols)]
            self.assertEqual(sorted(scatter),list(range(64*n)))

    def test_staging_contract(self):
        files,receipt = stage["generate"]("control stub")
        metal = files["hot.metal"].decode()
        self.assertEqual(metal.count("kernel void "),6)
        self.assertEqual(metal.count("HotFrag::mma("),7)
        self.assertEqual(metal.count("get_destination_cooperative_tensor<"),6)
        self.assertNotIn("get_left_input_cooperative_tensor",metal)
        self.assertEqual(metal.count("seed * 64u + subgroupNo * 16u + r"),3)
        self.assertIn("8*64*s.n",files["host.mm"].decode())
        self.assertIn("s.tiles % 32 == 0",files["host.mm"].decode())
        plan = json.loads(receipt)
        plan["staged"]["hot.metal"] = api["MSL"]
        self.assertEqual(digest(encode(plan)),api["MANIFEST"])
        for s in plan["settings"]["shapes"]:
            self.assertEqual(s["groups"]%8,0)
            self.assertEqual(s["useful_ops_per_dispatch"],2*64*s["groups"]*s["k"]*s["n"])

    def test_identity_and_gates(self):
        self.assertEqual(api["dyadic"](32,128),
                         "fbbda1688a6133c740baacfd9098e9b2e30f5f9a10720d4df5bf094e098dd6d3")
        data = records()
        result = replay(data)
        self.assertEqual(result["measurements"],96)
        self.assertEqual(result["checked_words"],796917760)
        self.assertTrue(all(x["proceed_to_operator_test"] for x in result["lengths"].values()))
        for n in (8192,32704):
            bad = copy.deepcopy(result["by_shape"])
            bad["proj5120"]["wins"] = 5
            self.assertFalse(api["decision"](bad,n)["proceed_to_operator_test"])
            for x in bad.values():
                x["wins"] = 8
                x["collective"]["useful_tops"] = 35
            self.assertFalse(api["decision"](bad,n)["proceed_to_operator_test"])
        for change in (dict(swapouts=1),dict(end_power="Battery Power"),dict(end_unix=15)):
            with self.assertRaises(ValueError):
                replay(data,**change)
        for bad in (data[:-1],data+data[:1],data[::-1]):
            with self.assertRaises(ValueError):
                replay(bad)
        # The AB BA BA AB BA AB AB BA sequence is a palindrome.
        calls = data[0]["trials"]
        for key,value in (("dyadic","3"*64),("source","4"*64),("checked_words",1),
                          ("trials",calls[1:]+calls[:1]),("mixed",data[1]["mixed"])):
            with self.assertRaises(ValueError):
                replay([dict(data[0],**{key:value})]+data[1:])


if __name__=="__main__":
    unittest.main()
