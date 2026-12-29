"""Only synthetic records and in-memory source checks. No launch or model API."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE/"probe.py"))
PARENT = None
STAGE = "42f132f5b83c14703c70058aa1830bfdd62c7fca42f7e583bb7284e602b2fd41"


def synthetic():
    anchors = p["anchors"]()
    rows = [dict(device="Apple M5 Pro",ram_bytes=48<<30)]
    b = p["LAYER_BYTES"]
    for i in range(39):
        lengths = [32704,8192] if i%2 else [8192,32704]
        costs = [[n,100000,b+128,b,3000000] for n in lengths]
        hashes = anchors.get((i,2048),{}).get("weights")
        if hashes is None:
            hashes = [p["digest"](bytes([i,r])) for r in range(7)]
        rows.append(dict(layer=i,weights=hashes,bytes=b,warm=deepcopy(costs) if not i else [],
                         reorders=costs,inverse_errors=0))
    for (layer,m),fixed in anchors.items():
        rows.append(dict(fixed,times={k:[[a,9000000 if a else 10000000,100000] for a in p["base"]["ORDER"]]
                                     for k in ("ffn","all")}))
    return rows


def sample(rows,pin="a"*64):
    raw = b"".join(json.dumps(r).encode()+b"\n" for r in rows)
    clock = dict(registration=pin,samples_sha256=p["digest"](raw),
                 start_power="AC Power",end_power="AC Power",elapsed_ns=4*10**9,
                 wall_ns=4*10**9,swapouts=0)
    return raw,clock,pin


def scores(rows):
    return p["summarize"](*sample(rows))["lengths"]


class TestMapping(unittest.TestCase):
    def test_addresses_and_coefficient_bits(self):
        # Independent source for each of the 128 lanes, including paired
        # panels at opposite ends, plus scale/bias sentinels and signed zeros.
        for k,n in set(p["budget"]["roles"]().values()):
            for fused in ([False,True] if n==17408 else [False]):
                width = 32 if fused else 64
                for panel,g in ((0,0),(n//width//2,k//128),(n//width-1,k//64-1)):
                    mapping = p["budget"]["mapping"](k,n,panel,g,fused)
                    store = {}
                    for t,(plane,idx,c,b) in enumerate(mapping):
                        self.assertEqual(plane,int(t>=width))
                        for j in range(8):
                            store[c//4+j] = (plane,8*idx+j)
                        sc = [0x8000,0,0x7fff,0x0001][t%4]
                        bias = 0xfe00+t
                        store[b//4] = sc | (bias<<16)
                    self.assertEqual(len(store),576)
                    seen = set()
                    for gid in range(4):
                        for lane in range(32):
                            idx = (gid%2 if fused else gid)*32+lane
                            bi,bj = divmod(16*idx,32)
                            high = int(fused and gid>=2)
                            t = bi + high*32
                            self.assertEqual(t,gid*16+lane//2)
                            base = (panel*(k//64)+g)*576
                            pair = store[base+512+t]
                            self.assertEqual(pair & 65535,[0x8000,0,0x7fff,1][t%4])
                            self.assertEqual(pair >> 16,0xfe00+t)
                            row = panel*width+bi
                            for j in range(4):
                                addr = base+8*t+bj//4+j
                                self.assertNotIn(addr,seen)
                                seen.add(addr)
                                self.assertEqual(store[addr],(high,row*(k//8)+8*g+4*(lane%2)+j))
                    self.assertEqual(len(seen),512)
                    self.assertLess(max(store),n*k*9//64*(1+fused))

    def test_plan(self):
        self.assertEqual(p["digest"](p["encode"](p["manifest"]())), STAGE)
        self.assertEqual(p["layout"]("b"*64)["roles"],["gate","up","down","q","o","k","v"])
        self.assertEqual(p["budget"]["volume"](p["budget"]["roles"]().values())["all_bytes"],7245987840)

    def test_private(self):
        if PARENT is None:
            self.skipTest("Optional pinned Swift headers")
        f = p["generated"](PARENT)
        self.assertEqual(p["digest"](f["manifest.json"]),STAGE)
        for source,name in (("header","plain"),("vector","vector")):
            old = p["literal"](f["M5PackedSource.swift"],source)
            new = p["literal"](f["PanelSource.swift"],name)
            self.assertIn(new[new.index("  void store("):].rstrip(),old)
        for fused in (True,False):
            old = (p["literal"](f["M5UnifiedFusionSource.swift"],"helper") if fused
                   else p["literal"](f["M5PackedSource.swift"],"vector"))
            new = p["literal"](f["PanelSource.swift"],"fused" if fused else "single")
            self.assertIn(new[new.index("  const int tile_rows"):].rstrip(),old)
            self.assertEqual(new.count("threadgroup_barrier("),2)
            self.assertNotIn("gateCheck",new)


class TestGate(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            folder = root/"records"
            folder.mkdir()
            plan = p["encode"](p["layout"]("b"*64))
            raw,clock,pin = sample(synthetic(),p["digest"](plan))
            (folder/"samples.jsonl").write_bytes(raw)
            (folder/"clock.json").write_bytes(p["encode"](clock))
            (folder/"plan.json").write_bytes(plan)
            s = p["replay"](root,pin)
            self.assertFalse(s["eligible_for_release"] or s["reader_test_authorized"])
            self.assertEqual(s["checked_bf16_outputs"],1200)
            self.assertEqual(s["fp32_products"],84)
            self.assertEqual(p["replay"](root,pin,s["evidence_sha256"]),s)
            self.assertRaises(ValueError,p["replay"],root,pin,"f"*64)
            self.assertRaises(ValueError,p["replay"],root,"f"*64)
            for k,r in s["lengths"].items():
                self.assertEqual(r["all_roles"]["saved_pct"],10)
                self.assertTrue(r["resident_screen_pass"])
                self.assertEqual(r["one_pass_ns"],3900000)
                self.assertEqual(r["cpu_inverse_ns"],117000000)
                self.assertEqual(r["scenarios"]["one_verified_pass"]["charged_ns"],120900000)
                self.assertFalse(r["duplicate_fits"])
                chunks = 4 if k=="8192" else 16
                self.assertEqual(r["scenarios"]["chunk_major"]["logical_reorder_bytes"],14491975680*chunks)
                self.assertEqual(r["all_roles"]["control_ns"],10000000*chunks)

    def test_invalid_inputs(self):
        for bad in (lambda r:r.pop(),lambda r:r[0].update(ram_bytes=0),
                    lambda r:r[1].update(inverse_errors=1),lambda r:r[2]["reorders"].reverse(),
                    lambda r:r[2]["weights"].__setitem__(0,"0"*64),
                    lambda r:r[1]["reorders"][0].__setitem__(3,p["LAYER_BYTES"]-1),
                    lambda r:r[1]["warm"].pop(),lambda r:r[-1].update(errors=False),
                    lambda r:r[-1].update(fp32_products=6),lambda r:r[-1].update(guards=0),
                    lambda r:r[40]["refs"].__setitem__(6,"f"*64),
                    lambda r:r[-1]["times"]["all"][4].__setitem__(0,0),
                    lambda r:r[-1]["times"]["ffn"].pop()):
            rows = synthetic()
            bad(rows)
            self.assertRaises(ValueError,scores,rows)
        raw,c,pin = sample(synthetic())
        for changes in [dict(swapouts=1),dict(elapsed_ns=0),dict(end_power="battery"),
                        dict(samples_sha256="a"*64),dict(wall_ns=2*10**9)]:
            self.assertRaises(ValueError,p["summarize"],raw,dict(c,**changes),pin)

    def test_threshold_and_reorder_cost(self):
        rows = synthetic()
        for row in rows[40:]:
            for obs in row["times"]["all"]:
                if obs[0]:
                    obs[1] = 9628000 if row["m"]>2044 else 9501001
        for row in rows[1:40]:
            for sample_ in row["reorders"]:
                sample_[1] = 1000000
        results = scores(rows)
        self.assertTrue(results["8192"]["resident_screen_pass"])
        self.assertFalse(results["8192"]["scenarios"]["one_pass"]["clears_3pct"])
        self.assertFalse(results["32704"]["resident_screen_pass"])

    def test_order_growth_wins(self):
        for mode in ("order","growth","full","wins"):
            rows = synthetic()
            for row in rows[40:]:
                if row["m"]<2047:
                    continue
                for j,obs in enumerate(row["times"]["all"]):
                    if obs[0] and mode=="order":
                        obs[1] = 10100000 if j in (4,6) else 7000000
                    if obs[0] and mode=="growth" and j==1:
                        obs[2] += 1
                    lose = ((mode=="full" and row["m"]==2048 and row["layer"]!=0)
                            or (mode=="wins" and row["m"]==2047))
                    if obs[0] and mode in ("full","wins"):
                        obs[1] = 10000100 if lose else 7000000
            result = scores(rows)
            self.assertFalse(result["8192"]["resident_screen_pass"])
            self.assertTrue(result["32704"]["resident_screen_pass"])


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--parent",type=Path)
    PARENT = parser.parse_args().parent
    unittest.main(argv=["test_probe.py"])
