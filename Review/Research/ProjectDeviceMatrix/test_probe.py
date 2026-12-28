"""CPU only. No Metal, checkpoint, MLX, process launches or stage writes."""
from argparse import ArgumentParser
from pathlib import Path
import json
import runpy
import tempfile
import unittest

p = runpy.run_path(str(Path(__file__).with_name("probe.py")))
encode,digest = p["encode"], p["digest"]
STAGE = "2f3383fa0ae7e8af1851bafb5f4fe3d297bc7fd7783125283eb1a943dde867ed"
ARCHIVE = p["deps"]()[2]


def records():
    rows = []
    for layer,m in p["CASES"]:
        info,refs = p["expected"](ARCHIVE,layer,m)
        samples = {name:[[arm, 90 if arm else 100, 1] for arm in p["ORDER"]]
                   for name in ["producer","down","block","all"]}
        rows.append(dict(info,refs=[r or "a"*64 for r in refs], times=samples,
                         producer_errors=[0]*4, down_errors=[0]*3, expansion_errors=[0]*3))
    return rows


def packet(path,rows):
    folder = path/"records"
    folder.mkdir()
    plan = encode(p["layout"]("f"*64))
    pin = digest(plan)
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    clock = dict(start_power="AC Power",end_power="AC Power",registration=pin,
                 elapsed_ns=2000000,wall_ns=2000000,samples_sha256=digest(raw),swapouts=0)
    (folder/"plan.json").write_bytes(plan)
    (folder/"samples.jsonl").write_bytes(raw)
    (folder/"clock.json").write_bytes(encode(clock))
    return pin


class Probe(unittest.TestCase):
    def test_static_stage(self):
        meta = p["manifest"]()
        self.assertEqual(digest(encode(meta)),STAGE)
        self.assertEqual(len(meta["staged"]),9)
        self.assertEqual(len(p["deps"]()[0]),22)
        for k,data in p["local_files"]().items():
            self.assertEqual(digest(data),meta["staged"][k])

    def test_unique_tail_writes(self):
        # For every panel, check exact disjoint coverage on every row. Last
        # MPP tile reuses at most five valid preceding rows as read-only data.
        for n,w in ((17408,32),(5120,64)):
            panels = n//w
            owners = set()
            for ty in range(32):
                for tx in range(panels):
                    ix = tx+panels*(ty & 3)
                    owners.add((ix//4,(ty & ~3)+(ix&3)))
            self.assertEqual(owners,{(x,y) for x in range(panels) for y in range(32)})
        for m in (2048,2047,2044,2043):
            writes = []
            for first in range(0,2048,64):
                base = min(first,m-64)
                self.assertTrue(0<=first-base<=5 and 0<=base<=m-64)
                writes.extend(row for row in range(base,base+64) if first<=row<m)
            self.assertEqual(writes,list(range(m)))

    def test_affine_nibble_order(self):
        words = [0xfabdef23,0x1789dabc,0,0xffffffff,0x12345678,1,3,4]*2
        seen = []
        for lane in range(4):
            for word in words[4*lane:4*lane+4]:
                for offset in (0,16):
                    for shift,mask in ((0,15),(0,240),(8,15),(8,240)):
                        scale = (lane//2+1)/(1 if mask==15 else 16)
                        seen.append(((word>>(offset+shift))&mask)*scale - 1)
        ref = [((word>>(4*j))&15)*(i//8+1)-1 for i,word in enumerate(words) for j in range(8)]
        self.assertEqual(seen,ref)

    def test_accept_replay_and_pin(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pin = packet(root,records())
            result = p["replay"](root,pin)
            self.assertTrue(result["advance_primary"] and result["all_exact"])
            self.assertFalse(result["eligible_for_release"])
            self.assertEqual(result["checked_warm_and_measured_outputs"],480)
            self.assertAlmostEqual(result["lengths"]["8192"]["stats"]["block"]["saved_pct"],10)
            self.assertEqual(result,p["replay"](root,pin,result["evidence_sha256"]))
            for bad in ("0"*64,None):
                with self.assertRaises(ValueError):
                    p["replay"](root,bad)
            with self.assertRaises(ValueError):
                p["replay"](root,pin,"0"*64)
            (root/"records"/"samples.jsonl").write_bytes(b"{}\n")
            with self.assertRaises(ValueError):
                p["replay"](root,pin)

    def test_false_timing_or_controls(self):
        for change in [lambda r:r["times"]["producer"][2].__setitem__(0,1),
                       lambda r:r["times"]["block"][2].__setitem__(1,True),
                       lambda r:r["times"]["block"][1].__setitem__(2,-1),
                       lambda r:r["times"]["all"].pop(),
                       lambda r:r.__setitem__("input","f"*64),
                       lambda r:r.__setitem__("layer",False),
                       lambda r:r["weights"].reverse(),
                       lambda r:r["refs"].__setitem__(0,"a"*64),
                       lambda r:r["down_errors"].__setitem__(2,1),
                       lambda r:r["producer_errors"].__setitem__(0,1),
                       lambda r:r["expansion_errors"].__setitem__(1,1),
                       lambda r:r.__setitem__("guards",7)]:
            row = records()[0]
            change(row)
            with self.assertRaises(ValueError):
                p["inspect"](row,0,2048,ARCHIVE)
        with self.assertRaises(ValueError):
            p["parse"]('{"input": 1, "input": 2}')

    def test_branch_rejection(self):
        for role in ("producer","down"):
            data = records()
            row = data[0]
            row[role+"_errors"][0] = 1
            row["times"].pop(role)
            row["times"].pop("all")
            if role=="producer":
                row["times"].pop("block")
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                result = p["replay"](root,packet(root,data))
                self.assertFalse(result["all_exact"])
                self.assertEqual(result["advance_primary"], role=="down")

    def test_length_gates(self):
        # 5% saves enough at 8K and too little at 32K. First pair is excluded.
        data = records()
        for row in data:
            for j,sample in enumerate(row["times"]["block"]):
                if sample[0]==1:
                    sample[1] = 1 if j==1 else 95
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result = p["replay"](root,packet(root,data))
            self.assertTrue(result["lengths"]["8192"]["passed"])
            self.assertFalse(result["lengths"]["32704"]["passed"])
            self.assertFalse(result["advance_primary"])

    def test_invalid_registration_and_clock(self):
        for key,bad in [("swapouts",True),("swapouts",1),("end_power","Battery Power"),
                        ("wall_ns",1000000000),("registration","a"*64),("samples_sha256","a"*64),
                        ("elapsed_ns",10)]:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                pin = packet(root,records())
                clock = root/"records"/"clock.json"
                body = p["parse"](clock.read_bytes())
                body[key] = bad
                clock.write_bytes(encode(body))
                with self.assertRaises(ValueError):
                    p["replay"](root,pin)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pin = packet(root,records()[:-1])
            with self.assertRaises(ValueError):
                p["replay"](root,pin)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--parent",type=Path)
    args = ap.parse_args()
    if args.parent:
        files = p["generated"](args.parent)
        p["check"](digest(files["manifest.json"])==STAGE,"Unexpected private source pins")
        print("Control pins matched in memory",STAGE)
    unittest.main(argv=["test_probe.py"])
