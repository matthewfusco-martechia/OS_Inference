"""Offline checks of the lane map, source contract, trial and replay."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

p = runpy.run_path(str(Path(__file__).with_name("probe.py")))
base = p["base"]
STAGE = "1f39f993082af9b21b53233b40dffe13ed82645fd45b05d60c9b7b99d9588de9"


def trial():
    records = deepcopy(p["PROOFS"])
    for row in records:
        for samples in row["times"].values():
            for sample in samples:
                sample[1] = 90 if sample[0] else 100
    return records


def record(root,rows):
    files = root/"records"
    files.mkdir()
    plan = p["encode"](p["layout"]("1"*64))
    pin = p["digest"](plan)
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    clock = dict(start_power="AC Power",end_power="AC Power",registration=pin,
                 elapsed_ns=1500000,wall_ns=1500000,samples_sha256=p["digest"](raw),swapouts=0)
    (files/"plan.json").write_bytes(plan)
    (files/"clock.json").write_bytes(p["encode"](clock))
    (files/"samples.jsonl").write_bytes(raw)
    return pin


def replay(rows):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        return p["replay"](root,record(root,rows))


class Palette(unittest.TestCase):
    def test_study_binding(self):
        self.assertEqual(STAGE,p["digest"](p["encode"](p["manifest"]())))
        self.assertEqual(p["run"].__globals__["PROBE"],"paletteprobe")
        self.assertEqual(base["PROBE"],"devicematrix")
        self.assertEqual(base["layout"]("1"*64)["primary"],"block")
        self.assertEqual(p["layout"]("1"*64)["primary"],"all")
        self.assertIn(b"bin=paletteprobe",p["BUILD"])
        self.assertNotIn("DeviceSource.swift",p["manifest"]()["staged"])
        self.assertEqual(p["manifest"]()["staged"]["Bench.swift"],base["manifest"]()["staged"]["Bench.swift"])

    def test_padded_tiles(self):
        # Use unique symbolic metadata per (panel,row,K group). Compute
        # independent word addresses from matrix coordinates and compare
        # all 4096 reads and stores, including scratch offsets and padding.
        for k in (5120,17408):
            for fused in (False,True):
                if fused and k!=5120:
                    continue
                n = 17408 if k==5120 else 5120
                columns = 32 if fused else 64
                for col0 in (0,n-columns):
                    for k0 in (0,k//2,k-64):
                        tile = {}
                        for sg in range(4):
                            panel = int(fused and sg>=2)
                            row0 = 16*(sg%2 if fused else sg)
                            scales = [(panel,(col0+row0+(i>>1))*(k//64)+k0//64) for i in range(32)]
                            for step in range(8):
                                levels = [(scales[2*(step*2+(i>>4))],i & 15) for i in range(32)]
                                for lane in range(32):
                                    addr = (col0+row0+(lane>>4)+2*step)*(k//4)+(lane&15)+k0//4
                                    self.assertTrue(0<=addr<n*k//4)
                                    packet = (0x1f37*addr+0x0234) & 0xffff
                                    dest = (panel*32+row0+step*2+(lane>>4))*72+4*(lane&15)
                                    for j in range(4):
                                        idx = (lane&16)|((packet>>(j*4))&15)
                                        self.assertNotIn(dest+j,tile)
                                        tile[dest+j] = (addr,levels[idx])
                        self.assertEqual(len(tile),4096)
                        for row in range(64):
                            ch = col0+(row%columns)
                            group = (row//columns,ch*(k//64)+k0//64)
                            for ix in range(64):
                                addr = (ch*k+k0+ix)//4
                                q = ((0x1f37*addr+0x0234)>>(4*(ix%4)))&15
                                self.assertEqual(tile[row*72+ix],(addr,(group,q)))

    def test_timed_arms(self):
        result = replay(trial())
        self.assertTrue(result["advance_primary"])
        self.assertFalse(result["eligible_for_release"])
        self.assertEqual(result["checked_warm_and_measured_outputs"],480)
        for length in result["lengths"].values():
            self.assertEqual(length["stats"]["all"]["pairs_won"],24)
        slower = trial()
        for row in slower:
            for series in row["times"].values():
                for sample in series:
                    if sample[0]:
                        sample[1] = 110
        old = replay(slower)
        self.assertFalse(old["advance_primary"])
        self.assertTrue(all(r["stats"]["all"]["wins"]==0 for r in old["lengths"].values()))

    def test_gate_chooses_all_only(self):
        rows = trial()
        for row in rows:
            for v in row["times"]["all"]:
                if v[0]:
                    v[1] = 95
        result = replay(rows)
        self.assertTrue(result["lengths"]["8192"]["passed"])
        self.assertFalse(result["lengths"]["32704"]["passed"])
        self.assertFalse(result["advance_primary"])
        self.assertTrue(result["lengths"]["32704"]["stats"]["block"]["clears_threshold"])

    def test_down_mismatch(self):
        rows = trial()
        rows[0]["down_errors"][0] = 1
        with self.assertRaises(ValueError):
            replay(rows)
        for k in ("down","all"):
            del rows[0]["times"][k]
        r = replay(rows)
        self.assertFalse(r["advance_primary"] or r["primary_exact"])

    def test_edited_evidence(self):
        for edit in (lambda r:r["refs"].__setitem__(3,"f"*64),
                     lambda r:r["weights"].reverse(),
                     lambda r:r["producer_errors"].__setitem__(0,1),
                     lambda r:r["expansion_errors"].__setitem__(0,1),
                     lambda r:r["times"]["all"][2].__setitem__(0,1),
                     lambda r:r["times"]["block"].pop(),
                     lambda r:r.__setitem__("timed_errors",False)):
            rows = trial()
            edit(rows[0])
            with self.assertRaises(ValueError):
                replay(rows)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pin = record(root,trial())
            with self.assertRaises(ValueError):
                p["replay"](root,pin,"0"*64)
            clock = root/"records"/"clock.json"
            actual = json.loads(clock.read_bytes())
            actual["swapouts"]=1
            clock.write_bytes(p["encode"](actual))
            with self.assertRaises(ValueError):
                p["replay"](root,pin)


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--parent",type=Path)
    args = ap.parse_args()
    if args.parent:
        files = p["generated"](args.parent)
        p["check"](p["digest"](files["manifest.json"])==STAGE,"Source stage")
        packed = p["literal"](files["M5PackedSource.swift"],"vector")
        candidate = p["literal"](files["PaletteSource.swift"],"vector")
        anchor = "METAL_FUNC void qmm_t_nax_staged_impl("
        p["check"](candidate.split(anchor,1)[1]==packed.split(anchor,1)[1],"NAX implementation changed")
        print("In-memory control and loader stage",STAGE)
    unittest.main(argv=["test_probe.py"])
