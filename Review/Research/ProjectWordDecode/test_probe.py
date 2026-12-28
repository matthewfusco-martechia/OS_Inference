"""Model-free exactness checks. Use --parent for the local pinned header comparison."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
from struct import pack
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
A=runpy.run_path(str(HERE/"probe.py"))
PARENT=None
STAGE="2648f3ae0d1431ec0a49588f7c1da2e1cbac4281d334196b2ef1bdf56cd204a9"


def old(word):
    return [(word>>(i//2*8)) & (240 if i%2 else 15) for i in range(8)]


def new(word):
    lo=(word & 0x0f0f0f0f).to_bytes(4,"little")
    hi=(word & 0xf0f0f0f0).to_bytes(4,"little")
    return [x for pair in zip(lo,hi) for x in pair]


def synthetic():
    rows=deepcopy(A["palette"]["PROOFS"])
    for row in rows:
        for series in row["times"].values():
            for sample in series:
                sample[1]=9000 if sample[0] else 10000
                sample[2]=4096
    return rows


def simulate(rows):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        out=root/"records"
        out.mkdir()
        plan=A["encode"](A["layout"]("1"*64))
        pin=A["digest"](plan)
        data=b"".join(json.dumps(row).encode()+b"\n" for row in rows)
        clock=dict(start_power="AC Power",end_power="AC Power",registration=pin,elapsed_ns=19000000,
                   wall_ns=19000000,samples_sha256=A["digest"](data),swapouts=0)
        for name,raw in (("plan.json",plan),("samples.jsonl",data),("clock.json",A["encode"](clock))):
            (out/name).write_bytes(raw)
        r=A["replay"](root,pin)
        if r!=A["replay"](root,pin,r["evidence_sha256"]):
            raise ValueError("different replay")
        return r


class PackedWord(unittest.TestCase):
    def test_each_byte_in_each_position(self):
        # Each output byte uses just one input byte, without carries across positions.
        for i in range(4):
            for byte in range(256):
                word=0xa5f01739^(byte<<(i*8))
                self.assertEqual(new(word),old(word))
        for pair in range(65536):
            word=pair|((pair^0x56ef)<<16)
            if new(word)!=old(word):
                self.fail(f"bad pair {pair}")

    def test_coefficient_expression(self):
        # Keep high nibble scaled by 1/16 including on negative and tiny scales.
        for scale,bias in ((0.,-0.),(-1.,15.),(-137/2048,1.),(2.**-119,2.**-120),(3.5,-19.)):
            for q in range(256):
                packet=q*0x01010101
                original=[pack("<f",x*(scale/16 if j%2 else scale)+bias) for j,x in enumerate(old(packet))]
                actual=[pack("<f",x*(scale*.0625 if j%2 else scale)+bias) for j,x in enumerate(new(packet))]
                self.assertEqual(actual,original)

    def test_guards_and_stage(self):
        self.assertEqual(A["digest"](A["encode"](A["manifest"]())),STAGE)
        swift=A["swift"]()
        self.assertIn(b"control ? M5PackedSource.vector : WordSource.vector",swift)
        self.assertIn(b"WordSource.vector + (audit ? WordSource.audit : M5UnifiedFusionSource.helper)",swift)
        self.assertEqual(swift.count(b"threadGroup: (128,"),3)
        self.assertEqual(A["layout"]("1"*64)["primary"],"all")
        with self.assertRaisesRegex(ValueError,"Invalid bench hash"):
            A["layout"]("0"*64)
        with self.assertRaises(ValueError):
            A["replacement"]("different base")

    def test_real_header_if_requested(self):
        if PARENT is None:
            self.assertEqual(A["manifest"]()["staged"]["WordSource.swift"],A["HEADER"])
            return
        files=A["generated"](PARENT)
        self.assertEqual(A["digest"](files["manifest.json"]),STAGE)
        before=A["literal"](files["M5PackedSource.swift"],"vector")
        after=A["literal"](files["WordSource.swift"],"vector")
        self.assertEqual(after,A["replacement"](before))
        self.assertEqual(before.count("threadgroup_barrier("),after.count("threadgroup_barrier("))
        self.assertEqual(before.count("::mma("),after.count("::mma("))
        self.assertIn("packet & 0x0f0f0f0fu",after)
        self.assertIn("packet & 0xf0f0f0f0u",after)
        for key,pin in A["base"]["CONTROL"].items():
            self.assertEqual(A["digest"](files[key]),pin)

    def test_primary_orders_and_peak(self):
        rows=synthetic()
        self.assertEqual(simulate(rows)["advance_lengths"],[8192,32704])
        # A larger allocation on even one primary warm-up blocks that length.
        rows[0]["times"]["all"][1][2]+=1
        self.assertEqual(simulate(rows)["advance_lengths"],[32704])
        for row in rows:
            for sample in row["times"]["all"]:
                if sample[0]:
                    sample[1]=10001
        self.assertFalse(simulate(rows)["advance_primary"])

    def test_no_accepting_new_inputs(self):
        rows=synthetic()
        rows[0]["weights"][0]="a"*64
        with self.assertRaises(ValueError):
            simulate(rows)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--parent",type=Path)
    args,rest=parser.parse_known_args()
    PARENT=args.parent
    unittest.main(argv=["test_probe.py",*rest])
