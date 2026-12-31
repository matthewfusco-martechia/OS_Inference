from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reconstruct as r


class Tests(unittest.TestCase):
    def test_controls(self):
        r.provenance()
        first=r.validate(r.record())
        self.assertEqual(first["scalar_fp32"],"3d8723a0")
        self.assertEqual(first["abs_sum_2m23"],722914)
        self.assertEqual(first["sum_2m23"],553530)
        counts=first["scalar_tile_low_bytes"]
        self.assertEqual((sum(counts.values()),counts["80"],counts["a0"]),(512,108,6))

    def test_bf16(self):
        # Independent binary32 high-word rounding as used in fixture.hpp.
        for n in range(-2048,2049):
            bits,=struct.unpack("<I",struct.pack("<f",n/65536))
            top=(bits+32767+((bits>>16)&1))>>16
            value,=struct.unpack("<f",struct.pack("<I",top<<16))
            self.assertEqual(value*65536,r.nearest_bf16(n))

    def test_sums(self):
        x=[48,-45,32,38,40,-41,-88,-86,-29,-95,-119,-55,59,9,-33,-1]
        w=[-600,-952,792,616,-600,-1120,-1472,-952,-1472,-1472,268,-776,616,94,-776,-1296]
        terms=[(a/128)*(b/65536) for a,b in zip(x,w,strict=True)]
        for order in (terms,reversed(terms),sorted(terms),sorted(terms,key=abs)):
            value=0.0
            for term in order:
                value,=struct.unpack("<f",struct.pack("<f",value+term))
            self.assertEqual(struct.pack("<f",value).hex(),"a023873d")
        self.assertEqual(r.first_panel(0,0)["weight_2m16"],w)
        self.assertEqual(r.first_panel(0,0)["x_2m7"],x)

    def test_reject_order_changes(self):
        for change in (dict(attempt="05"),dict(prefixes=62976),dict(final_fp32=8192),
                       dict(original_verifier_run=True),dict(independent_replay="missing"),
                       dict(samples=1),dict(contained=False)):
            data=r.record()
            data["order"].update(change)
            with self.assertRaises(ValueError):
                r.validate(data)
        for name in ("child","wrapper","supervisor","reap"):
            data=r.record()
            data["order"]["exits"][name]=False
            with self.assertRaises(ValueError):
                r.validate(data)

    def test_reject_unobserved_claims(self):
        for change in (dict(control_byte="a0"),dict(relay_byte="80"),dict(byte_index=1),
                       dict(complete_fp32_words_retained=True),dict(completed_roles=1),
                       dict(coefficients_checked=5120*96),dict(sampled_peak_bytes=1966488),
                       dict(child_exit=2),dict(contained=True),dict(cleanup_probe="ok")):
            data=r.record()
            data["roles"].update(change)
            with self.assertRaises(ValueError):
                r.validate(data)
        for key in ("service_run","timing_eligible"):
            data=r.record()
            data[key]=True
            with self.assertRaises(ValueError):
                r.validate(data)


if __name__=="__main__":
    unittest.main()
