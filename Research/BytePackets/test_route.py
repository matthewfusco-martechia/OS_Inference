"""Pure Python checks. No private artifacts or native launches."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import runpy
import struct
import unittest

E=runpy.run_path(str(Path(__file__).resolve().with_name("experiment.py")))
P=E["P"]


class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta,cls.suite,cls.inputs=E["load"]()

    def test_control_and_metal_word(self):
        w=E["witness"](self.meta,self.suite,self.inputs)
        self.assertEqual(w["positive_prefix_words"],1536)
        self.assertEqual((w["cpu_late_merge"],w["observed_metal"]),("40000000","00000000"))
        # Independently recover this output's two integer packet contributions.
        d=self.inputs["cancel_a"][:1536]
        words=P["ABI"].unpack(d)
        def value(i):
            return struct.unpack("<f",b"\x00\x00"+words[i].to_bytes(2,"little"))[0]
        self.assertEqual([sum(value(k)*value(k+256) for k in range(i,16,2))
                          for i in (0,1)],[0,2])
        fake=deepcopy(self.meta)
        fake[E["PARITY"]]["checked"][-1]["first"]["bits"]["metal"]="40000000"
        with self.assertRaises(ValueError): E["witness"](fake,self.suite,self.inputs)

    def test_gauge_reverses(self):
        shifts=tuple(k-8 for k in range(16))
        # Each row has a range too wide without the reciprocal channel scales.
        a=[(1+i%4)*2.**shifts[k] for i in range(16) for k in range(16)]
        b=[-(1+i%5)*2.**-shifts[k] for i in range(32) for k in range(16)]
        d=P["ABI"].pack(*(self.suite["bf"](v) for v in a+b))
        with self.assertRaises(ValueError): P["pack"](d)
        p=P["pack"](d,shifts=shifts)
        self.assertTrue(P["verify"](d,p))
        self.assertEqual(P["lane_caps"](d),(16,16))
        self.assertEqual(P["merge_probe"](d,[p]),P["CARRY"].pack(
            *(-16*(1+i%4)*(1+j%5) for i in range(16) for j in range(32))))

    def test_tails_and_corruption(self):
        d=self.inputs["mixed_tail"][-1536:]
        p=P["pack"](d,(13,15))
        self.assertTrue(all(v==128 for v in p.coefficients))
        self.assertTrue(P["verify"](d,p))
        for altered in (p._replace(coefficients=b"\0"+p.coefficients[1:]),
                        p._replace(ordinary=p.ordinary[::-1]),p._replace(ordinary=p.ordinary[:-2])):
            with self.assertRaises(ValueError): P["verify"](d,altered)
        for lanes in ((-1,),(),(1,1),(2,0),(16,),(True,)):
            with self.assertRaises(ValueError): P["pack"](d,lanes)
        for tile in (d[1:],b"\x80\x7f"+d[2:]):
            with self.assertRaises(ValueError): P["lane_caps"](tile)
        with self.assertRaises(ValueError): E["census"](d,2)
        with self.assertRaises(ValueError): E["read"](E["HERE"]/"packets.py","0"*64)

    def test_incomplete_duplicate_or_signed_carry(self):
        d=self.inputs["carry"][:1536]
        p=P["pack"](d)
        for pk in ([p,p],[P["pack"](d,(4,))]):
            with self.assertRaises(ValueError): P["merge_probe"](d,pk)
        with self.assertRaises(ValueError): P["merge_probe"](d,[p],b"\0\0\0\x80"+bytes(2044))

    def test_ratio_relaxation(self):
        # 257 is below 255^2, yet it cannot divide a product of two bytes.
        self.assertEqual(P["row_support"]([257,1],[1,1]),1)
        self.assertEqual(P["row_support"]([255*255,1],[1,1]),2)
        self.assertEqual(P["row_support"]([0,1],[257,1]),2)
        self.assertEqual(P["row_support"]([257*173,257],[7,7]),2)
        self.assertEqual(P["lane_caps"](self.inputs["projection"][:1536])[0],1)

    def test_clique_exhaustive(self):
        # Every labelled graph of order five against brute-force enumeration.
        pairs=list(combinations(range(5),2))
        for bits in range(1<<10):
            g=[0]*5
            for i,(a,b) in enumerate(pairs):
                if bits>>i&1:
                    g[a]|=1<<b
                    g[b]|=1<<a
            expected=max(s.bit_count() for s in range(32)
                         if all(bits>>i&1 or not (s>>a&1 and s>>b&1)
                                for i,(a,b) in enumerate(pairs)))
            self.assertEqual(P["clique"](g),expected)

    def test_seven_role_classes(self):
        report=E["report"]()
        caps=report["panel_counts"]
        self.assertEqual(sum(v["lane_pairs"] for v in caps.values()),168960)
        self.assertEqual(caps["projection"]["any8"]["upper_histogram"],
                         {3:19,4:117,5:131,6:42,7:10,8:1})
        self.assertEqual(caps["down"]["any8"]["upper_histogram"],{2:454,3:598,4:36})
        self.assertIsNone(report["checkpoint_coverage"])
        self.assertIsNone(report["measured_gain"])
        self.assertFalse(report["dispatch"])


if __name__=="__main__":
    unittest.main()
