"""Small CPU-only proofs and refusal tests. No files written."""
import itertools
import runpy
import struct
import unittest
from pathlib import Path
from unittest.mock import patch


p=runpy.run_path(str(Path(__file__).with_name("pair.py")))


def f32(x):
    return struct.unpack("!f",struct.pack("!f",x))[0]


def separate(x,w,carry):
    for a,b in zip(x,w,strict=True):
        carry=f32(carry+a*b)
    return carry


class Arithmetic(unittest.TestCase):
    def test_full_carries(self):
        # The input and affine values are all exact integers. Check every
        # prefix against two distinct serial FP32 dots, even beyond K=5120.
        carry=expected=(0,0)
        for t in range(1088):
            x=[(t+i)%2 for i in range(16)]
            gate=[1+(i+t)%2 for i in range(16)]
            up=[1+(i//2+t)%3 for i in range(16)]
            carry=p["step"](x,gate,up,carry)
            expected=tuple(separate(x,w,c) for w,c in zip((gate,up),expected))
            self.assertEqual(carry,expected)
            self.assertEqual(struct.pack("!ff",*carry),struct.pack("!ff",*expected))

    def test_small_binary(self):
        for bits in itertools.product((0,1),repeat=9):
            x,g,u=(list(bits[i:i+3])+[0]*13 for i in (0,3,6))
            self.assertEqual(p["step"](x,g,u),(sum(a*b for a,b in zip(x,g)),
                                               sum(a*b for a,b in zip(x,u))))
        # span is exactly a power of two. R must exceed it to decode the high endpoint.
        self.assertEqual(p["step"]([1]*8+[0]*8,[2]*8+[1]*8,[2]*16),(16,16))
        self.assertEqual(p["step"]([1]*16,[3]*16,[4]*16),(48,64))

    def test_refusal(self):
        one=[1]*16
        for value in (-1,0.5,False,-0.0,float("inf"),float("nan"),257):
            self.assertIsNone(p["step"]([value]*16,one,one))
        self.assertIsNone(p["step"](one[:-1],one,one))
        self.assertIsNone(p["step"](one,one,one,(1<<24,0)))
        self.assertIsNone(p["step"]([1<<20]*16,one,one))
        self.assertIsNone(p["step"](one,[15]*15+[0],one))

    def test_collision_affine4(self):
        # Legal signed scale and 64-channel groups with both endpoints.
        g,u=([15-int(i==k) if i<16 else 0 for i in range(64)] for k in (0,1))
        for t in (g,u):
            self.assertEqual((min(t),max(t)),(0,15))
        gate,up=([15-c for c in codes[:16]] for codes in (g,u))
        rhs=[a+256*b for a,b in zip(gate,up)]
        self.assertTrue(all(map(p["fits"],rhs)))
        for (i,j),w in zip(((129,128),(128,129)),p["witness"](),strict=True):
            q=[256*i,j,256*j,i]+[1]*12
            x=[k*2**-16 for k in q]
            ordinary=tuple(p["bf_word"](separate(x,t,0)) for t in (gate,up))
            self.assertEqual(ordinary,w["bf16"])
            self.assertEqual(struct.pack("!f",separate(x,rhs,0)).hex(),w["fp32"])
            self.assertIsNone(p["step"](q,gate,up))

    def test_42_bits_and_metadata(self):
        self.assertEqual(p["capacity"]()["exact_k16_pairs"],1<<42)
        prev=None
        for d in itertools.product((128,251,255),repeat=6):
            row=p["digits"](d)
            x=[a*2**-24 for a in row]
            side=(sum(row),min(row),max(row),[int(p["bf_word"](a),16)>>7 for a in x])
            if prev is not None:
                self.assertEqual(prev,side)
            prev=side
            vals=[int(separate(x,[int(k<=i<k+3) for i in range(16)],0)*2**24)
                  for k in (0,3)]
            self.assertEqual(tuple(b for v in vals for b in v.to_bytes(3,"little")),d)
        with self.assertRaises(ValueError):
            p["digits"]([255]*5+[256])

    def test_width_exclusion_even_with_cancellation(self):
        # Exact membership via independent float packing, including signs.
        for low in (-63,-16,-3,0,2,8,13,64):
            for bits,radix in itertools.product((8,11),(128,256,512,2048,4096,8192,32768)):
                veto=p["incompatible"]([low]*16,radix,bits)
                if veto:
                    self.assertEqual(veto,65535)
                    for h in (-31,-2,-1,1,2,31):
                        val=(low+radix*h)/64
                        if bits==8:
                            self.assertNotEqual(struct.pack("!f",val)[2:],b"\0\0")
                        else:
                            self.assertNotEqual(struct.unpack("!e",struct.pack("!e",val))[0],val)
        with self.assertRaises(ValueError):
            p["incompatible"]([1]*16,4095,8)

    def test_mask_is_necessary_only(self):
        zeros=p["census"](bytes(1536),1)
        self.assertEqual(zeros["bf16"]["directed_edges"],32*31)
        self.assertEqual(zeros["bf16"]["possibly_complete_panels"],1)
        with self.assertRaises(ValueError):
            p["census"](bytes(1535),1)
        with self.assertRaises(ValueError):
            p["census"](struct.pack("<H",0x7f80)+bytes(1534),1)

    def test_linear_correction_can_work(self):
        # Private H_i is a unit vector, and C is the all-ones vector.
        # Every U_i equals H_i+C. The exact test must leave this case open.
        g=[tuple(int(i==j) for j in range(16)) for i in range(16)]
        u=[tuple(1+a for a in v) for v in g]
        self.assertEqual(p["correction"](g+u),0)
        self.assertFalse(p["independent"](g[:8]+u[:8]))
        x=list(range(16))
        c=separate(x,[1]*16,0)
        for i in range(16):
            self.assertEqual(separate(x,u[i],0),separate(x,g[i],0)+c)

    def test_late_pivot_and_degenerate_pair(self):
        # Planes spanned by adjacent unit vectors on a 16-cycle. Only
        # neighboring planes intersect even though most first minors vanish.
        g=[tuple(int(i==j) for j in range(16)) for i in range(16)]
        self.assertEqual(p["correction"](g+g[1:]+g[:1]),120-16)
        self.assertEqual(p["correction"](g+g),0)
        self.assertTrue(p["independent"](g[::-1]))
        self.assertFalse(p["independent"](g[:15]+[tuple(2*a-3*b for a,b in zip(g[1],g[7]))]))
        with self.assertRaises(ValueError):
            p["correction"](g+g[:15])


class Archive(unittest.TestCase):
    def test_changed_source(self):
        raw=Path.read_bytes
        with patch.object(Path,"read_bytes",lambda path:raw(path)+b"\0"):
            with self.assertRaisesRegex(ValueError,"source digest"):
                p["report"]()

    def test_frozen_inputs_and_optimism(self):
        report=p["report"]()
        self.assertFalse(report["dispatch"] or report["release"] or report["measured_candidate"])
        for key,k in (("projection",320),("down",1088)):
            census=report["synthetic"][key]
            self.assertEqual(census["possible_directed_edges"],k*32*31)
            self.assertEqual(census["fixed_pairs"]["first_eight_rank16_panels"],k)
            self.assertEqual(census["fixed_pairs"]["disjoint"],120*k)
            for precision in ("bf16","fp16"):
                self.assertEqual(census[precision]["necessary_conflicts_per_pair"],4)
                self.assertEqual(census[precision]["directed_edges"],0)
                self.assertEqual(census[precision]["output_updates_at_most"],0)
        for key,seconds,margin in (("8192",1.825820,1087193088),("32704",7.491596,-21676032)):
            model=report["lengths"][key]["modeled"]
            self.assertEqual(model["perfect_pair_saving_s"],seconds)
            self.assertEqual(model["storage"]["optimistic_replace_all_margin"],margin)
            self.assertLess(model["storage"]["duplicate_all_margin"],0)
            self.assertLess(model["eight_equal_price_corrections_per_16_vs_original_pct"],30)
            self.assertGreater(model["perfect_pair_vs_original_pct"],30)
            thresholds=model["thresholds"]
            self.assertFalse(thresholds["60pct_original"]["possible_even_with_free_gateup"])
            for target in thresholds.values():
                coverage=target["required_paired_pct_if_prechecked"]
                self.assertAlmostEqual(target["required_paired_pct_if_recompute_misses"],
                                       50+coverage/2,places=5)


if __name__=="__main__":
    unittest.main()
