"""Small in-memory synthetic checks only."""
import copy
from pathlib import Path
from random import Random
import runpy
from types import SimpleNamespace
import unittest

S=SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('proof.py'))))


class FFNSkip(unittest.TestCase):
    def test_legal_rounding_and_cancellation(self):
        self.assertEqual(S.active(16,1/16),1)
        self.assertEqual(S.active(-16,2**19),-0.9453125)
        a=S.witness(2**-24,1)
        self.assertFalse(a['ieee_magnitude_check'])
        self.assertEqual(a['last_bf16'],['3580','0000'])
        b=S.witness(2**-30,-3)
        self.assertLess(abs(b['middle_product']),2**-24)
        self.assertFalse(b['ieee_magnitude_check'])
        self.assertEqual(b['fp32'],['3f800000','3f7fffff','b3800000'])
        self.assertEqual(b['last_bf16'],['b380','0000'])
        c=S.witness(2**-40,1)
        self.assertTrue(c['ieee_magnitude_check'])
        self.assertEqual(c['fp32'][0],c['fp32'][1])
        self.assertEqual(c['last_bf16'],['0000','0000'])

    def test_directional_gap_and_unsigned_guard(self):
        self.assertFalse(S.small_enough(2**-30,1,1))
        self.assertFalse(S.small_enough(0,1,0))
        self.assertTrue(S.small_enough(2**-31,1,1))
        with self.assertRaises(ValueError):
            S.small_enough(float('nan'),1,1)
        self.assertEqual(S.f32(1-2**-25),1)
        self.assertLess(S.f32(1-3*2**-26),1)

    def test_sign_and_finiteness(self):
        a=[[0x8000,0x3f80]*8]*16
        b=[[0x3f80,0]*8]*32
        self.assertTrue(S.conditional_skip(a,b,[0]*512))
        self.assertFalse(S.conditional_skip(a,b,[0]*511+[0x80000000]))
        self.assertFalse(S.conditional_skip(a,b,[1]*512))
        self.assertEqual(S.f32(-0.0+0.0).hex(),'0x0.0p+0')
        for bad in (0x7f80,0xff80,0x7fa1,-1,65536,False):
            with self.assertRaises(ValueError):
                S.support([[bad]+[0]*15]*16,16)

    def test_mask_matches_every_product(self):
        rng=Random(117)
        for i in range(32):
            a=[[rng.choice((0,0x8000,0x3f80)) if k%2 else 0 for k in range(16)] for _ in range(16)]
            b=[[rng.choice((0,0xbf80)) if not k%2 else 0 for k in range(16)] for _ in range(32)]
            if i&1:
                a[-1][0]=b[-1][0]=0x3f80
            zero=not any((x&32767) and (y&32767) for u in a for v in b for x,y in zip(u,v))
            self.assertEqual(zero,not i&1)
            self.assertEqual(S.conditional_skip(a,b,[0x3f800000]*512),zero)

    def test_sentinel_is_an_upper_bound(self):
        rng=Random(901)
        a=[rng.randrange(4) for _ in range(128)]
        b=[rng.randrange(4) for _ in range(160)]
        actual=sum(not x&y for x in a for y in b)
        for k in (0,1):
            possible=S.upper_zero(sum(bool(x&(1<<k)) for x in a),sum(bool(y&(1<<k)) for y in b))
            self.assertGreaterEqual(possible,actual)
        self.assertEqual(S.upper_zero(128,160),0)
        self.assertEqual(S.upper_zero(0,160),128*160)
        with self.assertRaises(ValueError):
            S.upper_zero(129,100)

    def test_clustered_and_dispersed(self):
        masks=S.mask_examples()
        self.assertEqual(masks['clustered']['zero_fraction'],masks['dispersed']['zero_fraction'])
        self.assertEqual(masks['clustered']['skip_fraction'],{'16':.9375,'64':.9375})
        self.assertEqual(masks['dispersed']['skip_fraction'],{'16':0,'64':0})

    def test_gate_budget(self):
        data=S.inputs()
        for n,k30,blocks in [(8192,615,156),(32704,1039,624)]:
            r=S.budget(data,n)
            self.assertEqual(r['uniform_steps_needed'][1],k30)
            self.assertEqual(r['down_tiles']*16*32*16,blocks*2048*S.F*S.H)
            self.assertEqual(r['static_mask_bytes'],13578240)
            self.assertEqual(r['activation_mask_bytes_per_block'],272*1024)
            self.assertGreater(r['required_free_fraction'][2][1],1)
            self.assertLess(r['if_122_and_152_at_every_k16_pct'],3)
            self.assertGreater(r['dense_rhs_iid_zero_fraction']['16'][1],.997)
            self.assertIsNone(r['dense_rhs_iid_zero_fraction']['16'][2])
        self.assertGreater(r['required_free_fraction'][1][1]+.05,1)
        changed=copy.deepcopy(data)
        changed[S.GPU.format(8192)]['rows'].pop(8)
        with self.assertRaises(ValueError):
            S.budget(changed,8192)


if __name__=='__main__':
    unittest.main()
