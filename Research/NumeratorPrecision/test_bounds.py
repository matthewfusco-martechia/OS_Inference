from pathlib import Path
import struct,runpy,unittest
here=Path(__file__).resolve().parent
b=runpy.run_path(str(here/'bounds.py'))
old=runpy.run_path(str(here/'observer.py'))
oracle=runpy.run_path(str(here.parent/'CausalPV/oracle.py'))
def change(x,i):
    z=bytearray(x)
    z[4*i]^=1
    return bytes(z)
class Test(unittest.TestCase):
    def test_geometry(self):
        found=0
        for (off,key),pos,(_,block) in zip(b['locations'](),old['positions'](),oracle['records'](),strict=True):
            self.assertEqual(key,pos)
            delta=b['inspect_record'](block,key)
            if delta is not None:
                self.assertEqual(delta,0)
                found+=1
        self.assertEqual((found,key,off+3072),(1024,(1,4095,39,2,4064),93323264))
    def test_tail(self):
        for c,t,h,q,s,k in ((1,0,5,2048,0,2016),(0,31,4,2047,2,2016),(1,31,39,4095,2,4064)):
            block=oracle['record'](c,t,h,q,s)
            for i in range(1,8):
                with self.assertRaises(ValueError):b['inspect_record'](change(block,i),(c,q,h,s,k))
    def test_old_gap(self):
        # Use a last row with visible probabilities on the final slab.
        r=63
        ctx=struct.unpack_from('<128H',oracle['context'](r))
        prev=old['record'](oracle['record'](0,0,0,r,1),(0,r,0,1,0),None,None)
        key=(0,r,0,2,32)
        block=change(oracle['record'](0,0,0,r,2),13)
        old['record'](block,key,prev,ctx)
        with self.assertRaisesRegex(ValueError,'denominator'):b['inspect_record'](block,key)
        self.assertIn(b['inspect_record'](change(oracle['record'](0,0,0,r,2),14),key),(-1,1))
    def test_cast_and_prior(self):
        for c,t,h,r in ((1,0,5,2048),(1,31,39,4095)):
            ctx=struct.unpack_from('<128H',oracle['context'](r),256*h)
            prev=None
            for slot in (0,1,2):
                key=(c,r,h,slot,c*2048+t*64+32*(slot-1))
                block=oracle['record'](c,t,h,r,slot)
                if slot==2:
                    with self.assertRaisesRegex(ValueError,'store'):
                        old['record'](block,key,prev,ctx[:-1]+(ctx[-1]^1,))
                if slot==1:
                    with self.assertRaisesRegex(ValueError,'carry link'):
                        old['record'](change(block,112+127),key,prev,ctx)
                prev=old['record'](block,key,prev,ctx)
    def test_gqa(self):
        v=[struct.pack('<128H',*([0x3f80+i]*128)) for i in range(8)]
        ctx=b''.join(z*5 for z in v)
        b['first_token'](ctx,b''.join(v))
        for h in (0,4,5,39):
            with self.assertRaises(ValueError):b['first_token'](change(ctx,h*64+63),b''.join(v))
    def test_sum_order(self):
        a=[2**-24]*16+[0.]*16
        self.assertEqual(b['denominator'](a,1.),1.+2**-20)
        self.assertEqual(b['f'](1+2**-24),1.)
    def test_refs(self):
        a,c,d,e=[b['sha'](bytes([i])) for i in range(4)]
        self.assertTrue(b['policy']([a,c,a,c],(a,c),(d,e)))
        self.assertFalse(b['policy']([d,e,d,e],(a,c),(d,e)))
        with self.assertRaises(ValueError):b['policy']([a,c,a,d],(a,c),(d,e))
        with self.assertRaises(ValueError):b['policy']([a,c,a,c],(a,c),(a,c))
if __name__=='__main__':unittest.main()
