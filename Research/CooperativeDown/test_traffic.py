from collections import Counter
from pathlib import Path
import runpy,unittest
d=runpy.run_path(str(Path(__file__).with_name('traffic.py')))
coords=d['ownership']()
trace=d['trace'];verify=d['verify']

class Test(unittest.TestCase):
    def test_shapes(self):
        for m in d['M']:
            for role in d['DIMS']:
                events=trace(coords,m,role)
                result=verify(coords,m,role,events)
                w=32 if role=='fused' else 64
                self.assertEqual(result['reads_and_stores'],dict(code=512,meta=64,naive_code=1024,
                    naive_meta=1024,x=4096,store=w*(m-1984)))
                counts=result['multiplicity']
                self.assertEqual(counts['code'],{1:512})
                self.assertEqual(counts['meta'],{1:64})
                self.assertEqual(counts['naive_code'],{2:512})
                self.assertEqual(counts['naive_meta'],{16:64})
                self.assertEqual(counts['x'],{1:4096} if m==2048 else {1:64*(m-1985),2049-m:64})
                self.assertEqual(counts['store'],{1:w*(m-1984)})
                self.assertEqual(result['clamped_x'],64*(2048-m))
                self.assertFalse(result['eligible'] or result['emitted_traffic_known'])
                for key,count in [('code',16),('meta',2),('x',128)]:
                    self.assertEqual(Counter(r[0] for r in events[key]),dict.fromkeys(range(32),count))
    def test_incompatible(self):
        for tag in (6,7,8):
            bad=dict(coords);a,b=(tag,0,0),(tag,1,0)
            bad[a],bad[b]=bad[b],bad[a]
            with self.assertRaises(ValueError):trace(bad,2048,'gate')
        with self.assertRaises(ValueError):trace(coords,2045,'gate')
    def test_mutations(self):
        base=trace(coords,2043,'fused')
        for key in base:
            for items in (base[key]+base[key][:1],base[key][1:],base[key][1:]+base[key][1:2]):
                with self.assertRaises(ValueError):verify(coords,2043,'fused',dict(base,**{key:items}))
    def test_routing(self):
        base=trace(coords,2043,'fused')
        for key in ('code','meta','x','store'):
            lane,addr,readers=base[key][0]
            bad_address=('up',addr[-1]) if key in ('code','meta') else 2043*17408
            for item in ((lane^1,addr,readers),(lane,bad_address,readers),(lane,addr,readers[:-1])):
                with self.assertRaises(ValueError):
                    verify(coords,2043,'fused',dict(base,**{key:[item]+base[key][1:]}))

if __name__=='__main__':unittest.main()
