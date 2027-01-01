"""Synthetic tests for independent 125 recount and byte-exact review comparison."""
import runpy,struct,unittest,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
p=D/'scalar.py'
v=runpy.run_path(str(p))
def binary(words):return struct.pack('<%dH'%len(words),*words)
def case(x,y,z,chunk=0):return v['analyze'](binary(x),binary(y),binary(z),chunk,width=2,heads=2)

class Measure(unittest.TestCase):
    def test_exact(self):
        r=case([1]*4,[1]*4,[1]*4)
        self.assertEqual([r['different'],r['baseline'],r['affected_rows']],[0]*3)
        self.assertIsNone(r['first'])
    def test_disjoint(self):
        r=case([1,2,1,2],[1]*4,[4,3,1,1],1)
        self.assertEqual([r['corrected'],r['all_distinct'],r['introduced'],r['shared']],[1]*4)
        self.assertEqual(r['first'],[1,0,1])
        self.assertEqual(r['different'],2)
    def test_overlapping(self):
        r=case([2,1,1,1]*2,[1]*8,[2,2,1,1]*2)
        self.assertEqual((r['all_distinct'],r['shared'],r['corrected'],r['introduced']),(0,2,2,0))
        self.assertEqual(r['ulps'],[(1,2)])
    def test_signed(self):
        r=case([0x8000,0x3f80,0xbf80,2],[0,0x3f81,0x3f80,2],[0]*4)
        self.assertEqual((r['sign'],r['max_abs'],r['different']),(2,2.,3))
        self.assertEqual(r['ulps'][0],(0,1))
    def test_vector(self):
        r=case([3,4,1,1],[1]*4,[1]*4)
        self.assertEqual(r['hist'],[(2,1)])
        self.assertEqual(r['by_head'],[2,0])
    def test_missing(self):
        with self.assertRaises(ValueError):case([1],[2],[3])
        with self.assertRaises(ValueError):case([1]*4,[2]*5,[3]*4)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):case([1,2,1,1],[0x7f80]*4,[1]*4)
    def test_wire(self):
        t={'x': [([98,99],0)]}
        first=json.dumps(t,sort_keys=True)+'\n'
        self.assertNotEqual(t,json.loads(first))
        for n in [None,False,1,3]:
            altered={'x':[([98,99],n)]}
            self.assertNotEqual(json.dumps(altered,sort_keys=True)+'\n',first)
        self.assertEqual(json.dumps(json.loads(first),sort_keys=True)+'\n',first)
