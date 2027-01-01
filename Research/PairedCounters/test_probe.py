import unittest,struct,runpy
from pathlib import Path
from hashlib import sha256
D=Path(__file__).resolve().parent
c=runpy.run_path(str(D/'check.py'))
def wire(delta=0,override=None):
    v=[1,11,12,15,2,16,3,17,18,20,4,21,5,22,25,32,32+delta,41,6,44]
    if override:v[override[0]]=override[1]
    return struct.pack('<20Q',*v)+c['PROOF']
class Test(unittest.TestCase):
    def test_planes(self):
        self.assertEqual(c['oracle'](),c['PROOF'])
        for j in range(15):
            p=bytearray(wire());p[160+j*64]^=1
            with self.assertRaisesRegex(ValueError,'planes'):c['classify'](bytes(p))
    def test_signs(self):
        groups=[sha256(struct.pack('<II',0x184ed9,i)).digest() for i in range(20*2048)]
        self.assertEqual(len(set(groups)),len(groups))
        self.assertTrue(all(any(g) and g!=b'\xff'*32 for g in groups))
        for col in range(5120):
            bits=struct.pack('<I',1<<(4*(col%8)))
            self.assertEqual(bits[(col%8)//2],16 if col%2 else 1)
    def test_classification(self):
        for n,key in [(-1,'intersection_with_exact_consumer'),(0,'touch_only'),(1,'no_intersection_observed')]:
            z=c['classify'](wire(n))
            self.assertEqual(z['observation'],key)
            self.assertEqual(z['adjacent_gap_ticks'],n)
            self.assertFalse(any(v for k,v in z.items() if type(v) is bool))
    def test_invalid(self):
        for item in [(7,15),(6,2),(8,12),(9,22),(15,2**64-1),(16,24),(18,5),(1,0)]:
            with self.assertRaises(ValueError):c['classify'](wire(override=item))
        for data in (wire()[:-1],wire()+b' ',b''):
            with self.assertRaises(ValueError):c['classify'](data)
if __name__=='__main__':unittest.main()
