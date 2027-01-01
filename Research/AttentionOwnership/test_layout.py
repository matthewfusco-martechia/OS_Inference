import unittest, runpy
from pathlib import Path
from hashlib import sha256
api = runpy.run_path(str(Path(__file__).with_name('layout.py')))
inspect, rec = api['inspect'], api['REC']
none = 0xffffffff

def fixture():
    out = bytearray()
    for t in range(9):
        for l in range(32):
            cap = 8 if t in (0,3,6) else 16
            out.extend(rec.pack(t,l,2,cap))
            for i in range(64):
                if i>=cap:
                    out.extend(rec.pack(i,2,none,none))
                    continue
                qid = l>>2
                row = ((qid&4)|((l>>1)&3)) + (i%8>>2)*8
                col = ((qid&2)|(l&1))*4+i%4
                if i>=8:
                    if t==7: row+=16
                    else: col+=16
                out.extend(rec.pack(i,1,col,row))
    return bytes(out)

def replace(d,tag,lane,slot,*fields):
    offset = ((tag*32+lane)*65+1+slot)*16
    return d[:offset]+rec.pack(*fields)+d[offset+16:]

class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_emit(self):
        src = api['emit']()
        self.assertEqual(sha256(src.encode()).hexdigest(),'f50d40af7b8fbf60bdd868e3e07e85b4c0aaeee7423b9a3ad2493362b732cf1a')
        self.assertNotIn('.run(',src)
        self.assertEqual(len(self.data),299520)
        self.assertTrue(inspect(self.data)['fixed_compatible'])

    def test_permute(self):
        d = replace(self.data,4,0,8,8,1,17,0)
        d = replace(d,4,0,9,9,1,16,0)
        r = inspect(d)
        self.assertTrue(r['complete'])
        self.assertFalse(r['fixed_compatible'])
        self.assertEqual(r['pv_valid_slot_changes'],dict(A=0,B=2,C=0))

    def test_overlap_bounds(self):
        for val,category in [((1,1,0),'duplicates'),((1,16,0),'outside'),((0,none,none),'invalid')]:
            r = inspect(replace(self.data,7,0,0,0,*val))
            self.assertFalse(r['complete'])
            self.assertFalse(r['fixed_compatible'])
            plane = r['planes']['qk_relaxed.B']
            self.assertEqual((plane[category],plane['missing']),(1,1))

    def test_wire(self):
        for bad in (self.data[:-1],self.data+b'!',bytes(len(self.data)),
                    *(replace(self.data,0,0,-1,*v) for v in ((1,0,2,8),(0,1,2,8),(0,0,3,8),(0,0,2,65))),
                    replace(self.data,0,0,0,1,1,0,0),replace(self.data,0,0,8,8,2,0,0),
                    replace(self.data,0,0,8,8,1,3,0)):
            with self.assertRaises(ValueError): inspect(bad)
if __name__=='__main__': unittest.main()
