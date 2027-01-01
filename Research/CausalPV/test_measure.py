import runpy,unittest,hashlib
from pathlib import Path
p=Path(__file__).with_name("measure.py")
assert hashlib.sha256(p.read_bytes()).hexdigest()=="559dc8145435fb75b7342c74cb0b5d7d9505128f42f57d8f6e275d329efeb5d7"
m=runpy.run_path(str(p))
a=m['oracle']()

class Tests(unittest.TestCase):
    def test_exact(self):
        row=m['inspect'](a['fixture'](),b''.join(a['reference']()))
        self.assertTrue(row['exact'] and row['paired'])
        self.assertEqual(row['total_words'],44302336)
        self.assertEqual(row['stages']['absent_slab']['words'],256*768)
        self.assertEqual(row['stages']['service']['words'],20971520)
        self.assertEqual(row['stages']['reciprocal']['words'],1024)
    def test_sign_and_absent(self):
        t=m['record_stats']()
        m['measure'](t,[0x8000,0xffff,0x3f81],[0,0,0x3f80],[0],16)
        self.assertEqual((t['words'],t['different'],t['absent'],t['nonfinite'],t['max_ulp'],t['zero_sign']),(3,3,1,1,1,1))
    def test_classification(self):
        raw=bytearray(b''.join(a['reference']()))
        for i in (4,41943044,83886080,83886080+3072+4*368,83886080+6144+4*14):
            raw[i]^=1
        x=m['inspect'](a['fixture'](),bytes(raw))
        self.assertTrue(x['paired'])
        self.assertFalse(x['exact'])
        self.assertEqual({k:v['different'] for k,v in x['stages'].items() if v['different']},
            dict(service=1,instrumented=1,absent_slab=1,pv_first16=1,reciprocal=1))
    def test_identity(self):
        with self.assertRaises(ValueError):m['inspect'](b'',b'')
        with self.assertRaises(ValueError):m['inspect'](bytes(67108864),bytes(93323264))
