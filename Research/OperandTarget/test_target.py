"""Offline synthetic checks, including mutated summaries. Does not submit work."""
from pathlib import Path
import copy, json, runpy, unittest

HERE=Path(__file__).resolve().parent
api=runpy.run_path(str(HERE/'target.py'))
class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=api['ref']()
        cls.record=json.loads((HERE/'observed.json').read_bytes())
        cls.small=cls.r['fixture'](16)[1]
        cls.wide=cls.r['fixture'](5120)[1]

    def test_scope(self):
        result=api['study']()
        self.assertEqual(result['old_mismatches'],512)
        self.assertEqual(result['k16_mismatches'],0)
        self.assertFalse(result['eligible_for_timing'])

    def test_wrong_binary(self):
        for lib,host in [(api['LIB0'],api['HOST']),(api['LIB2'],'0'*64)]:
            with self.assertRaises(ValueError):
                api['observed'](16,self.small,lib,host)

    def test_shapes(self):
        for k,raw in [(16,self.wide),(5120,self.small),(32,self.small),(16,self.small[:-4])]:
            with self.assertRaises(ValueError):
                api['observed'](k,raw,api['LIB2'],api['HOST'])

    def test_intermediate(self):
        raw=bytearray(self.wide)
        raw[(158*512+126)*4]^=1
        a=api['observed'](5120,bytes(raw),api['LIB2'],api['HOST'])
        self.assertEqual(a['different_words'],1)
        self.assertEqual(a['first']['panel'],158)
        self.assertEqual(a['first']['row'],3)
        self.assertEqual(a['first']['column'],30)
        self.assertFalse(a['exact'])
        self.assertEqual(raw[-2048:],self.wide[-2048:])

    def test_nan(self):
        a=api['observed'](16,bytes.fromhex('0000c07f')+self.small[4:],api['LIB2'],api['HOST'])
        self.assertFalse(a['finite'])
        self.assertFalse(a['exact'])

    def test_sites(self):
        for target in ('26.0','26.2'):
            rows=[f'target triple = "air64_v28-apple-macosx{target}.0"'.encode(),
                  b'fast_math_disable',api['PRIMITIVE']]
            for index in (0,0,1,1,1,2,2,2,2,2):
                rhs=(b'destination_tensor_get_element_pointer(' if target=='26.0' else
                     b'tensor_get_element_pointer(i32 noundef '+str(index).encode()+b',')
                rows.append(b'call i8* @'+api['ACCESS']+rhs)
            text=b'\n'.join(rows)
            self.assertEqual(sum(api['sites'](text,target).values()),10)
            for bad in [text.replace(b'disable',b'enable'),b'\n'.join(rows[:-1]),
                        text.replace(b'macosx',b'other'),text.replace(api['PRIMITIVE'],b'')]:
                with self.assertRaises(ValueError):api['sites'](bad,target)
            with self.assertRaises(ValueError):api['verify_binary'](text,target,'air')

    def test_promotion(self):
        for key in ('timing','model','service','role_qualified'):
            row=copy.deepcopy(self.record)
            row['scope'][key]=True
            with self.assertRaises(ValueError):api['audit'](row)

    def test_stale(self):
        for key,value in [('k',5120),('supervisor',False),('observed',api['OLD']),
                          ('swap_delta',[4,0]),('different_words',1),('library',api['LIB0']),
                          ('samples',[]),('locked_gpu',[0,0,99,0]),('verifier',1)]:
            row=copy.deepcopy(self.record)
            row['measurements'][0][key]=value
            with self.assertRaises(ValueError):api['audit'](row)

    def test_receipt_identity(self):
        for key in ('supervisor_record','journal'):
            row=copy.deepcopy(self.record)
            row['measurements'][1][key]=row['measurements'][0][key]
            with self.assertRaises(ValueError):api['audit'](row)

    def test_refused(self):
        for changes in [{'arithmetic':True},{'supervisor':0},{'wrapper':0},{'later_swap_delta':[0,0]}]:
            row=copy.deepcopy(self.record)
            row['holds'][1].update(changes)
            with self.assertRaises(ValueError):api['audit'](row)

    def test_rehearsal(self):
        row=copy.deepcopy(self.record)
        row['transport']['sha256']=row['measurements'][1]['observed']
        with self.assertRaises(ValueError):api['audit'](row)

    def test_build(self):
        for key,value in [('shader','0'*64),('host','0'*64),('flags',['-ffast-math']),
                           ('library',api['LIB0']),('deployment','26.0'),('guards',0)]:
            row=copy.deepcopy(self.record)
            row['build'][key]=value
            with self.assertRaises(ValueError):api['audit'](row)
if __name__=='__main__': unittest.main()
