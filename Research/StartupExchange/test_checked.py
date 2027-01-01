from pathlib import Path
import runpy,unittest,hashlib
m=runpy.run_path(str(Path(__file__).with_name('checked.py')))
CAP=m['CAP']
def rows(initial=48962627174):
    return [[p,i+2,*([initial if p in (0,13) else min(CAP,initial)]*2),100+i]
            for i,p in enumerate((0,1,2,3,12,13))]
def encode(lines):
    return ''.join(' '.join(map(str,row))+'\n' for row in lines).encode()
def check(lines):
    return m['phases'](encode(lines),1,8)

class Checked(unittest.TestCase):
    def test_disabled(self):
        s=m['render']()
        self.assertTrue(s.startswith('#error('))
        self.assertEqual(hashlib.sha256(s.encode()).hexdigest(),'42bb44b746aa2cf2ea94f58797cb5ad2903ed139c43cbe793145ed9649f21fea')
        self.assertLess(s.index('defer { pilot.restore() }'),s.index('try pilot.start('))
        self.assertLess(s.index('try pilot.start('),s.index('PromptReader(directory:'))
        self.assertLess(s.index('try pilot.finish()'),s.index('try record(result)'))
        self.assertIn('mlx_set_cache_limit(&old, target) == 0',s)
        self.assertIn('let observed = try exchange(expected)',s)
        self.assertEqual(s.count('result["peak_mlx_bytes"] = Memory.peakMemory'),1)
        helper=s.split('private final class RestorePhases {')[1]
        for x in ('Memory.cacheLimit','Memory.cacheMemory','Memory.activeMemory','Memory.peakMemory'):
            self.assertNotIn(x,helper)

    def test_limits(self):
        for initial in (0,1,CAP-1,CAP,CAP+1,48962627174):
            self.assertEqual(check(rows(initial)),dict(original=initial,changed=initial>CAP,rss=105))
    def test_native_mismatch(self):
        for i in range(6):
            for col in (2,3):
                r=rows()
                r[i][col]+=1
                self.assertRaises(ValueError,check,r)
    def test_matching_wrong_target(self):
        for i in range(1,6):
            r=rows()
            r[i][2:4]=[CAP+1]*2
            self.assertRaises(ValueError,check,r)
    def test_partial_or_reordered(self):
        for i in range(6):
            self.assertRaises(ValueError,check,rows()[:i])
        self.assertRaises(ValueError,check,rows()[::-1])
        self.assertRaises(ValueError,check,rows()+rows())
        self.assertRaises(ValueError,m['phases'],encode(rows())[:-1],1,8)
    def test_lifetime(self):
        for start,end in ((2,8),(1,7),(True,8),(1,1)):
            self.assertRaises(ValueError,m['phases'],encode(rows()),start,end)
        for col,val in ((1,3),(4,0),(4,12<<30),(4,90)):
            r=rows()
            r[3][col]=val
            self.assertRaises(ValueError,check,r)
    def test_prior(self):
        a=m['history']()
        self.assertEqual([x['highest_capped_cache'] for x in a.values()],[227016736,258140676])
        self.assertEqual(m['long_anchor']()['active'],'1f9af20b8ab92266c592e9329a62dbfdfff65f4bfcb3389968f2cb90f3da554a')
if __name__=='__main__':
    unittest.main()
