from pathlib import Path
import sys,struct,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reader as r

# Protocol doubles, including dummy identifiers. No GPU arrays or physical evidence.
G,U,S,P=0x3e08,0x3f2f,0x3d90,0x3d45
def mock(y=S,u=U,counts=(0,0,0,0),first=(0xffffffff,0,0,0,0,0,0)):
    out=bytearray(524576)
    struct.pack_into('<23I',out,0,0x41435431,2048,5120,17408,5,6,128,8,35651584,
                     727519744,427822080,2,*counts,*first)
    out[128:288]=b''.join(bytes([i])*32 for i in (1,2,3,4,5 if counts[2] else 4))
    struct.pack_into('<IHH',out,288+8*G,5,y,u)
    struct.pack_into('<IHH',out,288+8*0x8000,35651579,0x8000,U)
    return bytes(out)

class Reader(unittest.TestCase):
    def test_clean_double(self):
        d=r.require_exact(mock())
        self.assertEqual((d['unique'],d['cpu_bad_rows'],d['cpu_bad_row_bounds']),(2,0,[0,0]))
        self.assertFalse(d['custody_verified'] or d['timing_eligible'] or d['mlx_verified'])

    def test_stable_and_changed(self):
        d=r.score(mock(y=S+1))
        self.assertEqual((d['representative_bad_keys'],d['cpu_bad_rows']),(1,5))
        self.assertEqual(d['frozen_product_differences'],0)
        d=r.score(mock(y=S+1,counts=(0,1,0,0),first=(1,G,U,S,P,P,P)))
        self.assertEqual(d['cpu_bad_rows'],4)
        d=r.score(mock(y=S+1,counts=(0,1,1,0),first=(0,0x8000,U,0x8000,0x8000,0,0x8000)))
        self.assertIsNone(d['cpu_bad_rows'])
        self.assertEqual(d['cpu_bad_row_bounds'],[4,6])
        self.assertFalse(d['exact'])

    def test_independent_counts(self):
        d=r.score(mock(counts=(0,0,1,1),first=(0,G,U,S,P+1,P,P)))
        self.assertEqual(d['cpu_bad_rows'],0)
        self.assertEqual(d['frozen_product_differences'],1)
        self.assertEqual(d['host_cast_differences'],1)
        self.assertFalse(d['exact'])
        self.assertEqual(r.score(mock(u=1))['off_grid_up_examples'],1)
        with self.assertRaises(ValueError): r.require_exact(mock(u=1))

    def test_contradictions(self):
        raw=mock()
        for bad in [raw[:-1],raw+b'\0',bytearray(raw),mock(u=0x7fc0),mock(y=0x7f80),
                    mock(counts=(0,0,1,0),first=(0,G,U,S,P,P,P)),
                    mock(counts=(0,1,0,0),first=(0,G,U,S+1,P,P,P)),
                    mock(counts=(0,0,0,1),first=(0,G,U,S,P,P,P+1)),
                    mock(counts=(0,35651583,0,0),first=(1,G,U,S+1,P,P,P))]:
            with self.assertRaises(ValueError): r.score(bad)
        for pos in [0,32,36,43,44,64,92,256,292,288+8*G,len(raw)-1]:
            b=bytearray(raw); b[pos]^=1
            with self.assertRaises(ValueError): r.score(bytes(b))

    def test_signed_zero(self):
        raw=bytearray(mock())
        struct.pack_into('<H',raw,288+8*0x8000+4,0)
        self.assertEqual(r.score(bytes(raw))['cpu_bad_rows'],35651579)

    def test_rounding_hypotheses(self):
        import rounding as q
        results, _ = q.study()
        self.assertEqual(results['FFF-BBB']['silu'],1007)
        gate_words=[0xbe6e,0x3e0b]
        signatures={tuple(q.stages(g,0x3f80,m)[1] for g in gate_words) for m in q.MODES}
        self.assertEqual(len(signatures),4)
        for invalid in ((0x7fc0,0,'FFF'),(0,1,'NNN'),(True,100,'BFF')):
            with self.assertRaises(ValueError):
                q.stages(*invalid)

    def test_sources(self):
        import scalar, render
        host, function=render.probe()
        self.assertEqual(render.sha256(host).hexdigest(),render.HOST)
        self.assertEqual(len(function),893)
        self.assertIn(b'metal::abs(x)',function)
        self.assertIn(b'inputs(x.data(),M*D,5)',host)
        self.assertIn(b'generate(up,6)',host)
        self.assertIn(b'generate(gate,5)',host)
        self.assertIn(b'peerMismatch=p[i]!=q[i]',host)
        self.assertEqual(scalar.audit()['reader_equivalence'],'unverified')
        with self.assertRaises(ValueError):render.compose(b'',b'')

    def test_all_finite(self):
        import scalar
        for gate in range(65536):
            if r.finite(gate):
                self.assertEqual(scalar.stages(gate,0x3f80)[1],r.cpu(gate))

    def test_program_sizes(self):
        elements=2048*17408
        self.assertEqual(elements,r.N)
        self.assertEqual(34816*128*8,elements)
        self.assertEqual(14*elements+17408*5120*41//16+9*512,727519744)
        self.assertEqual(6*(2*elements+512),427822080)
        self.assertEqual(128+5*32+65536*8,r.SIZE)

    def test_report(self):
        rec=r.recorded()
        c=rec['comparison']
        self.assertEqual(c['frozen_product_differences'],10868729)
        self.assertEqual(c['distinct_gate_words'],4657)
        self.assertEqual(rec['guards']['peak_sampled_bytes'],795034752)
        with self.assertRaises(ValueError):r.replay(mock())

    def test_first_difference(self):
        import rounding as q
        c=r.recorded()['comparison']['first_difference']
        g,u=c['gate'],c['up']
        self.assertEqual((c['index'],g,u),(2,0x3e4e,0xbf06))
        self.assertEqual(q.stages(g,u,'FFF'),(0x3f0d,0x3de3,0xbd6e))
        self.assertEqual(q.stages(g,u,'BBB'),(0x3f0c,0x3de1,0xbd6c))
        self.assertEqual([m for m in q.MODES if q.stages(g,u,m)[2]==c['frozen']],['BBB'])

    def test_foreign_claims(self):
        for key,val in [('model',True),('full_mlx',True),('timing',True),('decision','pass')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.check_report(dict(r.recorded(),**{key:val}))
        changes=[('comparison','frozen_product_differences',0),('comparison','nonfinite_positions',1),
                 ('guards','peak_sampled_bytes',12<<30),('guards','swapins_delta',1),
                 ('guards','idle_pct',[[100,64]]*4),('guards','gpu_pct',[0,1,16,2])]
        for group,key,val in changes:
            rec=r.recorded()
            rec[group][key]=val
            with self.subTest(key=key),self.assertRaises(ValueError): r.check_report(rec)
        rec=r.recorded()
        rec['attempts'][-1]['supervisor']=1
        with self.assertRaises(ValueError): r.check_report(rec)

if __name__=='__main__': unittest.main()
