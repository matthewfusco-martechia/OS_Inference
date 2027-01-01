from pathlib import Path
import sys, tempfile, unittest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score as s

class Test(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out=Path(folder.name).resolve()/'out'
        self.err=Path(folder.name).resolve()/'err'
        self.markers=b''.join(f'role={role} {op}\n'.encode()
            for role,col,end in [('query',1216,5088),('key',480,992),('value',704,992),
                ('output',4768,5088),('gate',5952,17376),('up',7136,17376),('down',3264,5088)]
            for op in ['control','stripe=0',f'stripe={col}',f'stripe={end}','full'])
        self.raw=(b'R{"ok":true,"roles":7,"rows":2048,"columns_per_tap":96,"prefixes":591396864,'
                  b'"coefficients":4620288,"full_words":106954752,"activation_words":71303168,'
                  b'"peak_buffer_bytes":1140466688}\n')
        self.exits=dict(wrapper=0,supervisor=0,child=0,reap=0)
        self.kw=dict(stdout_sha=s.sha(self.raw),stderr_sha=s.sha(self.markers),pins=list(s.PINS),exits=self.exits)
        self.out.write_bytes(self.raw)
        self.err.write_bytes(self.markers)
        self.out.chmod(0o600)
        self.err.chmod(0o600)

    def test_positive_double(self):
        r=s.verify(self.out,self.err,**self.kw)
        self.assertEqual([x['k']//16 for x in r['roles']],[320]*6+[1088])
        self.assertEqual(len(r['roles']),7)
        self.assertNotIn('exact_attention',r)
        self.assertIn('timing',r['withheld'])

    def test_failure(self):
        f=s.previous_failure()
        self.assertEqual((f['role'],f['first_column'],f['coefficients_checked'],f['byte_index'],
            f['control_byte'],f['relay_byte'],f['cleanup_probe']),('query',0,163840,0,'80','a0','EPERM'))
        # Reconstructed diagnostic from published fields, paired with a forged success.
        err=b'role=query control\nrole=query stripe=0\nprefix byte=0 lhs=80 rhs=a0\nprefix\n'
        self.err.write_bytes(err)
        with self.assertRaises(ValueError): s.verify(self.out,self.err,**(self.kw|dict(stderr_sha=s.sha(err))))

    def test_wires(self):
        for bad in [self.raw[1:],self.raw[:-1],self.raw+b'\n',b'R'+self.raw,
                    self.raw.replace(b'true',b'1'),self.raw.replace(b'2048',b'2048.0'),
                    self.raw.replace(b'"ok":',b'"ok":true,"ok":'),
                    self.raw.replace(b'"ok":',b'"exact_signed_k16":true,"ok":')]:
            self.out.write_bytes(bad)
            with self.assertRaises(ValueError): s.verify(self.out,self.err,**(self.kw|dict(stdout_sha=s.sha(bad))))

    def test_events(self):
        lines=self.markers.splitlines(True)
        for bad in [self.markers+lines[0],b''.join(lines[::-1]),self.markers.replace(b'1216',b'1200'),
                    *[self.markers.replace(line,b'') for line in lines]]:
            self.err.write_bytes(bad)
            with self.assertRaises(ValueError): s.verify(self.out,self.err,**(self.kw|dict(stderr_sha=s.sha(bad))))

    def test_pins_and_exits(self):
        for changed in [dict(stdout_sha='0'*64),dict(stderr_sha='0'*64),dict(pins=s.PINS[::-1]),
                        dict(pins=[*s.PINS[:2],'d64f1aabfad7520525dfdb8ebb91c1d96301095dac50f07d6990dcef343aa208']),
                        dict(exits={}),*[dict(exits=self.exits|{k:v}) for k in self.exits for v in (1,None,False)]]:
            with self.assertRaises(ValueError): s.verify(self.out,self.err,**(self.kw|changed))
        link=self.out.parent/'link'
        link.symlink_to(self.out)
        with self.assertRaises(ValueError): s.verify(link,self.err,**self.kw)
        self.out.chmod(0o644)
        with self.assertRaises(ValueError): s.verify(self.out,self.err,**self.kw)

    def test_flags(self):
        fields='exact_coefficients exact_signed_k16 exact_activated_rows exact_final exact_attention exact_active_state guards'
        flags=dict.fromkeys(fields.split(),True)
        kw=self.kw.copy()
        del kw['stdout_sha']
        summary=s.coverage()[2]
        for bad in [flags,flags|summary,summary|dict(ok=1),summary|dict(rows=2048.0),
                    *[summary|{k:True} for k in summary if k!='ok']]:
            with self.assertRaises(ValueError): s.verify_record(bad,self.markers,**kw)

    def test_aggregate(self):
        r=s.recorded()
        self.assertEqual(s.sha(self.raw),r['files']['stdout_sha256'])
        self.assertEqual(s.sha(self.markers),r['files']['stderr_sha256'])
        self.assertEqual(r['sampled_peak_bytes'],1155974512)
        self.assertEqual(r['counts']['peak_buffer_bytes'],1140466688)
        self.assertFalse(r['active_kv_verified'] or r['model_run'] or r['timing_eligible'])

    def test_work(self):
        roles=s.coverage()[0]
        self.assertEqual([r['n'] for r in roles],[5120,1024,1024,5120,17408,17408,5120])
        self.assertEqual([r['k'] for r in roles],[5120]*6+[17408])
        self.assertEqual(sum(r['full_words'] for r in roles),106954752)
        self.assertEqual(sum(r['prefixes'] for r in roles),591396864)
        self.assertEqual(sum(r['coefficients'] for r in roles),4620288)

if __name__=='__main__': unittest.main()
