"""Source and fabricated protocol fixtures only."""
import runpy
import sys
import unittest
from pathlib import Path

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Pass the public Research directory before unittest options')
    root = Path(sys.argv.pop(1)).resolve(strict=True)
else:
    root = Path(__file__).resolve().parents[1]
a = runpy.run_path(str(Path(__file__).with_name('compose.py')))
p = a['panel'](root)
test = root/'AttentionRelay'/'test_panel.py'
a['checked'](test,'15c3c9e8c3b5eb9bf84c1561d7cf1083fb06826702e32cea38ab41882f9acd6a')
t = runpy.run_path(str(test))
sha = a['sha']
files, op = a['portable'](root)
host, bench = (files[x].decode() for x in ('M5Relay.swift','RelayBench.swift'))

def rows(timed=False):
    items = t['fixture'](timed)
    items[0]['operator'] = op
    return items

def verify(items):
    raw=t['stream'](items)
    return a['replay'](root,raw,sha(raw))

class Test(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(op,'f7b37274a5a5e831639b1f53a3b71d9c721d887362736e10f03078ed4dd32379')
        self.assertEqual(sha(host.encode()),'850f12658b2aef9ab4fb7f65bc039d27e7278f6e02262a4283400476f65a4b3f')
        self.assertEqual(sha(bench.encode()),'ea05d656e41a6bb89a8db25953b35bf2fc0402b3749535e3fc31dbc12140ee02')
        self.assertEqual(a['recover'](root,files), a['public_swift'](p))
        for name,orig in files.items():
            with self.subTest(swift=name), self.assertRaises(ValueError):
                a['recover'](root,{**files,name:orig+b' '})
        with self.assertRaises(ValueError):
            a['recover'](root,{**files,'unexpected':b''})

    def test_broken_source(self):
        for old,bad in [('[128,5120,1]','[128,1024,1]'),('capacity*w','m*w'),
                        ('converted(dense','wrong(dense'),('view.strides.count == 4','true')]:
            with self.subTest(layout=old), self.assertRaises(ValueError):
                a['recover'](root,{**files,a['HOST']:host.replace(old,bad).encode()})
        for old in ('try barrier(fd, 82, 71)','try barrier(fd, 68, 69)','try quiet(fd)'):
            with self.subTest(barrier=old), self.assertRaises(ValueError):
                a['recover'](root,{**files,a['BENCH']:bench.replace(old,'').encode()})

    def test_barriers(self):
        main=bench.split('static func main() {')[1]
        pos=[main.index(s) for s in ['--synthetic-audit','--barrier','OS_RELAY_275','try channel()',
                                    'try barrier(fd, 82, 71)','try autoreleasepool { try run() }',
                                    'try barrier(fd, 68, 69)','guard Darwin.close(fd) == 0']]
        self.assertEqual(pos,sorted(pos))
        self.assertEqual(main.count('try quiet(fd)'),2)
        for word in ['MLX.', 'M5Relay.', 'MTLCreate', 'measure(']:
            self.assertNotIn(word, main)
        for word in ['--synthetic-audit-then-pairs','DispatchTime','"event":"sample"','if paired']:
            self.assertNotIn(word,bench)
        for word in ['event, 1, 1500','SO_NOSIGPIPE','n == 1, buf[0] == reply',
                     'fd > 2','kind == SOCK_STREAM','try FileHandle.standardOutput.write(contentsOf: raw)']:
            self.assertIn(word,bench)
        self.assertLess(bench.index('MLX.Stream.gpu.synchronize()'),bench.index('"event":"done"'))

    def test_layout(self):
        self.assertEqual(host.count('M5Relay.converted(dense, start + q.dim(2))'),2)
        self.assertIn('return layout(32704,q,state,k,v,start)',host)
        self.assertIn('guard M5Relay.layout(n,q,state,k,v,start)',bench)
        self.assertIn('guard M5Relay.converted(d, end)',bench)
        self.assertIn('view.data.count == a.size * bytes',host)
        self.assertEqual(bench.count('M5Relay.run('),14)
        self.assertEqual(host.count('M5Relay.accepts(q,state,k,v,start,scale)'),1)
        for n,width,cap in [(8192,2048,9728),(32704,2044,33792)]:
            self.assertEqual(cap,((n+64+1024+511)//512)*512)
            for s,m in p['W']['shapes'](n):
                self.assertEqual(m,min(n-s-1,width))
                self.assertIn(m,(width,width-1))
                for h in (40,8):
                    self.assertIn(f'[1,{h},m,128], [128,{128*h},1]',host)
                    self.assertEqual((h-1)*128+(m-1)*h*128+127,m*h*128-1)
                for i in range(6):
                    w=16 if i%3==0 else 2
                    self.assertEqual(7*cap*w+(cap-1)*w+w-1,8*cap*w-1)
                self.assertEqual((s+m-1)*1024+7*128+127,(s+m)*1024-1)

    def test_complete(self):
        self.assertEqual(len(rows()),123)
        result=verify(rows())
        self.assertTrue(result['synthetic_only'])
        self.assertFalse(result['hardware_verified'])
        self.assertEqual((result['audit_shapes'],result['short_fallbacks'],result['audit_dense_words'],
                          result['trace']['sampled_words'],result['trace']['tags']),
                         (18,3,602869760,417680640,2209280))
        self.assertEqual(result['raw_sha256'],sha(t['stream'](rows())))
        self.assertEqual(result['driver_sha256'],sha(bench.encode()))
        self.assertFalse(any(result[k] for k in ('checked_timed_words','dispatch','reader_authorized',
                                                'outer_guard_verified','totals','operator_math_pass_only')))

    def test_censored(self):
        for i in range(123):
            x=rows()
            del x[i]
            with self.subTest(row=i),self.assertRaises(ValueError):
                verify(x)

    def test_conflicting_identities(self):
        for key in ('input_sha256','ref_sha256'):
            x=rows()
            for event in ('oracle','drained'):
                next(r for r in x if r['event']==event)[key]='de'*32
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(x)

    def test_all_comparisons(self):
        fields = {'trace':('head','slabs','visible','fp32_words','tile_bf16','route_words',
                           'resident_diff','relay_diff','bad32','nonfinite','bad_route'),
                  'dense':('diff','bad','words'), 'warm':('diff','bad','words'),
                  'fallback':('diff','bad','words'), 'shape':('n','start','m','seed','capacity')}
        for kind, keys in fields.items():
            for key in keys:
                x=rows()
                next(r for r in x if r['event']==kind)[key]+=1
                with self.subTest(kind=kind,key=key), self.assertRaises(ValueError):
                    verify(x)

    def test_order(self):
        x=rows()
        x[1],x[2]=x[2],x[1]
        with self.assertRaises(ValueError):
            verify(x)
        with self.assertRaises(ValueError):
            verify(x[:1]+x[:1]+x[1:])

    def test_wrong(self):
        for typ,key,val in [('hello','operator',p['OPERATOR']),('shape','capacity',32768),
                            ('fallback','bad',1),('trace','bad_route',1),('trace','bad32',1),
                            ('dense','guards',11),('warm','peak',12<<30),('drained','ref_sha256','ab'*32),
                            ('warm','peak',101),('done','samples',240)]:
            x=rows()
            next(r for r in x if r['event']==typ)[key]=val
            with self.subTest(field=key),self.assertRaises(ValueError):
                verify(x)
        with self.assertRaises(ValueError):
            verify(rows(True))
        raw=t['stream'](rows())
        for b,pin in [(raw,'0'*64),(raw[:-1],sha(raw[:-1])),(raw+raw,sha(raw+raw))]:
            with self.assertRaises(ValueError):
                a['replay'](root,b,pin)

if __name__=='__main__':
    unittest.main()
