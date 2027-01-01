"""Source invariants only. Never touch example paths or run the C fixture."""
from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name('adapter.py')))
args = ('/test/a/demo', '/test/b/pin')
files = m['materials'](*args)
body = files['Bridge.c']
old = m['baseline']()


class Static(unittest.TestCase):
    def test_projection(self):
        verdict = m['verify'](files, *args)
        self.assertEqual(verdict['sha256'], '156d750a95db08d8499fbbd285126a00958da9296baf87ab21da586b9e14034f')
        self.assertFalse(verdict['authority'] or verdict['launch'] or verdict['runtime_verified'])
        for k in ('Bridge.h', 'Probe.h', 'Probe.swift'):
            self.assertEqual(old[k], files[k])
        patches = m['edits'](*args, ())
        self.assertEqual(m['transform'](body, ((b,a,n) for a,b,n in reversed(patches))), old['Bridge.c'])

    def test_paths(self):
        for path in ('/test/a/x', '/TEST/A/y', '/test/a/other/z', '/test/b/../z',
                     '/test//pin', '/test/b/.', '/test/b/x"', '/test/b/x\n', '/test/b/x\\',
                     '/test/b/x\0', 'relative', '/test/' + 'x'*256):
            with self.assertRaises(ValueError):
                m['materials'](args[0],path)

    def test_environment(self):
        env = ('PATH=/test/one two:/bin', 'HOME=/test/private', 'LC_ALL=C')
        out = m['materials']('/test/a b/demo',args[1],env)['Bridge.c']
        self.assertIn(b'{"PATH=/test/one two:/bin","HOME=/test/private","LC_ALL=C",NULL}',out)
        for invalid in (('MODE=yes',),('PYTHONPATH=/tmp',),('DYLD_X=/tmp',),('HOME=/a','HOME=/b'),
                        ('PATH=:/bin',),('PATH=/bin:.',),('LANG=C\n',),['LANG=C']):
            with self.assertRaises(ValueError):
                m['materials'](*args,invalid)
        for expr in (b'*_NSGetArgc()!=1',b'argv[1]',b'strcmp(argv[0],app287)',
                     b'strcmp(image_name,app287)',b'strcmp(env[i],env287[i])',b'return !env[i]'):
            self.assertIn(expr, body)

    def test_preserved_identity(self):
        baseline = old['Bridge.c']
        span = baseline[baseline.index(b'static int same('):baseline.index(b'static int isolated(')]
        self.assertIn(span,body)
        self.assertEqual(body.count(b'sealed287(&product)'),5)
        self.assertIn(b'stable287(seal) && identity(seal) && stable287(seal)',body)
        self.assertIn(b'inspect287(app287,s,NULL) && inspect287(file287,s+2,expected)',body)
        self.assertIn(b'return snapshot287(retained287,seal->sha);',body)
        self.assertIn(b'!trusted_seal(&product)',body)

    def test_reject_altered_predicates(self):
        for expr in (b'!only287(parent,name)', b'out[1].st_size!=65',
                     b'pread(fd,raw,sizeof(raw),0)!=65', b"raw[64]!='\\n'",
                     b"raw[i]<='f'", b'out[1].st_nlink!=1', b'out[1].st_uid!=getuid()',
                     b'out->st_uid!=getuid()', b'0400 : 0500', b'!=0700', b'O_NOFOLLOW',
                     b'AT_SYMLINK_NOFOLLOW', b'!match287(retained287+i,now+i)',
                     b'memcmp(expected,seal->sha,65)', b'image(seal->path,seal->sha)'):
            self.assertIn(expr,body)
            with self.assertRaises(ValueError):
                m['verify']({**files,'Bridge.c':body.replace(expr,b'1')},*args)
        for drift in ({**files,'extra':b''},old,{**files,'Probe.swift':b''}):
            with self.assertRaises(ValueError):
                m['verify'](drift,*args)


if __name__=='__main__':
    unittest.main()
