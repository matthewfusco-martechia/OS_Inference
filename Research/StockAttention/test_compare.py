from pathlib import Path
from hashlib import sha256
from struct import unpack,pack
import runpy
import unittest

HERE=Path(__file__).resolve().parent
C=runpy.run_path(str(HERE/'compare.py'))
N=dict(C['NATIVE'])


def payload(edits):
    for ch,tag,b in C['expected']():
        if (ch,tag) in edits:
            p,v=edits[ch,tag]
            b=b[:p]+v+b[p+len(v):]
        yield b


class Stock(unittest.TestCase):
    def test_sources(self):
        src=HERE.parent/'CausalPV/witness.py'
        self.assertEqual(C['sha'](src.read_bytes()),'c54c1961079bd7ed5ddd10483ff5cdbf0f115f96517c269c7d77b3b7e32e6de9')
        for role in ('host','metal','input'):
            self.assertIn(N[role],src.read_text())

    def test_layout(self):
        x=runpy.run_path(str(HERE/'explain.py'))
        self.assertEqual(x['SIZE'],C['SIZE'])
        pairs=list(x['layout']())
        self.assertEqual(len(pairs),24)
        self.assertEqual(sum(n for i,t,n in pairs[:12]),69926912)
        for item,(ch,tag,block) in zip(pairs,C['expected'](),strict=True):
            self.assertEqual(item,(ch,tag,len(block)))

    def test_all(self):
        raw=b''.join(payload({}))
        self.assertEqual(len(raw),148242432)
        result=C['check'](raw,stock_sha=C['WIRE'],native=N)
        self.assertTrue(result['exact'])
        self.assertIsNone(result['first'])
        self.assertEqual(result['input_sha256'],N['input'])
        self.assertEqual([len(x) for x in result['active']],[6,6])
        self.assertFalse(result['launch_allowed'])

    def test_precision(self):
        q,k,*_=iter(C['O']['blocks']())
        start=2047*2048
        packed=C['encode'](k[start:start+256])
        self.assertEqual(packed[0][32:34],bytes([0xf0,0xb9]))
        self.assertEqual(unpack('<HH',packed[1]),(0x3f80,0x3e8c))
        native,early=[[C['from_bf16'](x) for x in unpack('<128H',C['expand'](*packed,early=e))]
                      for e in (False,True)]
        self.assertEqual(native[64:68],[-3,1.1015625,-.5390625,.0078125])
        self.assertEqual(early[64:68],[-3,1.09375,-.53125,0])
        self.assertEqual([i for i in range(128) if native[i]!=early[i]],list(range(65,128)))
        self.assertRaises(ValueError,C['integer'],1.5)

    def test_mismatch_locations(self):
        # Resealed synthetic payload. The masked, Q-inactive K difference alone
        # vetoes even though every expected context word still agrees there.
        edits={(1,'denseK'):((2047*8+4)*256+66*2,pack('<H',C['bits'](-.53125))),
               (1,'context'):(2048*40*256-2,b'\x80\x7f'),
               (1,'KC'):((7*9728+2047)*64+33,b'\xc9'),
               (1,'VS'):((3*9728+4096)*4+2,b'\x00\x80')}
        raw=b''.join(payload(edits))
        with self.assertRaises(ValueError) as exc:
            C['check'](raw,stock_sha=C['sha'](raw),native=N)
        report=exc.exception.args[0]
        self.assertFalse(report['exact'])
        self.assertEqual(report['first'],report['issues'][0])
        self.assertNotEqual(report['input_sha256'],N['input'])
        self.assertEqual([(m['field'],m['row'],m['head'],m['channel']) for m in report['issues']],
                         [('denseK',2047,4,66),('context',4095,39,127),('KC',2047,7,67),('VS',4096,3,64)])

    def test_canonical(self):
        # One byte pattern per head and row. Padding excluded in every head.
        p=bytearray(8*9728*4)
        expected=sha256()
        for r in range(2048):
            for h in range(8):
                x=pack('<HH',r,h)
                p[(h*9728+r)*4:(h*9728+r+1)*4]=x
                expected.update(x)
        self.assertEqual(C['canonical'](p,4,2048),expected.hexdigest())

    def test_missing(self):
        self.assertRaisesRegex(ValueError,'capture identity',C['check'],b'',stock_sha=C['sha'](b''),native=N)
        for key in N:
            for bad in (dict(N,**{key:None}),{k:v for k,v in N.items() if k!=key}):
                self.assertRaisesRegex(ValueError,'native identity',C['observer'],bad)


if __name__=='__main__':unittest.main()
