from copy import deepcopy
from pathlib import Path
import runpy
import unittest

v = runpy.run_path(str(Path(__file__).with_name("verify.py")))


class Summary(unittest.TestCase):
    def test_aggregate(self):
        report = v['check'](v['recorded']())
        self.assertEqual(report, dict(exact=True, paired=True, decision='pass_synthetic_only',
                         regenerated=True, physical_reexecution=False, service=False, timing=False))

    def test_drift(self):
        for key, field, val in [('guards','swapouts_delta',1), ('exits','reap',False),
                                ('score','paired',False), ('scope','real_model',True)]:
            bad = deepcopy(v['recorded']())
            bad[key][field] = val
            with self.assertRaises(ValueError):
                v['check'](bad)

    def test_boundary(self):
        for q, slab, factor, den, num in [(31,32,1,32,1/4),(32,32,1/4,9,-5/16),
            (2048,2048,1/4,513,1/8),(2048,2080,1,513,1/8),(2056,2048,1/16,2075/16,129/32)]:
            import struct
            slot = 1 + (slab - q//64*64)//32
            wire = v['oracle']['record'](q//2048,(q%2048)//64,0,q,slot)
            get = lambda i: struct.unpack_from('<f',wire,i*4)[0]
            self.assertEqual((get(10), get(13), get(498)), (factor,den,num))


if __name__ == '__main__':
    unittest.main()
