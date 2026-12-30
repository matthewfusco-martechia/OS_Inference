"""Offline indexing checks. No device entry point."""
from hashlib import sha256
from pathlib import Path
import unittest

SHAPES = dict(q=(5120,5120), k=(1024,5120), v=(1024,5120),
              o=(5120,5120), gate=(17408,5120), up=(17408,5120),
              down=(5120,17408))


def grid(m,n,k,width=32,threads=128):
    if m not in (2048,2047,2044,2043) or (n,k) not in SHAPES.values() or (width,threads)!=(32,128):
        raise ValueError("unsupported geometry")
    return n//32,(m+63)//64


class Panel(unittest.TestCase):
    def test_source(self):
        src = Path(__file__).with_name("relay.metal").read_bytes()
        self.assertEqual(sha256(src).hexdigest(),
            "ed885a3de5ba369e7bd1df36c18a9b67e22b2d39e93216966ac32d98b888b92b")
        self.assertEqual(src.count(b"threadgroup_barrier"),2)
        self.assertLess(src.index(b"threadgroup_barrier"),src.index(b"op.run"))
        self.assertLess(src.index(b"op.run"),src.rindex(b"threadgroup_barrier"))

    def test_tail(self):
        for m in (2048,2047,2044,2043):
            for n,k in SHAPES.values():
                nx,ny = grid(m,n,k)
                self.assertEqual([32*x+i for x in range(nx) for i in range(32)], list(range(n)))
                rows = []
                for y in range(ny):
                    first = 64*y
                    for sg in range(4):
                        base = min(first,m-64)+16*sg
                        self.assertTrue(0<=base<=m-16)
                        rows.extend(i for i in range(base,base+16) if i>=first)
                self.assertEqual(rows,list(range(m)))
                self.assertEqual([g+s for g in range(0,k,64) for s in range(0,64,16)], list(range(0,k,16)))

    def test_coefficients(self):
        for n,k in set(SHAPES.values()):
            for col in (0,n-32):
                for group in (0,k//64-1):
                    bank = {}
                    for tid in range(128):
                        r,off = tid//4,16*(tid%4)
                        meta = (col+r)*(k//64)+group
                        for t in range(2):
                            word = meta*8+off//8+t
                            bits = (word*2654435761)&0xffffffff
                            for j in range(8):
                                loc = r*64+off+t*8+j
                                self.assertNotIn(loc,bank)
                                linear = (col+r)*k+64*group+loc%64
                                self.assertEqual((meta,word),(linear//64,linear//8))
                                byte = bits >> (4*(j&~1))
                                bank[loc] = (byte&240)/16 if j&1 else byte&15
                                self.assertEqual(bank[loc],(bits>>(4*(linear%8)))&15)
                    self.assertEqual(set(bank),set(range(2048)))

    def test_reject(self):
        for args in [(2042,5120,5120),(2048,5120,1024),(2048,5120,5120,64),(2048,5120,5120,32,64)]:
            with self.assertRaises(ValueError):
                grid(*args)


if __name__ == "__main__":
    unittest.main()
