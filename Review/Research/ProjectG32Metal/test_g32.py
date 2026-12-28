"""CPU-only checks. Use --mlx PATH to check the local release mlx-swift source."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import struct
import unittest


HERE = Path(__file__).resolve().parent
p = runpy.run_path(str(HERE/"probe.py"))
g = p["g32"]
base = HERE.parents[1]
mlx = None
IDENTITY = "3c29db5f6d92484c5c8e9de8747b62a73f5e26aa60d4a8c8673e7629a45f388b"


def original():
    return {name:(base/name).read_bytes() for name in g["PINS"]}


class TestG32(unittest.TestCase):
    def test_transform(self):
        files = original()
        files["other.cpp"] = b"\x00\xff"
        saved = files.copy()
        out = g["transform"](files)
        self.assertEqual(files,saved)
        self.assertEqual(set(out),set(files))
        self.assertEqual({k for k in files if files[k]!=out[k]},set(g["PINS"]))
        self.assertEqual({k:p["digest"](out[k]) for k in g["PINS"]},g["OUTPUTS"])
        self.assertEqual(out,g["transform"](files))
        with self.assertRaises(ValueError):
            g["transform"](out)
        for key in g["PINS"]:
            invalid = files.copy()
            invalid[key] += b" "
            with self.assertRaises(ValueError):
                g["transform"](invalid)
            del invalid[key]
            with self.assertRaises(ValueError):
                g["transform"](invalid)
        marker = b"// Online softmax"
        self.assertEqual(files[g["KERNEL"]].split(marker)[1],out[g["KERNEL"]].split(marker)[1])
        self.assertEqual(out[g["BACKEND"]].replace(b"size(c.kv_heads*4,2)",b"size(c.kv_heads*2,2)"),
                         files[g["BACKEND"]])
        self.assertIn(b"i % 3 == 0 ? 64 : 8",out[g["ENGINE"]])

    def test_addresses_and_word_order(self):
        width = p["CAPACITY"]
        touched = set()
        for pos in p["ROWS"]:
            for simd in range(8*4):
                head,gnum = divmod(simd,4)
                index = head*width+pos
                dst = (simd//4*width+pos)*4+simd%4
                self.assertNotIn(dst,touched)
                self.assertLess(dst,4*8*width)
                touched.add(dst)
                for lane in range(32):
                    code = dst*16+lane//2
                    channel = gnum*32+lane
                    self.assertEqual(2*code+lane%2,128*index+channel)
                    unpack_lane = channel//4
                    self.assertEqual(dst,4*index+unpack_lane//8)
                    self.assertEqual(code//2,32*index+unpack_lane)
        self.assertEqual(len(touched),43*8*4)
        self.assertEqual((160-144)*8*width*40,165*1024**2)

    def test_affine(self):
        for i in range(32):
            values = p["fixture"](i)
            packed,scale,bias,expected = p["oracle"](values)
            levels = [(packed[j//8]>>(4*(j%8))) & 15 for j in range(32)]
            pairs = bytes(levels[j] | (levels[j^1]<<4) for j in range(0,32,2))
            self.assertEqual(pairs,struct.pack("<4I",*packed))
            words = struct.unpack("<8H",pairs)
            dense = [p["fpbits"](((w>>offset)&15)*p["widen"](scale)+p["widen"](bias))
                     for w in words for offset in (0,4,8,12)]
            self.assertEqual(dense,expected)
            kind = i%8
            if kind in (4,5,6):
                self.assertEqual(levels,[0]*32)
            if kind in (0,1,2,3):
                self.assertEqual(dense,[x<<16 for x in values])
                self.assertNotEqual(packed[0:2],packed[2:4])
            if kind==3:
                self.assertEqual(max(levels),14)
                self.assertLess(max(p["widen"](x) for x in values),0)
            if kind==2:
                self.assertGreater(min(p["widen"](x) for x in values),0)
        self.assertEqual(p["policy_delta"]()["changed"],[])

    def test_replay(self):
        files,identity = p["generated"](base)
        self.assertEqual(identity,IDENTITY)
        self.assertEqual(files["LongContext.hpp"],g["transform"](original())[g["KERNEL"]])
        expected = p["expected"](identity)
        verify = lambda obj:p["verify"](p["encode"](obj),identity)
        self.assertEqual(verify(expected)["checked"],expected)
        for key in expected:
            bad = dict(expected)
            bad[key] = 1 if expected[key]!=1 else 0
            with self.assertRaises(ValueError):
                verify(bad)
        with self.assertRaises(ValueError):
            p["verify"](b'{"bits":4,"bits":4}',identity)
        with self.assertRaises(ValueError):
            verify(dict(expected,unpack_mismatches=False))

    def test_release_source(self):
        if mlx is None:
            self.skipTest("Pass --mlx to check the pinned release file")
        raw = (mlx/"Source/Cmlx/mlx-generated/quantized.cpp").read_bytes()
        self.assertEqual(p["digest"](raw),p["QUANTIZED"])
        fn = raw.split(b"void affine_quantize(",1)[1].split(b"void affine_dequantize(",1)[0]
        for term in (b"float w_max = 0;", b"scale = max((w_max - w_min) / n_bins, eps);",
                     b"float q0 = round(edge / scale);", b"simd_shuffle_down(val, j)"):
            self.assertIn(term,fn)


if __name__=="__main__":
    opts = ArgumentParser(description=__doc__)
    opts.add_argument("--root",type=Path,default=base)
    opts.add_argument("--mlx",type=Path)
    args = opts.parse_args()
    base,mlx = args.root,args.mlx
    unittest.main(argv=["test_g32.py"])
