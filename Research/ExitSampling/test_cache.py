"""Synthetic, offline tests. No SDK or real cache required."""
from pathlib import Path
import runpy
import struct
import unittest

classify = runpy.run_path(str(Path(__file__).with_name("modules.py")))["classify"]


def fixture():
    rows = [
        ("__text", "__TEXT", b"", 0, 0x80000000),
        ("__clangast", "__CLANG", b"CPCHtest", 3, 0),
        ("__objc_imageinfo", "__DATA", bytes(4) + b"@\0\0\0", 0, 0x10000000),
    ]
    rows.extend((key, "__DWARF", b"x", 0, 0x02000000) for key in (
        "__debug_abbrev", "__debug_info", "__debug_str", "__apple_names",
        "__apple_objc", "__apple_namespac", "__apple_types", "__debug_line"))
    stream = b"".join(v[2] for v in rows)
    data = struct.pack("<8I", 0xfeedfacf, 0x100000c, 0, 1, 4, 1080, 8192, 0)
    data += struct.pack("<II16sQQQQ4I", 25, 952, b"", 0, len(stream), 1112,
                        len(stream), 7, 7, 11, 0)
    pos = 0
    for name, seg, body, align, flags in rows:
        data += struct.pack("<16s16sQQ8I", name.encode(), seg.encode(), pos,
                            len(body), 1112 + pos, align, 0, 0, flags, 0, 0, 0)
        pos += len(body)
    sym = 1112 + len(stream)
    data += struct.pack("<6I", 50, 24, 1, 917504, 0, 0)
    data += struct.pack("<6I", 2, 24, sym, 4, sym+64, 32)
    data += struct.pack("<20I", 11, 80, 0, 4, 4, 0, 4, *([0]*13)) + stream
    for name, loc, addr in ((26, 1, 0), (20, 2, 0), (1, 2, 0), (14, 3, 8)):
        data += struct.pack("<IBBHQ", name, 14, loc, 0, addr)
    return data + b"\0___clang_ast\0ltmp2\0ltmp1\0ltmp0\0"


class CacheTests(unittest.TestCase):
    def reject(self, *cases):
        for case in cases:
            with self.subTest(length=len(case)):
                with self.assertRaises(ValueError):
                    classify("SDK.pcm", case)

    def test_empty_text(self):
        self.assertEqual(classify("SDK.pcm", fixture()),
                         dict(kind="arm64-clang-ast", text_bytes=0, ast_bytes=8))

    def test_all_truncations(self):
        for n in range(len(fixture())):
            self.reject(fixture()[:n])
        self.reject(fixture()+b"x")

    def test_executables(self):
        self.reject(b"#!", b"\x7fELF", b"\xca\xfe\xba\xbe", b"\xfe\xed\xfa\xcf")
        for kind in [2, 6, 8]:
            d = bytearray(fixture())
            struct.pack_into("<I", d, 12, kind)
            self.reject(bytes(d))

    def test_relocations_imports_code_unknown_sections_etc(self):
        d = fixture()
        for p in [0, 4, 16, 20, 28, 32, 44, 72, 96, 104, 120, 144, 152, 160, 164,
                  168, 172, 184, 216, 224, 232, 236, 240, 248, 264, 999, 1008,
                  1020, 1024, 1032, 1084, 1112, 1120, -94, -87, -7]:
            bad = bytearray(d)
            bad[p] ^= 1
            self.reject(bytes(bad))

    def test_closed_cache_types(self):
        for name, good in (("A.swiftmodule", b"---\npath: abc"),
                           ("modules.timestamp", b""),
                           ("modules.idx", b"BCGI\x01\x08\0\0x")):
            self.assertIn("kind", classify(name, good))
            for bad in (fixture(), b"#!/bin/sh", b"\x7fELF"):
                with self.assertRaises(ValueError):
                    classify(name, bad)
        for key in ("../lib.pcm", "a.dll", "record", "infer.dylib"):
            with self.assertRaises(ValueError):
                classify(key, fixture())


if __name__ == "__main__":
    unittest.main()
