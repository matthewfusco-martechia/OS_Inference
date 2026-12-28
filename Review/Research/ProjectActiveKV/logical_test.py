"""Synthetic byte-level and cross-language audit tests. One tiny plane at a time."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE/"logical.py"))
PROMPT = "a"*64


def fake(profile,rows,pitch=68,damage=None):
    def read(i):
        width = a["stride"](profile,i)
        raw = bytearray([i])*(8*pitch*width)
        for h in range(8):
            lo = h*pitch*width
            raw[lo]=(11*i+h)%251
            raw[lo+3*width]=253
            raw[lo+66*width-1]=254
            if damage and damage[:2]==(i,h):
                raw[lo+damage[2]*width+damage[3]] ^= 1
        return raw
    return a["snapshot"](profile,PROMPT,3,pitch,rows,read)


def receipt(profile,n=8192):
    k,v=a["WIDTHS"][profile]
    def planes(rows):
        return [a["digest"](f"{profile}/{rows}/{i}".encode()) for i in range(240)]
    pre = a["mark"](profile,PROMPT,n,n,planes(n))
    end = a["mark"](profile,PROMPT,n,n+63,planes(n+63))
    return dict(schema=1,profile=profile,key=k,value=v,checkpoint=a["CHECKPOINT"],prompt_sha256=PROMPT,
                pitch=a["PITCH"][n],prefill=pre,prefix_after_decode=pre["sha256"],final=end)


class Logical(unittest.TestCase):
    def test_padding_and_tail(self):
        for profile in a["WIDTHS"]:
            pre,final=fake(profile,3),fake(profile,66)
            self.assertEqual(final,fake(profile,66,80))
            self.assertEqual(pre,fake(profile,3,damage=(5,7,3,0)))
            self.assertEqual(final,fake(profile,66,damage=(5,0,66,0)))
            for i,h,t,d in ((0,0,0,0),(1,2,2,3),(2,3,3,1),(3,1,8,63),(4,0,0,2),(239,7,65,3)):
                other=fake(profile,66,damage=(i,h,t,d))
                self.assertNotEqual(final["sha256"],other["sha256"])
                self.assertEqual([j for j,(x,y) in enumerate(zip(other["planes"],final["planes"])) if x!=y],[i])

    def test_orientation_and_geometry(self):
        self.assertNotEqual(fake("k32",3)["planes"][0],fake("v32",3)["planes"][0])
        for p in a["WIDTHS"]:
            self.assertEqual(sum(a["stride"](p,i)*8 for i in range(240)),48640)
            other="v32" if p=="k32" else "k32"
            for bad in (lambda i:bytes(8*68*a["stride"](other,i)),lambda i:bytes(8*68*a["stride"](p,i)-1)):
                with self.assertRaises(ValueError):
                    a["snapshot"](p,PROMPT,3,68,3,bad)
            for rows in (2,4,65,67):
                with self.assertRaises(ValueError):
                    fake(p,rows)

    def test_receipt_and_repeat(self):
        for p in a["WIDTHS"]:
            for n in a["PITCH"]:
                ref=receipt(p,n)
                a["verify"](ref,p,PROMPT,n)
                a["compare"](ref,deepcopy(ref))
                for mutate in (lambda r:r.update(key=r["value"]),
                               lambda r:r.update(profile="g64"),
                               lambda r:r.update(checkpoint="e"*64),
                               lambda r:r.update(prefix_after_decode="e"*64),
                               lambda r:r["prefill"].update(active_tokens=n+1),
                               lambda r:r["final"]["planes"].reverse(),
                               lambda r:r["final"]["planes"].pop(),
                               lambda r:r["final"].update(active_bytes=(n+64)*48640),
                               lambda r:r.update(prompt_sha256="d"*64)):
                    bad=deepcopy(ref)
                    mutate(bad)
                    with self.assertRaises(ValueError):
                        a["verify"](bad,p,PROMPT,n)
                bad=deepcopy(ref)
                planes=bad["final"]["planes"]
                planes[1]="c"*64
                bad["final"]=a["mark"](p,PROMPT,n,n+63,planes)
                a["verify"](bad,p,PROMPT,n)
                with self.assertRaisesRegex(ValueError,"layer 0 plane KS"):
                    a["compare"](ref,bad)
        with self.assertRaises(ValueError):
            a["compare"](receipt("k32"),receipt("v32"))

    def test_swift_fixture(self):
        if not SWIFT:
            self.skipTest("add --swift for the Swift CPU interpreter")
        src=b"\n".join((HERE/k).read_bytes() for k in ("ActiveKV.swift","Fixture.swift"))
        with TemporaryDirectory() as tmp:
            raw=subprocess.check_output(["swift","-swift-version","5","-module-cache-path",tmp,"-"],input=src)
        for p,r in zip(("k32","v32"),json.loads(raw),strict=True):
            self.assertEqual(r["profile"],p)
            self.assertEqual(r["prefill"],fake(p,3))
            self.assertEqual(r["prefix_after_decode"],r["prefill"]["sha256"])
            self.assertEqual(r["final"],fake(p,66))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--swift",action="store_true")
    SWIFT=cli.parse_args().swift
    unittest.main(argv=[__file__])
