"""Portable receipt checks. Pass --parent for exact v9 source and disposable staging tests."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE/"stage.py"))
R,encode,digest = (G[k] for k in ("R","encode","digest"))
PARENT = None
PIN = "9f82f55a507137f002ad188cb8d3ae5be4d1bc362d9e93bdc2721270e622de76"
HASHES = (
    "e35ccd6a53d905a53e2d425df1efbce865567f60ebeb3787d401e93133b3d7ad",
    "adcf528bec5de06e9896e6a6a740dde7a94fc7b360fbb65a0f7735bb966644c4",
    "3a1328d530a5c8fca1a4996ce71015d923c211e8d1f9b0e15f761d6459a83102",
    "751f875bc607ba23221de700d4387be20a7923124583df35579d24be12aacb95",
    "3b44baac5f5f6fed65c189dba7c1f60353a217d3ff5596e0dda39ce3a8a9ebb7",
    "f76ef3eef525a24885425c4ca9abc849f2855bd2cd35f0205bf4b767106754c7",
    "f810e6f2833637d709f56d7b0f40da5f714dd7e9b594615351f9e734c481c687",
)
SOURCE = dict(schema=1,parent=G["REV"],base=G["BASE"],source=G["SOURCE"],
              generator=digest((HERE/"stage.py").read_bytes()),
              changed=dict(zip(G["MODIFIED"],HASHES,strict=True)))


def fake_objects(root):
    # Tiny ordinary text fixtures, never compiled or executed.
    out = root/R["BIN"]
    out.mkdir(parents=True)
    for name in (*R["OBJECTS"],"project-probe"):
        (out/name).write_bytes(b"fixture "+name.encode())
    xcode = root/"test-dependencies"
    release = xcode/"Build/Products/Release"
    release.mkdir(parents=True)
    for name in R["RELEASE"]:
        (release/name).write_bytes(b"fixture "+name.encode())
    return xcode,release


class Tests(unittest.TestCase):
    def test_stage_binding(self):
        self.assertEqual(digest(encode(G["validate_stage"](SOURCE))),PIN)
        for key,v in dict(schema=True,parent="0"*40,base="1"*64,source="1"*64,
                          generator="0"*64,changed={},path="unexpected").items():
            with self.subTest(field=key),self.assertRaises(ValueError):
                G["validate_stage"]({**SOURCE,key:v})
        changed = deepcopy(SOURCE)
        changed["changed"][G["READER"]] = "0"*64
        with self.assertRaises(ValueError):
            G["validate_stage"](changed)

    def test_dummy_receipts(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            (root/"stage.json").write_bytes(encode(SOURCE))
            xcode,release = fake_objects(root)
            R["snapshot"](root,xcode,"before")
            name = release/R["RELEASE"][0]
            old = name.read_bytes()
            name.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                R["snapshot"](root,xcode,"after")
            assert not (root/"build-inputs.json").exists()
            name.write_bytes(old)
            R["snapshot"](root,xcode,"after")
            raw = (root/"build-inputs.json").read_bytes()
            self.assertNotIn(tmp.encode(),raw)
            valid = G["validate_build"](json.loads(raw),SOURCE)
            self.assertEqual(valid["stage_sha256"],PIN)
            for field,value in dict(unknown=0,release_rechecked=1,binary="0"*64,
                                    stage_sha256="f"*64,release={},objects={}).items():
                with self.subTest(field=field),self.assertRaises(ValueError):
                    G["validate_build"]({**valid,field:value},SOURCE)
            with self.assertRaises(ValueError):
                R["snapshot"](root,xcode,"after")

    def test_capacity_vs_active(self):
        # Cap, matching rows and measured sequential read sizes from the frozen edit_at pair.
        for n,width,cap,hit,base_read,extra_mib,paid,fit in (
            (8192,2048,6144,4096,188746152,90,180,401080320),
            (32704,2044,30660,16352,753509712,630,540,1533542400),
        ):
            pitch = lambda rows: (rows+511)//512*512
            private = pitch(n+64-hit)
            total = lambda mapping: (pitch(mapping)+private)*46080
            self.assertEqual(total(cap)-total(hit),extra_mib<<20)
            self.assertEqual(total(hit),fit)
            # Both variants consume the same active public rows and all but the 64th prediction.
            for mapping in (hit,cap):
                self.assertEqual(min(mapping,hit)+(n+63-hit),n+63)
            self.assertEqual(base_read,52+(hit//width)*(width*46080+1180)+60)
            self.assertEqual(paid,60*(hit//width+1))
            self.assertEqual((pitch(cap)+pitch(n+64-cap))*46080,fit)
            self.assertEqual((cap//width)*60,180 if n==8192 else 900)

    def test_exact_overlay(self):
        if PARENT is None:
            self.skipTest("supply --parent for source checks")
        src = G["inventory"](PARENT)
        generated = G["compose"](src)
        self.assertEqual(G["receipt"](generated),SOURCE)
        self.assertEqual(set(SOURCE["changed"]),{k for k,v in generated.items() if src.get(k)!=v})
        for path,anchor in ((G["READER"],b"    /// A token callback"),
                            (G["ARCHIVE"],b"    func write(")):
            old,new = src[path].split(anchor)[1],generated[path].split(anchor)[1]
            if path==G["ARCHIVE"]:
                old,new = (x.split(b"    func read(")[0] for x in (old,new))
            self.assertEqual(old,new)
        self.assertEqual(generated[G["ARCHIVE"]].count(b"AES.GCM.open("),1)
        self.assertEqual(generated[G["IO"]].count(b"pread("),1)
        self.assertNotIn(b"lseek(",generated[G["IO"]])
        self.assertIn(b'fit && mode == "restored"',generated[G["HOST"]])
        self.assertIn(b'?? "0"',generated[G["HOST"]])
        for name in src:
            with self.subTest(path=name), self.assertRaises(ValueError):
                G["compose"]({**src,name:src[name]+b" "})

    def test_source_and_binary_drift(self):
        if PARENT is None:
            self.skipTest("supply --parent for generated slot checks")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)/"stage"
            self.assertEqual(G["stage"](PARENT,root),SOURCE)
            with self.assertRaises(ValueError):
                G["stage"](PARENT,root)
            xcode,_ = fake_objects(root)
            for when in ("before","after"):
                R["snapshot"](root,xcode,when)
            self.assertEqual(G["build_receipt"](PARENT,root)["stage_sha256"],PIN)
            binary = root/R["BIN"]/"project-probe"
            binary.write_bytes(b"different")
            with self.assertRaises(ValueError):
                G["build_receipt"](PARENT,root)
            target = root/G["ARCHIVE"]
            target.write_bytes(target.read_bytes()+b" ")
            with self.assertRaises(ValueError):
                G["check"](PARENT,root)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    args,rest = parser.parse_known_args()
    PARENT = args.parent
    unittest.main(argv=[__file__,*rest])
