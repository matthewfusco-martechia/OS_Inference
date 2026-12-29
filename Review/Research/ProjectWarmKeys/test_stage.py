"""Source-only composition tests. No native build or staging is performed."""
from pathlib import Path
import json
import runpy
import unittest

HERE=Path(__file__).resolve().parent
M=runpy.run_path(str(HERE/"study.py"))
G=M["G"]
H=G["G"]
warm=G["ROOT"].parent/"project-warm-interactive"
combined=G["ROOT"].parent/"project-combined"


class Overlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before=H["inventory"](warm)
        cls.files,cls.receipt=G["compose"](warm,combined)

    def test_scope_and_pins(self):
        changes={path for path,b in self.files.items() if b!=self.before.get(path)}
        self.assertEqual(changes,{G["READER"],"build.sh"} |
            {"Research/ProjectSession/"+k+".swift" for k in ("AdmissionContract","Probe","StopContract","WarmControl")} |
            {"Sources/OscillaEngine/"+k for k in ("Engine.cpp","ProjectBudget.cpp","ProjectPrefix.cpp",
             "Metal/LongContext.hpp","Metal/ProjectAttention.hpp","Metal/MetalBackend.mm")})
        self.assertEqual(M["digest"](M["encode"](self.receipt)),M["STAGE"])
        self.assertEqual(M["digest"](M["encode"](self.receipt["files"])),M["SOURCE"])
        self.assertEqual(self.receipt["cache"],dict(bits=4,key=32,value=64,row=48640))
        self.assertIn(b'set -- "$xroot" warmkeys warm',self.files["build.sh"])
        self.assertNotIn(b"-DOS_PROJECT_BACKGROUND_RELEASE",self.files["build.sh"])

    def test_warm_ledger_and_decoder(self):
        shared,_=G["K"]["compose"](combined)
        for k in ("ProjectBudget.cpp","Metal/LongContext.hpp","Metal/MetalBackend.mm","Metal/ProjectAttention.hpp"):
            name="Sources/OscillaEngine/"+k
            self.assertEqual(self.files[name],shared[name])
        source=self.files["Sources/OscillaEngine/Engine.cpp"]
        self.assertEqual(source.count(b"i % 3 == 0 ? 64 : (i % 6 < 3 ? 8 : 4)"),2)
        self.assertNotIn(b"i % 3 == 0 ? 64 : 4",source)
        reader=self.files[G["READER"]]
        self.assertIn(b"write(keys, 0, 32)",reader)
        self.assertIn(b"groupSize: base == 0 ? 32 : 64",reader)
        self.assertNotIn(b"packed.updateQuantized",reader)
        # The sole change to the warmup is the independent K32 natural digest.
        key=G["SRC"]+"/WarmControl.swift"
        stock=M["G64"]["controls"][2]["cache_sha256"]
        self.assertEqual(self.files[key],self.before[key].replace(stock.encode(),G["CHAT"].encode()))

    def test_fixed_commands(self):
        entry=self.files[H["ENTRY"]].decode()
        allowed=json.loads(entry.split("let keysAllowed: [[String]] = ",1)[1].split("let selected =",1)[0])
        self.assertEqual(allowed,[G["CANCEL"]+["contract"]]+[
            cmd+[arm] for cmd,arm in zip(*M["Warm"].schedule(32704,"screen"),strict=True)])
        self.assertEqual(len({c[1] for c in allowed}),17)
        self.assertIn('keysArgs[2] == "32704"',entry)
        self.assertIn('keysEnv["OS_PROJECT_WARM_KEYS"] == "1"',entry)
        self.assertLess(entry.index("keysAllowed.contains"),entry.index("try await interactiveContract"))
        self.assertIn(G["PROFILE"],entry)

    def test_wrong_sibling(self):
        with self.assertRaises(ValueError):
            G["compose"](combined,combined)
        with self.assertRaises(ValueError):
            G["compose"](warm,warm)


if __name__=="__main__":
    unittest.main()
