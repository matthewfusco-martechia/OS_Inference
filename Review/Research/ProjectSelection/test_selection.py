"""Offline tests. No model, toolchain, hardware or network needed."""
import argparse
from decimal import Decimal as D
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"selection.py"))
M4, M5, report, lookup = (api[k] for k in ("M4","M5","report","lookup"))


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = report(repo)
        cls.rows = cls.result["archived_controls"]

    def test_published_result(self):
        raw = (json.dumps(self.result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
        self.assertEqual(raw,(HERE/"report.json").read_bytes())
        self.assertEqual(self.result["release_route"],"unmodified_reference")
        self.assertIs(self.result["eligible_for_release"],False)

    def test_targets_exact(self):
        limits = {
            M4: {"8192": ("50.2404622853","28.7088355916"),
                 "32704": ("267.86252338125","153.064299075")},
            M5: {"8192": ("6.33228080625","3.618446175"),
                 "32704": ("34.19398885","19.5394222")},
        }
        for host,pairs in limits.items():
            for size,values in pairs.items():
                waits = self.rows[host][size]["waits"]
                for k,expected in zip(("30","60"),values):
                    self.assertEqual(waits[k]["max_s"],expected)
                    self.assertEqual(D(waits[k]["gap_s"]),D(waits["current_s"])-D(expected))
                    self.assertIs(waits[k]["met"],False)
        for goal,limit in (("30",7),("60",4)):
            self.assertTrue(api["goals"](10,limit)[goal]["met"])
            self.assertFalse(api["goals"](10,D(limit)+D("0.0000000005"))[goal]["met"])

    def test_controls_never_dispatch(self):
        for device,names in [(M4,("daysyncsb","dayarchlb")),(M5,("m5extended","m5attnl"))]:
            for size,name in zip(("8192","32704"),names):
                profile = self.rows[device][size]["profile"]
                self.assertEqual(lookup(repo,profile),dict(release_route="unmodified_reference",
                                                          eligible_for_release=False,research_control=name))

    def test_unsupported(self):
        p = self.rows[M5]["32704"]["profile"]
        default = dict(release_route="unmodified_reference",eligible_for_release=False,research_control=None)
        for key in p:
            changed = dict(p)
            changed[key] = 0 if key=="grouped_prefill" else "unknown"
            self.assertEqual(lookup(repo,changed),default)
            changed.pop(key)
            self.assertEqual(lookup(repo,changed),default)
        for bad in [dict(p, device="Apple M5"),dict(p, ram_gib=24),dict(p,power="AC Power"),
                    dict(p,kv_bits=16),dict(p,kv_group=32),dict(p,greedy_ids=256),dict(p,tokens=32768),
                    dict(p,reused_tokens=False),dict(p,reused_tokens=1),dict(p,force=True),{},None,[]]:
            self.assertEqual(lookup(repo,bad),default)

    def test_documents_and_kernels(self):
        ac = self.result["m5_ac_documents"]
        short = ac["epilogue-8192"]
        self.assertEqual(short["matched"],"bridge")
        self.assertLess(D(short["vs_bridge"]["saved_pct"]),0)
        self.assertGreater(D(short["vs_current"]["saved_pct"]),0)
        self.assertEqual(short["vs_bridge"]["wins"],1)
        for trial in ac.values():
            self.assertEqual(trial["vs_current"]["wins"],1)
            self.assertEqual(trial["decision"],"retire")
            self.assertNotEqual(trial["waits"]["original_s"],self.rows[M5][str(trial["n"])]["waits"]["original_s"])
        micro = self.result["m5_synthetic_only_32704"]
        self.assertEqual(micro["layout-01"]["wins_of_120"],119)
        for name in ("lookahead-01","adjacent-01"):
            self.assertNotIn(name,ac)
            self.assertEqual(micro[name]["wins_of_120"],0)
            self.assertLess(D(micro[name]["saved_pct"]),0)

    def test_m4_pending(self):
        plan = self.result["m4_schedule"]
        self.assertEqual((plan["registered"],plan["audits"],plan["timings"],plan["observed_here"]),(24,8,16,0))
        self.assertIsNone(plan["waits"])
        low = self.rows[M4]["32704"]["comparisons"]["low_precision"]
        self.assertEqual(low["max_control_prelaunch_gpu_pct"],18)
        self.assertEqual(low["reverse_same_documents"]["wins"],2)
        self.assertNotEqual(self.rows[M4]["32704"]["waits"]["current_s"],
                            low["reverse_same_documents"]["control_s"])
        self.assertNotEqual(self.rows[M4]["32704"]["research_control"],low["build"])

    def test_corrupt_packet(self):
        # Copy only already validated, allowlisted compact JSON into a throwaway directory.
        p = self.rows[M5]["8192"]["profile"]
        registry = json.loads((HERE/"inputs.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in registry:
                dest = root/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((repo/name).read_bytes())
            self.assertEqual(report(root),self.result)
            for name in registry:
                path = root/name
                raw = path.read_bytes()
                fake = json.loads(raw)
                fake["eligible_for_release"] = True
                path.write_bytes(json.dumps(fake).encode())
                with self.assertRaises(ValueError):
                    report(root)
                self.assertIsNone(lookup(root,p)["research_control"])
                path.write_bytes(raw)
            path.unlink()
            self.assertIsNone(lookup(root,p)["research_control"])
            path.symlink_to((repo/name).resolve())
            self.assertIsNone(lookup(root,p)["research_control"])

    def test_semantic_checks(self):
        data,pins = api["inputs"](repo)
        data["scheduling/m4-plan"]["jobs"][-1] = "unregistered"
        with self.assertRaises(ValueError):
            api["pending"](data)
        data["low-precision/m4/verified"]["lengths"]["32704"]["audit"]["core_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            api["m4"](data,pins,32704)
        data[api["EV"]+"panels/verified"]["active_cache_and_fallback_match"] = False
        with self.assertRaises(ValueError):
            api["native"](data,pins,"panels",32704)
        data[api["EV"]+"adjacent-01/verified"]["by_shape"].pop()
        with self.assertRaises(ValueError):
            api["synthetic"](data,"adjacent-01","adjacent")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",required=True,type=Path)
    repo = cli.parse_args().repo
    unittest.main(argv=["test_selection.py"])
