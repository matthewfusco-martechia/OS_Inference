"""CPU-only. Synthetic Metal intervals on three sealed historical host rows."""
from pathlib import Path
import json
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE/"follow.py"))
T, F, S, pack = (D[k] for k in ["T","F","S","compact"])
DATA = S.ROOT/"docs/prefill/project-cycle2/evidence/follow16-01/data/rows.jsonl"


def fixture():
    if S.digest(DATA) != "6aa8a9ea376b68d7bec417651f69c044cf74dde1af83fc4b5b44803ac407768f":
        raise ValueError("wrong host calibration rows")
    _, ref, host = F.archives()
    frozen = D["plan"](dict(exe="a"*64, objects="b"*64, count=217), host)
    pin = T.sha(pack(frozen)+b"\n")
    rows = list(map(json.loads, DATA.read_bytes().splitlines()))
    for i, r in enumerate(rows):
        r.update(pin=pin, binary=frozen["base"]["binaries"][r["arm"]], trace=None)
        if i == 1:
            continue
        r["trace"] = {
            "calibration_ns":[15, 50], "stop_ns":900_000_000,
            "between_ns":r["result"]["phase"]["elapsed_ns"]["native_return"]+1_000_000,
            "requests":[[0]*7,[1,0,0,0,30,40,10],[1,1,1,10,0,40,0]],
            "calls":[[1,3,4,30_000,31_000],[2,1,3,10_000_000,510_000_000 if not i else 20_000_000],
                     [2,5,0,11_000_000,16_000_000],[2,2,1,6_000_000,7_000_000],
                     [2,3,1,7_000_000,8_000_000]],
            "commands":[[1,4,9_000_000,15_000_000,65_000_000,80_000_000],
                        [1,1,10_000_000,50_000_000,95_000_000,110_000_000]]}
    return rows, frozen, pin, ref


class Follow(unittest.TestCase):
    def test_overlap(self):
        summary = D["review"](*fixture())
        first = summary["first"]
        self.assertEqual(first["creation_union_ns"], 502_000_000)
        self.assertEqual(first["gpu_observed_union_ns"], 80_000_000)
        self.assertEqual(first["creation_outside_gpu_ns"], 422_000_000)
        self.assertEqual(first["prediction_call_ns"]["driver_source"], 5_000_000)
        self.assertEqual(summary["uncovered_difference_ns"], 415_000_000)
        self.assertTrue(summary["threshold_crossed"])
        self.assertFalse(summary["promotion"])
        self.assertEqual([round(x["visible_ms"],3) for x in summary["observations"]],
                         [665.871,202.251,199.036])

    def test_unavailable_clock(self):
        for test in ([1,3,9_000_000,0,0,80_000_000],[0]*6,[1,1,7_000_000,4,7,12_000_000]):
            rows, *args = fixture()
            rows[0]["trace"]["commands"][0] = test
            result = D["review"](rows,*args)
            self.assertIsNone(result["first"]["creation_outside_gpu_ns"])
            self.assertIsNone(result["threshold_crossed"])
            self.assertFalse(result["first"]["visible_under_300ms"])

    def test_no_dispatch_proof(self):
        rows, *args = fixture()
        rows[0]["trace"]["requests"][2][3] = 0
        item = D["review"](rows, *args)
        self.assertFalse(item["first"]["expected_families"])
        self.assertIsNone(item["threshold_crossed"])

    def test_rejections(self):
        for path, value in [
            ((0,"trace","calls",1,0), 3), ((0,"trace","calls",1,4), 1),
            ((0,"trace","calls",2,4), 700_000_000), ((0,"trace","commands",0,0), -1),
            ((2,"trace","between_ns"), 100), ((2,"trace","stop_ns"), 100),
            ((0,"trace","requests",2,1), 0), ((2,"trace","calls",2,2), True),
            ((1,"trace"), {}), ((0,"binary"), S.STOCK_PIN), ((1,"index"), True),
            ((0,"trace","calibration_ns",0), 2_000_000),
            ((1,"result","warm","token_ids"), [2]), ((2,"result","warm","reused_tokens"), 0),
            ((0,"end","power"), "Battery Power"), ((1,"end","swapouts_pages"), 5),
            ((2,"end","unix_ns"), 0), ((1,"result","warm","first_text_s"), 0)]:
            rows, *args = fixture()
            slot = rows
            for part in path[:-1]:
                slot = slot[part]
            slot[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                D["review"](rows, *args)

    def test_strict_threshold(self):
        rows, *args = fixture()
        for i, verdict in [(0, False), (1, True)]:
            # First minus last exposed host times. Equal to 300 ms cannot pass.
            rows[0]["trace"]["calls"][1][4] = 95_000_000 + D["ALIGNED"] - D["TARGET"] + i
            result = D["review"](rows, *args)
            self.assertIs(result["threshold_crossed"], verdict)

    def test_seal(self):
        rows, plan, pin, _ = fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            folder = Path(directory)
            (folder/"plan.json").write_bytes(pack(plan)+b"\n")
            raw = b"".join(pack(r)+b"\n" for r in rows)
            evidence = T.sha(raw)
            (folder/"rows.jsonl").write_bytes(raw)
            (folder/"seal.sha256").write_text(evidence+"\n")
            self.assertEqual(D["replay"](folder,pin,evidence)["evidence_sha256"],evidence)
            with self.assertRaises(ValueError): D["replay"](folder,"a"*64,evidence)
            with self.assertRaises(ValueError): D["replay"](folder,pin,"b"*64)
            (folder/"rows.jsonl").write_bytes(raw+b"\n")
            with self.assertRaises(ValueError): D["replay"](folder,pin,evidence)

    def swift_fixture(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        folder=Path(t.name).resolve()/"new slot"
        root=folder/"build"/T.SWIFTBUILD
        root.mkdir(parents=True)
        def touch(path):
            path.write_bytes(b"unit")
            return path
        device="device-"+"a"*32
        units=[touch(root/(stem+".o")) for stem in [device,*(f"other{i}" for i in range(99))]]
        for f in units:
            touch(f.with_suffix(".d"))
        source=str(folder/"package"/T.DEVICE).replace(" ","\\ ")
        units[0].with_suffix(".d").write_text("dependencies: \\\n  "+source+" \\\n  other.h\n")
        (root/"Cmlx.LinkFileList").write_text("".join(str(p)+"\n" for p in reversed(units)))
        return folder,root,units

    def test_swiftbuild_release(self):
        folder,root,units=self.swift_fixture()
        files,digest=T.objects(folder)
        self.assertEqual(files,sorted(units))
        units[2].write_bytes(b"changed")
        self.assertNotEqual(digest,T.objects(folder)[1])
        (folder/"build"/"a"/"release"/"Cmlx.build").mkdir(parents=True)
        with self.assertRaises(ValueError):
            T.objects(folder)

    def test_swiftbuild_link_identity(self):
        folder,root,units=self.swift_fixture()
        names=[str(f) for f in units]
        for bad in (names[:-1],names[:99]+[names[0]],names+["extra"],["outside"]+names[1:]):
            (root/"Cmlx.LinkFileList").write_text("\n".join(bad)+"\n")
            with self.assertRaises(ValueError):
                T.objects(folder)

    def test_swiftbuild_translation_unit(self):
        folder,root,units=self.swift_fixture()
        metal,other=[u.with_suffix(".d") for u in units[:2]]
        other.write_bytes(metal.read_bytes())
        with self.assertRaises(ValueError):
            T.objects(folder)
        other.write_bytes(b"other")
        metal.write_bytes(b"device.cpp")
        with self.assertRaises(ValueError):
            T.objects(folder)

    def test_swiftbuild_reject_alias(self):
        folder,root,units=self.swift_fixture()
        units[1].rename(root/"other.bin")
        units[1].symlink_to(root/"other.bin")
        with self.assertRaises(ValueError):
            T.objects(folder)

    def test_generated_only(self):
        if not (S.DEP/"mlx-swift/Package.swift").exists():
            self.skipTest("pinned public checkout optional for offline replay")
        self.assertTrue(T.dry()["source_match"])
        data = T.public_sources()
        text = data[T.DEVICE].decode()
        trial = T.overlay(text).decode()
        for key in ["buffer_->commit();","->addCompletedHandler(","waitUntilCompleted(",
                    "device_->newLibrary(","newComputePipelineState(","->newFunction("]:
            self.assertEqual(trial.count(key), text.count(key))
        self.assertIn("osc_follow::completed(osc_row, cbuf);", trial)
        with self.assertRaises(ValueError): T.overlay(text.replace("buffer_->commit();",""))
        package = T.package(data["Package.swift"].decode())
        self.assertNotIn(b".package(", package)
        self.assertIn(b"targets: [cmlx]",package)
        self.assertIn(b"mlx/mlx/backend/metal/nojit_kernels.cpp", package)


if __name__ == "__main__":
    unittest.main()
