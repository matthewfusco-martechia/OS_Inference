"""Portable unit tests. Only an optional published Receiver package is external."""
import argparse
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "check.py"))
E, D, reject, review, source = (C[n] for n in ("encode", "digest", "Reject", "review", "source_check"))
EXTERNAL = None
BIN = "a"*64


def write(path, data):
    raw = E(data)
    path.write_bytes(raw)
    return D(raw)


def ref(study, plan):
    return dict(pin=study[1], stamp=study[2], binary=plan.get("binary_sha256", plan.get("binary")),
                stage=plan.get("stage"))


class Offline(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=HERE)
        self.addCleanup(scratch.cleanup)
        self.d = Path(scratch.name)
        self.s, shared, _ = C["published"]("shared")
        self.g, g64, _ = C["published"]("g64")
        self.shared = ref(self.s, shared)
        self.g64 = ref(self.g, g64)
        self.rx = self.d / "receiver"
        data = self.rx / "data"
        data.mkdir(parents=True)
        # This small synthetic anchor cannot pass the original tokenizer verifier.
        p = dict(shared, parent=self.shared, binary_sha256="b"*64, stage="c"*64)
        inventory = {"plan.json": write(data / "plan.json", p), "04.json": write(data / "04.json", {})}
        pin, stamp = inventory["plan.json"], D(E(inventory))
        self.receiver = ref((data, pin, stamp), p)
        r = dict(pin=pin, stamp=stamp, complete=True, contract_verified=True, controls_verified=True,
                 receiver_a_verified=True, failures=[], verified=5, matched_predictions=126,
                 matched_active_caches=6, cancelled_prefix_ids=8)
        idx = dict(files=inventory, study=dict(pin=pin, evidence=stamp, stopped=False),
                   summary_sha256=write(self.rx / "summary.json", {}),
                   report_sha256=write(self.rx / "verified.json", r))
        new = write(self.rx / "index.json", idx)
        self.addCleanup(self.patch_index(new).stop)

    def patch_index(self, pin):
        p = patch.dict(C["INDEX"], receiver=("receiver", pin))
        p.start()
        return p

    def contract(self, root, binary=BIN):
        root.mkdir()
        p = dict(binary=binary, stage=C["STAGES"]["warm"][2], profile="contract",
                 control=None, parent=self.shared, receiver=self.receiver, g64=self.g64)
        pin = write(root / "plan.json", p)
        records = {"00.json": write(root / "00.json", {})}
        h = write(root / "verified.json", {})
        stamp = write(root / "registry.json", dict(pin=pin, report_sha256=h, files=records))
        return root, pin, stamp

    def test_pins_only_cannot_authorize(self):
        for kind in ("late", "packed", "warm-control"):
            r = review(kind, receiver=self.rx)
            self.assertEqual(r["status"], "pins_only")
            for field in ("can_launch", "parents_replayed", "parent_eligibility_verified",
                          "result_replayed", "timing_eligible", "release_qualified"):
                self.assertIs(r[field], False)

    def test_changed_inner_record_cannot_reseal(self):
        write(self.rx / "data/04.json", {"extra": 1})
        with self.assertRaisesRegex(reject, "unsealed_parent"):
            review("late", receiver=self.rx)
        idx = json.loads((self.rx / "index.json").read_bytes())
        idx["files"]["04.json"] = D((self.rx / "data/04.json").read_bytes())
        idx["study"]["evidence"] = D(E(idx["files"]))
        write(self.rx / "index.json", idx)
        with self.assertRaisesRegex(reject, "digest_mismatch"):
            review("late", receiver=self.rx)

    def test_extra_record_and_missing_report(self):
        extra = self.rx / "data/05.started"
        extra.touch()
        with self.assertRaisesRegex(reject, "unexpected_inventory"):
            review("packed", receiver=self.rx)
        extra.unlink()
        (self.rx / "verified.json").unlink()
        with self.assertRaises(FileNotFoundError):
            review("packed", receiver=self.rx)

    def test_relinked_receiver(self):
        plan = self.rx / "data/plan.json"
        obj = json.loads(plan.read_bytes())
        obj["parent"]["pin"] = "e"*64
        idx = json.loads((self.rx / "index.json").read_bytes())
        idx["study"]["pin"] = idx["files"]["plan.json"] = write(plan, obj)
        idx["study"]["evidence"] = D(E(idx["files"]))
        self.addCleanup(self.patch_index(write(self.rx / "index.json", idx)).stop)
        with self.assertRaisesRegex(reject, "receiver_ancestry"):
            review("packed", receiver=self.rx)

    def test_wrong_fast_and_warm_links(self):
        names = ("shared", "receiver", "fast", "screen", "smoke", "g64")
        packages = {n: C["published"](n, self.rx) for n in names}
        links, plans, reports = [{k: v[i] for k, v in packages.items()} for i in range(3)]
        plans["fast"]["screen"]["plan"] = self.s[1]
        with self.assertRaisesRegex(reject, "fast_ancestry"):
            C["lineage"]("packed", links, plans, reports)
        reports["g64"]["summary"]["eligible"] = False
        with self.assertRaisesRegex(reject, "wrong_warm_control"):
            C["lineage"]("warm", links, plans, reports)

    def test_identity_and_symlinks(self):
        symlink = self.d / "alias"
        symlink.symlink_to(self.rx, target_is_directory=True)
        for bad in (symlink, Path(".")):
            with self.assertRaisesRegex(reject, "physical_path_required"):
                review("late", receiver=bad)
        with self.assertRaisesRegex(reject, "reused_binary"):
            review("late", receiver=self.rx, candidate=self.receiver["binary"])
        with self.assertRaisesRegex(reject, "digest_mismatch"):
            review("late", receiver=self.rx, tokenizer=self.rx / "index.json")

    def test_warm_control_required_same_binary(self):
        control = self.contract(self.d / "control")
        r = review("warm-screen", receiver=self.rx, control=control, candidate=BIN)
        self.assertEqual(r["status"], "pins_only")
        self.assertEqual(r["parents"]["control"]["evidence"], control[2])
        for other in (None, "d"*64):
            with self.assertRaises(reject):
                review("warm-screen", receiver=self.rx, control=control, candidate=other)
        with self.assertRaisesRegex(reject, "control_scope"):
            review("warm-screen", receiver=self.rx)
        with self.assertRaisesRegex(reject, "control_scope"):
            review("warm-control", receiver=self.rx, control=control)
        (control[0] / "00.json").write_bytes(b"{}")
        with self.assertRaisesRegex(reject, "warm_seal"):
            review("warm-screen", receiver=self.rx, control=control, candidate=BIN)

    def test_warm_screen_binds_original_contract(self):
        c = self.contract(self.d / "control")
        links = {"shared": self.s, "receiver": (self.rx / "data", self.receiver["pin"], self.receiver["stamp"]),
                 "g64": self.g, "control": c}
        plans = {k: json.loads((v[0] / "plan.json").read_bytes()) for k, v in links.items()}
        p = dict(plans["control"], profile="screen", control=ref(c, plans["control"]))
        C["linked"](p, "warm-screen", links, plans, BIN)
        for field in ("stamp", "pin", "stage", "binary"):
            changed = dict(p, control=dict(p["control"], **{field: "a1"*32}))
            with self.assertRaisesRegex(reject, "foreign_parent"):
                C["linked"](changed, "warm-screen", links, plans, BIN)
        with self.assertRaisesRegex(reject, "binary_lineage"):
            C["linked"](dict(p, binary="e"*64), "warm-screen", links, plans, "e"*64)

    def test_protected_replay_boundary(self):
        with self.assertRaisesRegex(reject, "tokenizer_required"):
            review("late", receiver=self.rx, receipt=(self.d, "b"*64, "a"*64))
        row = self.d / "late"
        row.mkdir()
        pin = write(row / "plan.json", {"stage": C["STAGES"]["late"][2]})
        (row / "00.stderr").touch()
        with self.assertRaisesRegex(reject, "attempt_seal"):
            C["sealed"]((row, pin, "a"*64), "late")

    def test_original_parent_checks_must_return(self):
        # Exercise dispatch into reviewed verification functions without a real tokenizer.
        toy = self.d / "tokenizer"
        toy.write_bytes(b"toy fixture")
        ctrl = self.contract(self.d / "ctrl")
        for kind in C["COUNTS"]:
            m = Mock()
            lib = dict(S={"context": m.context}, parents=m.parents,
                       registration=m.registration, prepare=m.prepare)
            options = dict(receiver=self.rx, tokenizer=toy, candidate=BIN,
                           control=ctrl if kind == "warm-screen" else None)
            with patch.dict(review.__globals__, TOKENIZER=D(toy.read_bytes()), module=lambda key: lib):
                report = review(kind, **options)
                self.assertTrue(report["parents_replayed"])
                self.assertFalse(report["can_launch"] or report["result_replayed"])
                expected = m.prepare if kind.startswith("warm") else m.parents
                expected.assert_called_once()
                if kind == "packed":
                    self.assertEqual(expected.call_args.args[1], toy)
                    self.assertEqual(expected.call_args.args[2][1], C["published"]("screen")[0][1])
                if kind == "warm-screen":
                    m.prepare.return_value.plan.assert_called_once_with(BIN, 32704, "screen")
                expected.side_effect = ValueError("old replay veto")
                with self.assertRaisesRegex(ValueError, "old replay veto"):
                    review(kind, **options)

    def test_replay_forwards_both_warm_seals_and_rejects_binary_drift(self):
        control = self.contract(self.d / "contract")
        root = self.d / "screen"
        root.mkdir()
        p = json.loads((control[0] / "plan.json").read_bytes())
        p.update(profile="screen", control=ref(control, p))
        pin = write(root / "plan.json", p)
        hashes = {f"{i:02}.json": write(root / f"{i:02}.json", {}) for i in range(16)}
        summary = dict(complete=True, release_qualified=False, paired_p95_established=False, screen_pass=False)
        r = dict(summary=summary, runs=[{}]*16)
        report = write(root / "verified.json", r)
        stamp = write(root / "registry.json", dict(pin=pin, report_sha256=report, files=hashes))
        replay = Mock(return_value=r)
        toy = self.d / "tokenizer"
        toy.write_bytes(b"toy")
        opts = dict(receiver=self.rx, tokenizer=toy, control=control, receipt=(root, pin, stamp))
        with patch.dict(review.__globals__, TOKENIZER=D(toy.read_bytes()), module=lambda key: {"replay": replay}):
            result = review("warm-screen", **opts)
            self.assertEqual(result["status"], "service_window_missed")
            self.assertTrue(result["result_replayed"])
            self.assertFalse(result["timing_eligible"] or result["can_launch"])
            args = replay.call_args.args
            self.assertEqual(args[:5], (root, pin, stamp, toy, self.s))
            self.assertEqual(args[-1], control)
            with self.assertRaisesRegex(reject, "candidate_mismatch"):
                review("warm-screen", candidate="d"*64, **opts)
            replay.assert_called_once()

    def test_failed_and_negative_screen_are_distinct(self):
        decision = C["decision"]
        self.assertEqual(decision("late", dict(failures=[{"index": 4}], complete=False)), "stopped")
        r = dict(failures=[], complete=True, verified=10, contract_verified=True,
                 controls_verified=True, receiver_a_verified=True, comparison=dict(
                     evaluated=True, misses=["peak"], followup_warranted=False))
        self.assertEqual(decision("packed", r), "performance_miss")
        r["comparison"]["followup_warranted"] = True
        with self.assertRaisesRegex(reject, "comparison_hold"):
            decision("packed", r)
        s = dict(complete=True, paired_p95_established=False, release_qualified=False, screen_pass=False)
        self.assertEqual(decision("warm-screen", {"summary": s}), "service_window_missed")

    def test_sources_are_explicit_and_pinned(self):
        for key, folder in C["STAGES"].items():
            C["module"](key, stage=True)
            m = C["module"](key)
            self.assertEqual(folder[2], m["V"]["STAGE"] if key == "packed" else m["STAGE"])
        for kind in ("packed", "warm-screen", "warm-control"):
            with self.assertRaisesRegex(reject, "source_roles"):
                source(kind, self.d)
        with self.assertRaisesRegex(reject, "source_roles"):
            source("late", self.d, warm=self.d)
        with self.assertRaisesRegex(ValueError, "inventory drift"):
            source("late", C["REVIEW"])

    def test_source_digest_and_generated_bytes(self):
        # Synthetic composition returns bytes, never an executable stager or subprocess.
        dummy = {"x.swift": b"example"}
        meta = {"files": {k:D(v) for k,v in dummy.items()}}
        generator = {"compose": Mock(return_value=(dummy, meta))}
        with patch.dict(source.__globals__, module=lambda *a, **kw: generator), \
                patch.dict(C["STAGES"], late=("stage", "a"*64, D(E(meta)))):
            result = source("late", C["REVIEW"])
            self.assertFalse(result["can_launch"])
            dummy["x.swift"] += b"!"
            with self.assertRaisesRegex(reject, "stage_mismatch"):
                source("late", C["REVIEW"])


class Publication(unittest.TestCase):
    def test_receiver(self):
        root = EXTERNAL or C["BANK"] / C["INDEX"]["receiver"][0]
        if not root.is_dir() and EXTERNAL is None:
            self.skipTest("Receiver publication absent; pass --receiver to check the exported package")
        for kind in ("late", "packed", "warm-control"):
            out = review(kind, receiver=root)
            self.assertEqual(out["parents"]["receiver"]["pin"],
                             "1fe8f65330b1f8f2f4bc1d2a87f9946a5300986527a1de703a42388956900cac")
            self.assertFalse(out["parents_replayed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--receiver", type=Path)
    EXTERNAL = parser.parse_args().receiver
    unittest.main(argv=["test_check.py"])
