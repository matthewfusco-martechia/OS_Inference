"""Offline only. Reconstruct both stages in memory without building or running them."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import runpy
import subprocess
import unittest

s = runpy.run_path(str(Path(__file__).with_name("stage.py")))
PINS = {"g64": "553e79b2b975579cdbbec596a5957292910d0733ffbff9a7fca17c4d6c954024",
        "k32": "9c55e2dd7129c628973b0236fa9281e5bcbb969107b5ca23b4cd989fdcd688c5"}
NATIVE = {"g64": "adac14af6fc9ad76fe87005afa825884caf771bba13b32af22627fe1b33eb5ab",
          "k32": "f8fbba16771d4804fc3d22fd9c6b7f5b1ec1cd562551ce981c85ac2135919e31"}
digest, section = s["digest"], s["section"]


class NativeWidths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host, old, _, stock, _ = s["inputs"](PBENCH)
        cls.kit, cls.cli, cls.prompt = host["KIT"], host["COMMAND"], host["PROMPT"]
        cls.originals = {"g64": stock, "k32": old}
        cls.stages = {profile: s["render"](profile, PBENCH) for profile in PINS}

    def test_pins_and_arithmetic(self):
        for profile, (files, raw) in self.stages.items():
            self.assertEqual(digest(raw), PINS[profile])
            plan = json.loads(raw)
            self.assertEqual(plan["profile"], "native-" + profile)
            self.assertEqual(plan["fast_parent"], s["FAST"])
            self.assertEqual(plan["parent_stage"], s["DECODERS"][profile])
            self.assertEqual(plan["seen_plan"], s["SEEN"])
            self.assertEqual(plan["audit_format"], "disabled")
            self.assertEqual(plan["m5_parent"], s["fast"]["M5"])
            self.assertEqual(plan["weight_group_size"], 64)
            self.assertEqual(plan["kv_bits"], 4)
            self.assertEqual(plan["output"], {k: digest(v) for k, v in files.items()})
            native = {k: v for k, v in plan["output"].items() if k.startswith("Sources/")}
            encoded = (json.dumps(native, sort_keys=True, separators=(",", ":")) + "\n").encode()
            self.assertEqual(digest(encoded), NATIVE[profile])
            for name in native:
                self.assertEqual(files[name], self.originals[profile][name])

    def test_only_width_differences(self):
        a, b = [self.stages[p][0] for p in ("g64", "k32")]
        self.assertEqual(a.keys(), b.keys())
        self.assertEqual({k for k in a if a[k] != b[k]}, {
            "Sources/OscillaEngine/Engine.cpp", "Sources/OscillaEngine/Metal/MetalBackend.mm",
            "Sources/OscillaEngine/Metal/LongContext.hpp", self.prompt, self.cli,
            self.kit + "M5AttentionNext.swift", self.kit + "NativeWidth.swift"})
        old = self.originals["k32"]
        for name in s["fast"]["PASSTHROUGH"]:
            self.assertEqual(a[self.kit + name], old[self.kit + name])
        self.assertEqual(b[self.kit + "M5AttentionNext.swift"], old[self.kit + "M5AttentionNext.swift"])
        route = self.kit + "M5Unified.swift"
        self.assertEqual(a[route], old[route].replace(b"guard FastK32.native,", b"guard NativeWidth.authorized,"))
        self.assertEqual(a["build.sh"], old["build.sh"].replace(
            b'"$kit/ActiveKV.swift" "$kit/FastAudit.swift" "$kit/FastK32.swift"', b'"$kit/NativeWidth.swift"'))
        subprocess.run(["bash", "-n"], check=True, input=a["build.sh"])

    def test_cli(self):
        for profile, (files, raw) in self.stages.items():
            plan = json.loads(raw)
            prompts = plan["prompts"]
            self.assertEqual(set(prompts), {"32704/" + case for case in (
                "baseline", "agent_a", "agent_b", "chat", "archive_dictionary", "archive_logbook",
                "held_out_dictionary", "held_out_logbook")})
            cli = files[self.cli].decode()
            self.assertEqual(set(re.findall(r'"([a-f0-9]{64})": 32704,', cli)), set(prompts.values()))
            self.assertNotIn('": 8192,', cli)
            self.assertEqual(cli.count("try runTurn { ids }"), 1)
            self.assertIn('Array(args.dropFirst(3)) == ["--kv-bits", "4", "--max-tokens", "64"]', cli)
            for gate in ('prompts[sha256(data)]', 'try NativeWidth.validate()', 'env["OS_CORE_QUEUE"] == "1"',
                         'env["OS_LOCAL_M5_QUEUE"] == "1"', 'ids.count == length'):
                self.assertLess(cli.index(gate), cli.index("let session = try await Oscilla("))
            self.assertIn("try session.nativeWidth.emit(promptSHA: sha256(data))", cli)
            schema = '64' if profile == "g64" else '["key": 32, "value": 64]'
            self.assertIn("static let groupSize = " + schema, cli)
            self.assertEqual(plan["kv_group_size"], 64 if profile == "g64" else {"key": 32, "value": 64})
            timed = section(cli, "        func runTurn(", "        let output = try runTurn")
            self.assertIn(timed, self.originals[profile][self.cli].decode())

    def test_strict_one_turn(self):
        for profile, (files, _) in self.stages.items():
            for module in ("ActiveKV", "FastAudit", "FastK32"):
                self.assertNotIn(self.kit + module + ".swift", files)
                self.assertNotIn(module.encode(), files["build.sh"])
            src = files[self.prompt].decode()
            self.assertNotIn("FastAudit", src)
            # Retain parameter preparation during model loading. Reject the
            # alternate model.prepare(input, cache: ...) prompt route.
            self.assertEqual([line.strip() for line in src.splitlines() if "model.prepare(" in line],
                             ["try model.prepare()"])
            self.assertNotIn("priorChunks = (", src)
            self.assertNotIn("updateQuantized(", src)
            for gate in ("cache.isEmpty, capacity == 0, priorChunks == nil, !independent",
                         "osc_reusable(native, prompt, prompt.count) == 0",
                         "let reused = 0", "total == 32703, limit == 64, capacity == 33792",
                         "guard let tail = try unified.prepare(", "try nativeWidth.check(promptCache, unified)",
                         "osc_reusable(handle.value, ids, ids.count) == 32767",
                         "let ok = withExtendedLifetime((tensors, sink))"):
                self.assertIn(gate, src)
            self.assertLess(src.index("try nativeWidth.check"), src.index("osc_generate(native,"))
            session = files[self.kit + "Oscilla.swift"].decode()
            self.assertIn("fixed, !independent, generated.count == 64, reader.confirmsCursor", session)
            self.assertNotIn("history = prompt", session)
            marker = files[self.kit + "NativeWidth.swift"].decode()
            for value in (f'profile = "{profile}"', 'env["OS_NATIVE_WIDTH"] == profile',
                          'env["OS_NATIVE_WIDTH_AUDIT"] == nil', 'env["OS_FAST_K32"] == nil',
                          'env["OS_FAST_K32_AUDIT"] == nil', 'env["OS_M5_UNIFIED"] == nil',
                          '"M5_WIDTHS "', '"audit": false, "active_kv": NSNull()', '"arm": "native"',
                          'summary == .full', 'caches.count == 40', '$0.appends == 17 && $0.offset == 32704',
                          'projections: 3120, tails: 195, histories: 585, historyTails: 39, fused: 624',
                          'appends == 680', f"let kg = {64 if profile == 'g64' else 32}"):
                self.assertIn(value, marker)
            self.assertNotIn("@PROFILE@", marker)
            self.assertNotIn("@KG@", marker)

    def test_cache_pitch_and_writer(self):
        for profile, (files, raw) in self.stages.items():
            kg = 64 if profile == "g64" else 32
            width = "2" if kg == 64 else "(i < 3 ? 4 : 2)"
            src = files[self.prompt].decode()
            self.assertIn(f"rows, codes ? 16 : {width}", src)
            self.assertIn("return row + row" if kg == 64 else "return narrow + row", src)
            self.assertIn("write(keys, 0, " + str(kg) + ")", src)
            self.assertIn("write(values, 3, 64)", src)
            self.assertIn(f"attentionInput(k, keys, {kg}), attentionInput(v, values, 64)", src)
            self.assertIn("guard offset == 0, packed.offset == 0", src)
            self.assertIn("let part = quantized(x, groupSize: width, bits: 4)", src)
            self.assertIn("dense[.ellipsis, start ..< offset, 0...] = current", src)
            self.assertIn("appends < 17 && start == min(appends * 2044, 32703)", src)
            self.assertEqual([min(i * 2044, 32703) for i in range(17)],
                             [sum(([2044]*15 + [2043, 1])[:i]) for i in range(17)])
            row = 40*8*sum((64, 256//kg, 256//kg, 64, 4, 4))
            self.assertEqual(json.loads(raw)["row_bytes"], row)
            self.assertEqual(33792 * row, 1557135360 if kg == 64 else 1643642880)

    def test_history_index(self):
        # Verify both ends of each 16-channel segment on each side of each
        # real seam against scalar affine group addressing at the true pitch.
        pitch = 33792
        rows = {j for x in range(16) for j in (x*2044 - 1, x*2044) if j >= 0}
        rows.update([32702, 32703])
        for profile, (files, _) in self.stages.items():
            bridge = files[self.kit + "M5AttentionNext.swift"].decode()
            size = "2" if profile == "g64" else "(i < 3 ? 4 : 2)"
            self.assertIn(f"capacity, codes ? 16 : {size}", bridge)
            self.assertIn("s = scales[src >> shift], b = biases[src >> shift]", bridge)
            self.assertIn("row < past", bridge)
            self.assertIn("const uint src = ((head * capacity + row) * 8u + segment) * 2u;", bridge)
            self.assertIn("guard capacity == 33792", bridge)
            self.assertIn("return resident([q, dense[0], dense[1], MLXArray([scale])]", bridge)
            for role in ("K", "V"):
                width = 32 if profile == "k32" and role == "K" else 64
                shift = int(re.search("dense" + role + r", x, row, past, capacity, (\d)u", bridge)[1])
                for r in rows:
                    for lane in range(64):
                        head, segment = divmod(lane, 8)
                        word = ((head * pitch + r) * 8 + segment) * 2
                        for d in (segment * 16, segment * 16 + 15):
                            scalar = ((head * pitch + r) * 128 + d) // width
                            self.assertEqual(word >> shift, scalar)
                            self.assertLess(scalar, 8 * pitch * 128 // width)

    def test_tamper(self):
        with self.assertRaises(ValueError):
            s["render"]("auto", PBENCH)
        with self.assertRaises(ValueError):
            s["load"](Path(__file__).resolve(), "a"*64)
        original = self.originals["k32"]
        with self.assertRaises(ValueError):
            s["attention"](original[self.kit + "M5AttentionNext.swift"].decode().replace(
                "denseK, x, row, past, capacity, 2u", "denseK, x, row, past, capacity, 3u"))
        for token in ("write(keys, 0, 32)", "FastAudit.begin", "let fastK32 = FastK32()",
                      "guard kvBits == 4 else { return row + row }"):
            with self.assertRaises(ValueError):
                s["reader"](original[self.prompt].decode().replace(token, ""), "g64")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pbench", type=Path, required=True)
    PBENCH = parser.parse_args().pbench
    unittest.main(argv=["test_stage.py"])
