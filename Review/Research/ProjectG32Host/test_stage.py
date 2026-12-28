"""Offline CPU checks. Generate both variants entirely in memory."""
import argparse
import json
from pathlib import Path
import re
import runpy
import unittest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "stage.py"))
PINS = {
    64: "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
    32: "8049fe44e282cd66c3397bf4b8007dbec3a8324e3c287dd1b847bcd2ba6e9332",
}


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = api["stock"]()
        cls.files, cls.plans, cls.commands = {}, {}, {}
        for group in PINS:
            files, raw = api["render"](group, METAL if group == 32 else None)
            cls.files[group] = files
            cls.plans[group] = json.loads(raw)
            cls.commands[group] = files[api["COMMAND"]].decode()
            if api["digest"](raw) != PINS[group]:
                raise ValueError("Changed study registration")

    def test_exact_control(self):
        self.assertEqual(len(self.stock), 11)
        for name, original in self.stock.items():
            if name != api["COMMAND"]:
                self.assertEqual(self.files[64][name], original)
        for group in PINS:
            self.assertEqual(self.plans[group]["output"], api["hashes"](self.files[group]))
            self.assertEqual(self.plans[group]["input"], api["hashes"](self.stock))
            self.assertEqual(self.plans[group]["source"], api["REV"])

    def test_exact_candidate_delta(self):
        before, after = self.files[64], self.files[32]
        self.assertEqual(before.keys(), after.keys())
        self.assertEqual({k for k in before if before[k] != after[k]},
                         set(api["NATIVE32"]) | {api["PROMPT"], api["COMMAND"]})
        self.assertEqual(self.commands[32], self.commands[64].replace("let groupSize = 64", "let groupSize = 32"))
        original = before[api["PROMPT"]]
        self.assertEqual(after[api["PROMPT"]],
                         original.replace(b"QuantizedKVCache(groupSize: 64", b"QuantizedKVCache(groupSize: 32")
                         .replace(b"(2, .bfloat16), (2, .bfloat16)", b"(4, .bfloat16), (4, .bfloat16)"))
        self.assertIn(b"linear.groupSize == 64", after[api["PROMPT"]])
        self.assertIn(b"groupSize: packed.groupSize", after[api["PROMPT"]])

    def test_padded_layout(self):
        # Original allocator keeps 1,024 extra rows, rounded up to 512.
        sizes = {8192: (9728, 448266240, 498073600), 32704: (33792, 1557135360, 1730150400)}
        for n, (pitch, control, candidate) in sizes.items():
            self.assertEqual(pitch, (n + 64 + 1024 + 511) // 512 * 512)
            for g, expected in ((64, control), (32, candidate)):
                self.assertEqual(self.plans[g]["kv_group_size"], g)
                plane_bytes = [pitch * 8 * size for size in (64, 256 // g, 256 // g)]
                self.assertTrue(all(size % 16384 == 0 for size in plane_bytes))
                self.assertEqual(40 * 2 * sum(plane_bytes), expected)
                self.assertEqual(self.plans[g]["row_bytes"] * pitch, expected)
                # Every nibble and coefficient belongs to the same (head, row).
                for h in range(8):
                    for t in (0, n - 1, n, n + 62, pitch - 1):
                        index = h * pitch + t
                        for d in range(128):
                            subgroup, within = divmod(d, g)
                            scale = (index * (128 // g) + subgroup)
                            packed_byte = scale * (g // 2) + within // 2
                            self.assertEqual(packed_byte, 64 * index + d // 2)
                            self.assertEqual(scale, (index * 128 + d) // g)
                            self.assertLess(packed_byte, plane_bytes[0])
                            self.assertLess(2 * scale + 1, plane_bytes[1])

    def test_failure_on_drift(self):
        for name, data in self.stock.items():
            modified = {**self.stock, name: data + b"\n"}
            with self.assertRaises(ValueError):
                api["require_pins"](modified, api["STOCK"])
        with self.assertRaises(ValueError):
            api["require_pins"]({**self.stock, "../unknown": b""}, api["STOCK"])
        with self.assertRaises(ValueError):
            api["cache32"](self.files[32][api["PROMPT"]])
        with self.assertRaisesRegex(ValueError, "Unregistered Metal"):
            api["render"](32, HERE / "stage.py")

    def test_mode_guards(self):
        for group, path in ((16, None), (32, None), (64, METAL), (True, None), ("32", METAL)):
            with self.assertRaises(ValueError):
                api["render"](group, path)
        with self.assertRaisesRegex(ValueError, "under .build"):
            api["stage"](64, HERE)

    def test_prompt_and_request_guards(self):
        # Source assertions complement the device runner's live request audit.
        for command in self.commands.values():
            for flag in ("OS_CORE_QUEUE", "OS_LOCAL_M5_QUEUE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                self.assertIn(f'env["{flag}"] == "1"', command)
            self.assertIn('args.count == 7, args[1] == "probe"', command)
            self.assertIn('Array(args.dropFirst(3)) == ["--kv-bits", "4", "--max-tokens", "64"]', command)
            self.assertIn("fixed: true, independent: false", command)
            self.assertIn("result.ids.count == limit, result.reused == 0", command)
            for snippet in ("prompts[sha256(data)]", "sha256(local) == pin"):
                self.assertLess(command.index(snippet), command.index("try await Oscilla("))
            allowed = dict(re.findall(r'"([0-9a-f]{64})": (\d+),', command))
            self.assertEqual(len(allowed), 9)
            self.assertEqual(allowed, {v:k.split("/")[0] for k, v in api["PROMPTS"].items()})
            self.assertEqual(len(api["MODEL"]), 10)
            for name, pin in api["MODEL"].items():
                if not name.endswith(".safetensors"):
                    self.assertIn(f'"{name}": "{pin}"', command)

    def test_output_schema(self):
        stock = self.stock[api["COMMAND"]].decode().split("let memory = ")[1].split("var output =")[0]
        keys = lambda text: re.findall(r'"([a-z_]+)": ', text)
        self.assertEqual(len(keys(stock)), 19)
        for command in self.commands.values():
            output = command.split("let memory = ")[1].split("let output =")[0]
            self.assertCountEqual(keys(output), keys(stock) + ["kv_group_size"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--metal", type=Path, required=True)
    METAL = cli.parse_args().metal
    unittest.main(argv=["test_stage"])
