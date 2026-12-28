"""In-memory source and layout tests. No compilation, model or device access."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "stage.py"))
PIN = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"


class Stage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host, cls.parent, cls.plan, cls.pins, cls.original = M["parents"](PBENCH)
        cls.files, cls.raw = M["render"](PBENCH)
        cls.info = json.loads(cls.raw)
        cls.reader = cls.files[cls.host["PROMPT"]].decode()

    def swift(self, name):
        return self.files[self.host["KIT"] + name + ".swift"].decode()

    def test_registration(self):
        self.assertEqual(sha256(self.raw).hexdigest(), PIN)
        self.assertEqual(self.info["output"], self.host["hashes"](self.files))
        self.assertEqual(self.info["m5_sources"], self.pins)
        self.assertEqual(self.info["parent_stage"], M["K32"])
        self.assertEqual(self.info["m5_parent"], M["M5"])
        self.assertEqual(self.info["kv_group_size"], {"key": 32, "value": 64})
        self.assertEqual(self.info["weight_group_size"], 64)
        self.assertEqual(self.info["row_bytes"], 48640)
        self.assertEqual(self.info["model"], self.plan["model"])
        for name in self.parent:
            if name.startswith("Sources/OscillaEngine/"):
                self.assertEqual(self.files[name], self.parent[name])
        for name in M["PASSTHROUGH"]:
            self.assertEqual(self.files[self.host["KIT"] + name], self.original[name])

    def test_build_inputs(self):
        script = self.files["build.sh"]
        subprocess.run(["bash", "-n"], input=script, check=True)
        # Exactly the parent's build script except for extra Swift files.
        names = sorted(name.removeprefix(self.host["KIT"]) for name in self.files
                       if name not in self.parent)
        extras = " ".join('"$kit/' + name + '"' for name in names).encode() + b" "
        self.assertEqual(script.replace(extras, b""), self.parent["build.sh"])
        self.assertNotIn("M5MatrixNext.swift", names)
        self.assertNotIn("M5AttentionSource.swift", names)
        self.assertNotIn("M5UnifiedFFN.swift", names)

    def test_command(self):
        prompts = self.info["prompts"]
        self.assertEqual(set(prompts), {"32704/" + k for k in
                                        ("archive_dictionary", "archive_logbook", "agent_a", "agent_b")})
        cli = self.files[self.host["COMMAND"]].decode()
        actual = set(re.findall(r'"([a-f0-9]{64})": 32704,', cli))
        self.assertEqual(actual, set(prompts.values()))
        self.assertNotIn('": 8192,', cli)
        for k, pin in self.plan["prompts"].items():
            self.assertEqual(pin in cli, k in prompts)
        # The timed turn, output schema, native cursor and two independent audit points.
        timed = M["section"](cli, "        func runTurn(", "        let output = try runTurn")
        self.assertIn(timed, self.parent[self.host["COMMAND"]].decode())
        self.assertIn("reader.confirmsCursor(prompt + generated)", self.swift("Oscilla"))
        self.assertIn("osc_reusable(handle.value, ids, ids.count) == 32767", self.reader)
        begin, call, finish = map(self.reader.index, ("try FastAudit.begin", "osc_generate(native", "audit?.finish"))
        self.assertTrue(begin < call < finish)
        self.assertIn("guard enabled else { return nil }", self.swift("FastAudit"))
        self.assertIn("try session.fastK32.emit(promptSHA: sha256(data))", cli)
        self.assertIn('Data("M5_K32 ".utf8)', self.swift("FastK32"))
        self.assertNotIn("M5UNIFIED", self.swift("M5Unified"))

    def test_exact_writer(self):
        control = self.parent[self.host["PROMPT"]].decode()
        writer = M["section"](control, "        let planes = packed.innerState()", "        guard let (k, v)")
        expansion = M["section"](control, "        func attentionInput(", "\n    }\n}")
        self.assertEqual(self.reader.count(writer), 1)
        self.assertEqual(self.reader.count(expansion), 1)
        self.assertIn("write(keys, 0, 32)", writer)
        self.assertIn("write(values, 3, 64)", writer)
        self.assertNotIn("updateQuantized", self.reader)
        self.assertIn("ChunkKVCache: BaseKVCache, KVCacheAttentionProtocol", self.reader)
        self.assertIn("return native(originalInputs(keys, values, start))", self.reader)
        self.assertIn("M5Unified.historyAttention(attentionMode, queries, packed.innerState()", self.reader)
        prediction = M["section"](control, "        let output = withPreparedCache", "        let rows = layout")
        self.assertIn(prediction, self.reader)
        self.assertIn("let loaded = try await native.promptModel", self.reader)
        self.assertIn("unified = FastK32.native ? M5Unified(loaded, native, directory) : nil", self.reader)
        self.assertIn("guard case .tokens(let tail) = try model.prepare(", self.reader)

    def test_coefficient_index(self):
        bridge = self.swift("M5AttentionNext")
        self.assertIn("capacity, codes ? 16 : (i < 3 ? 4 : 2)", bridge)
        self.assertIn("rows, codes ? 16 : (i < 3 ? 4 : 2)", self.reader)
        self.assertIn("s = scales[src >> shift], b = biases[src >> shift]", bridge)
        self.assertIn("row < past", bridge)
        self.assertIn("const uint src = ((head * capacity + row) * 8u + segment) * 2u;", bridge)
        self.assertIn("return resident([q, dense[0], dense[1], MLXArray([scale])]", bridge)
        pitch = 33792
        # Every word at both sides of every chunk seam, including nonzero head pitches.
        rows = {r for i in range(16) for r in (2044 * i - 1, 2044 * i) if r >= 0}
        rows.update([32702, 32703])
        for role, width in (("K", 32), ("V", 64)):
            shift = int(re.search("dense" + role + r", x, row, past, capacity, (\d)u", bridge)[1])
            for row in rows:
                for lane in range(64):
                    head, segment = divmod(lane, 8)
                    word = ((head * pitch + row) * 8 + segment) * 2
                    for d in (segment * 16, segment * 16 + 15):
                        index = ((head * pitch + row) * 128 + d) // width
                        self.assertEqual(word >> shift, index)
                        self.assertLess(index, 8 * pitch * 128 // width)
        live = M["section"](self.original["M5AttentionNext.swift"].decode(),
                            "            const int64_t pos =", "    private static func makeConverter")
        self.assertIn(live, bridge)

    def test_coverage(self):
        shapes = [2044] * 15 + [2043] + [1]
        self.assertEqual(sum(shapes), 32704)
        self.assertEqual([sum(shapes[:i]) for i in range(17)], [min(i * 2044, 32703) for i in range(17)])
        self.assertEqual(len(shapes) * 40, 680)
        self.assertEqual((39*16*5, 39*5, 39*15, 39, 39*16), (3120, 195, 585, 39, 624))
        path = self.swift("M5Unified")
        forward = M["section"](self.original["M5Unified.swift"].decode(),
                               "    private func forward(", "    // A nil return")
        self.assertIn(forward, path)
        for guard in ('paths == ["resident", "fused"]', "completed == nil", "n == 32704",
                      "active.allSatisfy({ $0.completeAttention })",
                      "counts.projections.allSatisfy({ $0 == chunks })",
                      "counts.fusionTails.allSatisfy({ $0 == 1 })"):
            self.assertIn(guard, path)
        for guard in ("appends < 17", "start == min(appends * 2044, 32703)", "width == 2044",
                      "try fastK32.check(promptCache, unified)", "try unified.prepare(input, promptCache",
                      "limit == 64, capacity == 33792", "reused == 0, !independent"):
            self.assertIn(guard, self.reader)

    def test_reject_drift(self):
        with self.assertRaises(ValueError):
            M["read"](HERE / "FastK32.swift", "0"*64)
        with self.assertRaises(ValueError):
            M["replace"]("two two", "two", "three")
        with self.assertRaises(ValueError):
            M["attention"](self.original["M5AttentionNext.swift"].decode().replace("src >> 3", "src >> 4"))
        with self.assertRaises(ValueError):
            M["cache"](self.parent[self.host["PROMPT"]].decode().replace("let planes =", "let altered ="),
                       self.original["PromptReader.swift"].decode())
        with self.assertRaises(ValueError):
            M["unified"](self.original["M5Unified.swift"].decode().replace("let note =", "let changed ="))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--pbench", type=Path, required=True)
    PBENCH = cli.parse_args().pbench
    unittest.main(argv=["test_stage.py"])
