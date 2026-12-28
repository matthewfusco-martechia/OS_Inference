"""CPU-only parent pin, source transformation, route and adverse replay tests."""
from pathlib import Path
import json
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
stage = runpy.run_path(str(HERE / "stage.py"))
replay = runpy.run_path(str(HERE / "replay.py"))
example = runpy.run_path(str(replay["ROOT"] / "tests/project/check_interactive_test.py"))["example"]


def sample(n=8192, active=True, route="agent_a", phase="decode", trigger="token"):
    row, refs = example(n, route, phase, trigger)
    registration = dict(run="p", n=n, mode=row["mode"], value=row["value"], arm="packed" if active else "stock")
    jobs = []
    cap, width, chat = (6144, 2048, 128) if n == 8192 else (30660, 2044, 160)
    for i, name in enumerate(("agent_a", "agent_b", "chat")):
        job = row[name]
        if job is None:
            continue
        prompt = chat if i == 2 else n
        reused = cap if i == 1 else 0
        prefix = cap if i < 2 else 0
        chunks = [[width]*(3 if n == 8192 else 15)+[width-1], [width-1], []][i]
        calls = ([1092 if n == 8192 else 4368, 273, 0][i] if active else 0)
        rows = refs[i]["active_tokens"]
        if i == 2:
            prediction = job["first_ns"] - 1
        elif route == name and phase == "prefill":
            prediction = job["resume_ns"] + 1
        else:
            prediction = next(e["at_ns"] for e in job["polls"] if e["layer"] == 40) - 1
        jobs.append(dict(slot=i, prompt_rows=prompt, reused_rows=reused, processed_rows=prompt-reused,
                         prefix_rows=prefix, chunk_rows=chunks, calls=calls, tail_calls=273 if calls else 0,
                         active_rows=rows, active_bytes=46080*rows, private_rows=rows-prefix,
                         allocated_bytes=job["allocated_bytes"], prediction_ns=prediction,
                         first_ns=job["first_ns"], visible_ns=job["visible_ns"]))
    modes = ["naxlocal64"]*7
    modes[3 if n == 8192 else 4] = "nax64"
    summary = dict(schema=1, run="p", n=n, mode=row["mode"], value=row["value"], requested=active,
                   profile=replay["BASE"] + (f"-p7-v1-{n}" if active else ""), route=registration["arm"],
                   fallback="none", modes=modes if active else [], jobs=jobs)
    return row, summary, refs, registration


class PackedTests(unittest.TestCase):
    def test_source(self):
        product = stage["source"]("test", stage["parents"]())
        driver = product["build.sh"].decode()
        subprocess.run(["bash", "-n"], input=driver, text=True, check=True)
        for name in [*stage["GENERATED"], *stage["LOCAL"], "InteractiveContract.swift",
                     "ProjectReader.swift", "CheckpointLease.swift", "PromptReader.swift"]:
            self.assertIn(f'"$out/{name}"', driver)
        reader = product["ProjectReader.swift"].decode()
        pilot = (stage["ROOT"] / stage["KIT"] / "ProjectReader.swift").read_text()
        self.assertEqual(reader.count("try projectChunk("), 4)
        self.assertEqual(reader.count("try measured.forward(range, graph)"), 1)
        self.assertEqual(reader[reader.index("        let tensors = try tail.evaluated(prompt.count)"):],
                         pilot[pilot.index("        let tensors = try tail.evaluated(prompt.count)"):])
        self.assertEqual(reader[:reader.index("package final class ProjectReader")],
                         pilot[:pilot.index("package final class ProjectReader")])
        for token in ["try checkpoint()", "MLX.Stream.gpu.synchronize()", "try liveLayers(",
                      "model.nextTokenLogits(", "osc_project_append(", "osc_project_match("]:
            self.assertEqual(reader.count(token), pilot.count(token))
        prompt = product["PromptReader.swift"].decode()
        self.assertLess(prompt.index("try model.update("), prompt.index("try packedTrial?.install("))
        self.assertLess(prompt.index("try packedTrial?.install("), prompt.index("try model.prepare()"))

    def test_refuse_drift(self):
        with self.assertRaises(ValueError):
            stage["change"]("duplicate duplicate", "duplicate", "changed")
        with self.assertRaises(ValueError):
            stage["stage"]("../unrelated")
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            fake = Path(folder)
            for name in stage["GENERATED"]:
                (fake / name).write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                stage["external"](fake)

    def test_good(self):
        for n in [8192, 32704]:
            for arm in [False, True]:
                for route, phase, trigger in [
                        ("alone", "alone", "direct"), ("agent_a", "prefill", "deadline"),
                        ("agent_a", "prompt_ready", "deadline"), ("agent_a", "decode", "token"),
                        ("agent_b", "prefill", "missed"), ("agent_b", "terminal", "deadline"),
                        ("before_b", "deferred", "deadline"), ("after_b", "deferred", "missed")]:
                    with self.subTest(n=n, arm=arm, route=route, phase=phase):
                        row, payload, refs, params = sample(n, arm, route, phase, trigger)
                        trace = json.dumps(row).encode()+b"\nready\n"
                        stderr = b"PROJECT_PACKED "+json.dumps(payload).encode()+b"\n"
                        result = replay["verify"](*replay["parse"](trace, stderr, True), refs, **params)
                        self.assertEqual(result["phase"], phase)
                        self.assertEqual(len(result["jobs"]), 1 if route == "alone" else 3)
                        self.assertTrue(result["latency"]["chat"]["queue_to_visible_ns"] > 0)

    def test_route_and_parity(self):
        for change in [
                lambda r, m: m.update(requested=1),
                lambda r, m: m.update(profile=replay["BASE"]),
                lambda r, m: m.update(route="stock"),
                lambda r, m: m.update(fallback="unsupported_device"),
                lambda r, m: m.update(modes=["nax64"]*7),
                lambda r, m: m["jobs"].reverse(),
                lambda r, m: m["jobs"][1].update(calls=0),
                lambda r, m: m["jobs"][0].update(tail_calls=0),
                lambda r, m: m["jobs"][1].update(prediction_ns=r["agent_b"]["first_ns"]+1),
                lambda r, m: m["jobs"][0].update(prediction_ns=r["agent_a"]["begin_ns"]),
                lambda r, m: m["jobs"][1].update(private_rows=0),
                lambda r, m: m["jobs"][1].update(chunk_rows=[2044]),
                lambda r, m: m["jobs"][2].update(calls=273),
                lambda r, m: m["jobs"][2].update(prefix_rows=30660),
                lambda r, m: m["jobs"][2].update(active_bytes=0),
                lambda r, m: r["agent_b"].update(cache_sha256="0"*64),
                lambda r, m: r["agent_a"]["ids"].pop(),
                lambda r, m: r["chat"].update(visible_ns=r["end_ns"]),
                lambda r, m: r["agent_a"]["polls"].pop(1)]:
            with self.subTest(at=change.__code__.co_firstlineno):
                row, marker, refs, params = sample(32704)
                change(row, marker)
                with self.assertRaises(ValueError):
                    replay["verify"](row, marker, refs, **params)

    def test_strict_log(self):
        for raw in [b"", b"PROJECT_PACKED {}\nPROJECT_PACKED {}", b'PROJECT_PACKED {"a":1,"a":2}']:
            with self.assertRaises(ValueError):
                replay["parse"](b"{}", raw)


if __name__ == "__main__":
    unittest.main()
