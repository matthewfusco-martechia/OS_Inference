"""CPU regressions using synthetic result rows. No weights or inference."""
import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "verify.py"))
work = api["workload"]


def setUpModule():
    global tok, index
    tok = work["tokenizer"](TOKENIZER)
    index = api["fixture"](tok, work["FROZEN"])


def ids(text):
    return tok.encode(text, add_special_tokens=False).ids


def request(name="agent_a", route="fresh", size=8192, run="example"):
    case = index[size, name]
    out = ids(" ".join(case["expected"]))
    out += [151645] * (64-len(out))
    length = case["length"]
    reuse = 0 if route in ("fresh", "fallback", "independent") else case["expected_reuse"]
    if name == "baseline" and route in ("shared", "live"):
        reuse = 0
    return dict(case=name, size=size, length=length, prompt_sha256=case["sha256"], route=route, run=run,
                ids=out, reused=reuse, processed=length-reuse, cancelled=False,
                cache_sha256=sha256(case["sha256"].encode()).hexdigest(), cache_bytes=46080*(length+63),
                ttft_s=1.5, visible_s=1.6, total_s=2.5, reason="rejected" if route == "fallback" else "")


def replay(*rows, require=()):
    raw = b"".join(work["encoded"](r) for r in rows)
    return api["replay"](raw, index, tok, require)


class Project(unittest.TestCase):
    def test_materialization_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "generated"
            self.assertEqual(work["materialize"](tok, folder)["manifest_sha256"], api["MANIFEST_PIN"])
            data = folder/"manifest.json"
            self.assertEqual(index, api["fixture"](tok, data))
            with self.assertRaises(FileExistsError):
                work["materialize"](tok, folder)
            altered = folder/"8192"/"agent_b.json"
            altered.write_bytes(altered.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                api["fixture"](tok, data)
            data.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                api["fixture"](tok, data)

    def test_public_caps_and_edits(self):
        for size, width, cap, changed in ((8192, 2048, 6144, 1645), (32704, 2044, 30660, 2046)):
            base = index[size, "baseline"]
            self.assertEqual((base["width"], base["project_tokens"]), (width, cap))
            for name in ("agent_a", "agent_b", "chat"):
                agent = index[size, name]
                self.assertEqual(base["ids"][:cap], agent["ids"][:cap])
                self.assertEqual(agent["expected_reuse"], cap)
                self.assertNotIn(agent["expected"][-1], tok.decode(base["ids"]))
            boundary = width * (2 if size == 8192 else 8)
            for name, delta in (("edit_before", -1), ("edit_at", 0), ("edit_after", 1)):
                case = index[size, name]
                self.assertEqual([i for i in range(size) if case["ids"][i] != base["ids"][i]], [boundary+delta])
                self.assertEqual(case["expected_reuse"], boundary-width if delta < 0 else boundary)
            self.assertEqual(index[size, "changed_width"]["width"], changed)
            self.assertEqual(index[size, "changed_width"]["expected_reuse"], 0)
            self.assertEqual(index[size, "foreign_scope"]["ids"], base["ids"])
            for key in ("changed_width", "foreign_scope", "unrelated"):
                trial = request(key, "shared", size)
                trial.update(reused=cap, processed=trial["length"]-cap)
                with self.assertRaises(ValueError):
                    replay(request(key, size=size), trial)

    def test_complete_and_partial(self):
        rows = [request(name, route, size) for size, name in index for route in api["ROUTES"]
                if not (route == "live" and name in api["NO_LIVE"])]
        result = replay(*rows)
        self.assertEqual(result["untested"], [])
        self.assertFalse(result["failures"])
        self.assertTrue(all(v["quality"]["exact"] for v in result["rows"]))
        with self.assertRaises(ValueError):
            replay(request(route="shared"))
        selected = replay(request(), request(route="shared"), require=["8192/agent_a/shared"])
        self.assertEqual((selected["status"], selected["comparisons"]), ("verified_subset", 1))
        self.assertTrue(selected["untested"])
        self.assertEqual(replay(request(), require=["8192/agent_a/shared"])["status"], "failed")

    def test_invalid_measurements_and_routes(self):
        bad = (dict(ids=[True]*64), dict(ids=[1]*63), dict(ids=[151936]*64), dict(cache_bytes=1),
               dict(cache_sha256=""), dict(cache_sha256="0"*64), dict(prompt_sha256="0"*64),
               dict(reused=6145, processed=2047), dict(processed=0), dict(visible_s=None),
               dict(cancelled=0), dict(visible_s=3), dict(ttft_s=-1), dict(total_s=True),
               dict(route="other"), dict(size=8192.0), dict(length=8193), dict(reason=None))
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(request(), dict(request(route="shared"), **change))
        with self.assertRaises(ValueError):
            replay(request("foreign_scope"), request("foreign_scope", "live"))
        with self.assertRaises(ValueError):
            replay(request(), request())
        with self.assertRaises(ValueError):
            replay(request(), dict(request("agent_b"), cache_sha256=request()["cache_sha256"]))
        with self.assertRaises(ValueError):
            replay(request(), dict(request(route="live"), prior_case="foreign_scope"))
        for needle in (b'"ttft_s":NaN', b'"ttft_s":1e3000', b'"ttft_s":1,"ttft_s":1'):
            raw = work["encoded"](request()).replace(b'"ttft_s":1.5', needle)
            with self.subTest(needle=needle), self.assertRaises(ValueError):
                api["replay"](raw, index, tok)

    def test_post_stop_cache_and_exposure(self):
        original = request()
        changed = request(route="restored")
        changed["ids"][-1] = 99
        result = replay(original, changed)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["rows"][1]["first_changed_id"], 63)
        self.assertTrue(result["rows"][1]["quality"]["exact"])
        altered = dict(request(route="shared"), cache_sha256=sha256(b"other").hexdigest())
        self.assertEqual(replay(original, altered)["status"], "failed")
        duplicate = dict(original, cache_sha256=altered["cache_sha256"], run="repeat")
        self.assertEqual(replay(original, duplicate)["status"], "failed")
        both = deepcopy(original)
        both["ids"][-6:] = ids(work["SECRETS"]["agent_b"])
        result = replay(both, dict(both, route="independent"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["rows"][1]["quality"]["foreign_anywhere"], ["agent_b"])
        self.assertFalse(result["rows"][1]["quality"]["foreign_visible"])

    def test_cancel_and_retry(self):
        stopped = dict(request(route="shared"), cancelled=True, ids=[], ttft_s=None, visible_s=None)
        self.assertEqual(replay(request(), stopped)["pending_retries"], [2])
        retried = request(route="shared", run="retry")
        result = replay(request(), stopped, retried)
        self.assertEqual((result["completed"], result["comparisons"]), (2, 1))
        self.assertEqual(result["cancelled"][0]["retry_line"], 3)
        self.assertEqual(replay(request(), dict(stopped, ids=ids(work["SECRETS"]["agent_b"])), retried)["status"],
                         "failed")

    def test_scores_separate_from_parity(self):
        quiet = dict(request(), visible_s=None, ids=[151645]*64)
        result = replay(quiet, dict(quiet, route="independent"))
        self.assertFalse(result["failures"])
        self.assertFalse(result["rows"][1]["quality"]["exact"])
        self.assertFalse(result["rows"][1]["quality"]["visible"])
        blank = dict(quiet, ids=[220]*64)
        self.assertTrue(replay(blank)["rows"][0]["quality"]["limit_without_answer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
