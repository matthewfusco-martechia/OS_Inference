from pathlib import Path
import runpy
import unittest

S = runpy.run_path(str(Path(__file__).with_name("observation.py")))
load, analyze = S["load"], S["analyze"]


class Observation(unittest.TestCase):
    def reject(self, edits):
        for edit in edits:
            body = load()
            edit(body)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                analyze(body)

    def test_exact(self):
        self.assertEqual(analyze(load()), dict(
            helper_matching_words=512, first="3d8723a0",
            earlier_low_bytes={"role_control": "80", "relay": "a0"}, earlier_full_words=None,
            sampled_bytes=68534896, largest_gap_ns=720434375, timing_eligible=False, role="retired"))

    def test_no_historical_rewrite(self):
        self.reject([lambda r: r["predecessors"].update(terminal_pages=4),
                     lambda r: r["predecessors"].update(first_wrapper=0),
                     lambda r: r.update(role="passed"), lambda r: r.update(timing=True),
                     lambda r: r.update(service=True)])

    def test_wrong_tile_or_mode(self):
        self.reject([lambda r: r["inputs"].update(panels=2),
                     lambda r: r["inputs"].update(shader_sha256="a"*64),
                     lambda r: r["host"].update(math="offline"),
                     lambda r: r["observed"].update(bytes=1),
                     lambda r: r["observed"].update(first_fp32="3d872380"),
                     lambda r: r["observed"].update(sha256="b"*64),
                     lambda r: r["observed"].update(different_words=False)])

    def test_wrong_observer(self):
        self.reject([lambda r: r["events_ns"].pop(1),
                     lambda r: r["events_ns"][8].__setitem__(1, 4*10**9),
                     lambda r: r["samples"][1].__setitem__(0, 200000),
                     lambda r: r["samples"][0].pop(),
                     lambda r: r["samples"][1].__setitem__(2, 12 << 30),
                     lambda r: r["samples"][2].__setitem__(3, 80_000_000)])

    def test_guard(self):
        for key in ("build", "observation"):
            self.reject([lambda r: r[key]["exits"].update(child=False),
                         lambda r: r[key]["exits"].pop("wrapper"),
                         lambda r: r[key]["exits"].update(supervisor=1),
                         lambda r: r[key].update(swap_in_delta=4),
                         lambda r: r[key].update(group_empty=False),
                         lambda r: r[key]["cpu_idle"][0].__setitem__(1, 64),
                         lambda r: r[key]["gpu_busy"].__setitem__(3, 16)])


if __name__ == "__main__":
    unittest.main()
