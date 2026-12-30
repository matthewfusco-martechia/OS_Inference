from io import BytesIO
from pathlib import Path
import runpy
import unittest

gate = runpy.run_path(str(Path(__file__).with_name("gate.py")))
sample = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                            "StartupFootprint/test_check.py"))["sample"]


class TestGate(unittest.TestCase):
    def test_diagnostics(self):
        rows = []
        load = dict(cpu_idle_pct=[65, 65], gpu_busy_pct=15)
        gate["admission"](load, [5, 6], [5, 6], rows.append)
        self.assertEqual(rows[0]["causes"], ())
        with self.assertRaisesRegex(ValueError, "cpu_idle_1,gpu_busy,swapins,swapouts"):
            gate["admission"](dict(cpu_idle_pct=[66, 64], gpu_busy_pct=16),
                              [5, 6], [6, 5], rows.append)
        self.assertEqual(rows[-1]["cpu"], (66, 64))
        self.assertEqual(rows[-1]["after"], (6, 5))
        with self.assertRaises(ValueError):
            gate["admission"](load, [True, 6], [1, 6], rows.append)

    def test_no_work_on_eof(self):
        with self.assertRaisesRegex(ValueError, "cancelled"):
            gate["child"](BytesIO(), BytesIO(), self.fail)

    def test_barrier(self):
        events = []
        pipe = BytesIO()
        peak = gate["release"](BytesIO(b"R"), pipe, sample, lambda: events.append("guard") or True,
                               lambda s, n: events.append(n))
        self.assertEqual(events, ["guard", 120, "guard"])
        self.assertEqual(peak, 120)
        pipe.seek(0)
        self.assertEqual(gate["child"](BytesIO(), pipe, lambda: 7), 7)

    def test_closed(self):
        missing = sample()
        del missing["rows"]["mapped file"]
        for row in (missing, dict(sample(), seconds=1.51), sample(12 << 30), sample()):
            pipe = BytesIO()
            def refuse(*args):
                raise ValueError("record unavailable")
            with self.assertRaises(ValueError):
                gate["release"](BytesIO(b"R"), pipe, lambda: row, lambda: True, refuse)
            self.assertEqual(pipe.getvalue(), b"")


if __name__ == "__main__":
    unittest.main()
