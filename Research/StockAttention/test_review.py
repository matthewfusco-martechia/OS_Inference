from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).resolve().with_name("review.py")))


class Review(unittest.TestCase):
    def test_reconstruct(self):
        self.assertEqual(M["reconstruct"](), dict(blocks=24, context_words_per_copy=20971520,
                         native_trace_words=2359296, decision="exact_synthetic",
                         promotion=False, timing_credit=False))

    def test_reject_changed_scope(self):
        for name in ("stock_model", "speed_credit", "verified_fused_dispatch"):
            record = M["recorded"]()
            record[name] = True
            self.assertRaises(ValueError, M["controls"], record)

    def test_reject_changed_records(self):
        for path, key in ((("build",), "guards"), (("transport", "exit"), "child"),
                          (("measurements",), "memory"), (("blocks", 10), "length"),
                          (("diagnosis", "history_K"), "pattern")):
            row = M["recorded"]()
            r = row
            for k in path:
                r = r[k]
            r[key] = None
            self.assertRaises(ValueError, M["controls"], row)

    def test_partial_capture(self):
        self.assertRaises(ValueError, M["review"], M["recorded"](), b"", b"", b"")
        self.assertRaises(ValueError, M["review"], M["recorded"](), bytearray(), b"", b"")


if __name__ == "__main__":
    unittest.main()
