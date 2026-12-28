"""Negative CPU fixtures for the C++ verification driver. Does not compile."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest


V = runpy.run_path(str(Path(__file__).with_name("verify.py")))


class Replay(unittest.TestCase):
    def test_both_source_pins_required(self):
        files = V["sources"](self.engine)
        root = Path.cwd() / ".build"
        root.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=root, prefix="compatible-pins-") as d:
            engine = Path(d) / "Sources/OscillaEngine"
            for name in V["PINS"]:
                path = engine / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(files[path.name])
            self.assertEqual(V["sources"](Path(d)), V["sources"](engine))
            for name in V["PINS"]:
                path = engine / name
                path.write_bytes(files[path.name] + b" ")
                with self.assertRaises(ValueError):
                    V["sources"](Path(d))
                path.write_bytes(files[path.name])

    def test_missing_duplicate_wrong_order_and_stale_ledger(self):
        planner = V["HERE"] / "order.py"
        V["pinned"](planner, V["PLANNER"])
        o = runpy.run_path(str(planner))
        cases = list(V["trials"](o))
        rows = [V["expected"](o,j,i)[0] for i,(_,j,_) in enumerate(cases)]
        def replay(lines):
            return V["verify_rows"](o, cases, b"".join(lines))
        self.assertEqual(replay(rows)["matched_pairs"], 1024)
        for bad in (rows[:-1], rows+[rows[0]], [rows[1],rows[0],*rows[2:]]):
            with self.assertRaises(ValueError):
                replay(bad)
        # Receiver number, published/reused rows, charge, denial, retry, peak and retained bytes.
        for column in (2,3,4,7,8,9,10,11):
            first = rows[0].split()
            first[column] = str(int(first[column])+1).encode()
            with self.assertRaises(ValueError):
                replay([b" ".join(first)+b"\n",*rows[1:]])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--engine", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    Replay.engine = args.engine
    unittest.main(argv=["test_verify.py",*remaining])
