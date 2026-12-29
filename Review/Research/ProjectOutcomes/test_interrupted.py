"""Reject missing attempts and invented completions in the 32K service interruption."""
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import unittest

E=runpy.run_path(str(Path(__file__).with_name("exclusions.py")))
NAME="sustained-long-32704-01"
ARGS=E["STOPS"][NAME]
SRC=E["ROOT"]/NAME


class Interrupted(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name).resolve()/NAME
        self.d.mkdir()
        for name,data in E["inventory"](SRC,*ARGS).items():
            (self.d/name).write_bytes(data)

    def test_registration(self):
        files=E["inventory"](self.d,*ARGS)
        self.assertEqual(set(files),{"00.json","00.started","01.started","plan.json"})
        self.assertEqual(E["receipt"](files["00.json"]),"b0dfc4bd9474ffb590ea6a89ed3cc0d75ee0abcdd550c594b2aa2494f2ccd31b")
        self.assertEqual(ARGS[:2],("sustained-long",1))
        for k in ("00.started","01.started"):
            self.assertEqual(files[k],(ARGS[2]+"\n").encode())

    def test_missing_second_marker(self):
        (self.d/"01.started").unlink()
        with self.assertRaises(ValueError):E["inventory"](self.d,*ARGS)

    def test_invented_retry(self):
        (self.d/"02.started").write_bytes((self.d/"00.started").read_bytes())
        with self.assertRaises(ValueError):E["inventory"](self.d,*ARGS)

    def test_cannot_copy_first_result_twice(self):
        (self.d/"01.json").write_bytes((self.d/"00.json").read_bytes())
        with self.assertRaises(ValueError):E["inventory"](self.d,*ARGS)

    def test_altered_registration(self):
        (self.d/"01.started").write_bytes(b"a"*64+b"\n")
        with self.assertRaises(ValueError):E["inventory"](self.d,*ARGS)

    def test_private_log_does_not_prove_a_swap_count(self):
        for n in ("00.stderr","01.stderr"):
            (self.d/n).touch()
        log=self.d.with_suffix(".log-1")
        log.write_bytes(b"ValueError: change in swap counter\n")
        with self.assertRaisesRegex(ValueError,"missing guard stop"):
            E["inventory"](self.d,*ARGS,source=True)

    def test_markers_cannot_enter_scored_catalog(self):
        root=E["ROOT"].parent
        self.assertNotIn(NAME,E["parse"](E["read"](root/"catalog.json"))["studies"])
        item=E["parse"](E["read"](root/"exclusions.json"))[NAME]
        self.assertFalse(item["scored"] or item["eligible"] or item["paired_p95_established"])
        self.assertEqual((item["completed"],item["stopped_index"],item["unrun"]),(1,1,1))
        self.assertEqual((item["committed"],item["cancelled"],item["attempted_requests"]),(7,1,8))
        self.assertEqual((item["correct_agents"],item["correct_chats"]),(2,3))


if __name__=="__main__":unittest.main()
