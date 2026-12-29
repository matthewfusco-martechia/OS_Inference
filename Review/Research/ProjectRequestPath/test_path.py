"""Synthetic lease differential. No checkpoint, model code, hardware or launches."""
import ast
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import stat
from tempfile import TemporaryDirectory
from threading import Barrier, get_ident
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE / "path.py"))
SOURCE = (P["ROOT"] / P["REG"]).read_bytes()
ORDER = ["leaf" + str(i) for i in range(10)]
LEFT, RIGHT = ORDER[-2:]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inspector(source, hashes, system):
    # Isolate just the existing three functions and supply public dummy inputs.
    nodes = [f for f in ast.parse(source).body
             if isinstance(f, ast.FunctionDef) and f.name in ("stamp", "registration", "inspect")]
    g = dict(ExitStack=ExitStack, sha256=sha256, os=system, re=re, stat=stat, ORDER=ORDER,
             INPUTS=hashes, check=require,
             classic={"DRIVER":"d"*64, "verify":{"MANIFEST_PIN":"e"*64}})
    exec(compile(ast.Module(nodes, []), "<registration-slice>", "exec"), g)
    return g["inspect"]


class Request(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.root / "program"
        self.binary.write_bytes(b"dummy")
        self.hashes = {}
        for i, name in enumerate(ORDER):
            payload = bytes(range(i + 1))
            (self.root/name).write_bytes(payload)
            self.hashes[name] = sha256(payload).hexdigest()

    def run_inspect(self, parallel, hook=None):
        # Use the real public open flags, descriptor fstat and final pathname stat.
        # Simultaneous reads are forced with a rendezvous on the two tiny leaves.
        rendezvous, self.calls, self.closed = Barrier(2), {}, []
        owner = self
        class File:
            def __init__(self, fd, mode):
                self.file = os.fdopen(fd, mode)
                self.name = ("program", *ORDER)[len(owner.calls)]
                owner.calls[self.name] = []
            def __enter__(self):
                return self
            def __exit__(self, *unused):
                self.file.close()
                owner.closed.append(self.name)
            def fileno(self):
                return self.file.fileno()
            def read(self, n):
                calls = owner.calls[self.name]
                calls.append(get_ident())
                if parallel and self.name in (LEFT, RIGHT) and len(calls) == 1:
                    rendezvous.wait(timeout=3)
                    if hook:
                        hook(self.name)
                return self.file.read(n)
        system = SimpleNamespace(**dict(vars(os), fdopen=File))
        verify = inspector(P["transform"](SOURCE, parallel=parallel), self.hashes, system)
        try:
            return verify(self.root, self.binary)
        finally:
            self.assertEqual(self.closed, list(reversed(("program", *ORDER))))

    def test_pins_and_default(self):
        self.assertEqual(P["transform"](SOURCE), SOURCE)
        for payload, flag in ((SOURCE,1), (SOURCE+b"\n",True)):
            with self.assertRaises(ValueError):
                P["transform"](payload,parallel=flag)
        result = P["review"]()
        self.assertEqual(result["proposed_registration_sha256"],
                         "f877b9043fcd112914bf5f52ca1da6b575d5a49bd1b86f7e268d966e7122bcfb")
        self.assertEqual([result[str(n)]["trace_uncovered_ns"] for n in (8192,32704)],
                         [117018375,172102988])
        self.assertFalse(result["launch"])
        self.assertIsNone(result["measured_fresh_saving_s"])

    def test_equivalence(self):
        reference = self.run_inspect(False)
        self.assertEqual(reference,self.run_inspect(True))
        self.assertEqual(reference["binary_sha256"],sha256(b"dummy").hexdigest())
        self.assertTrue(all(len(v) == 2 for v in self.calls.values()))
        self.assertNotEqual(self.calls[LEFT][0],self.calls[RIGHT][0])

    def test_mutation_never_passes(self):
        for name in (LEFT,RIGHT,ORDER[0]):
            p = self.root/name
            old = p.read_bytes()
            p.write_bytes(old+b"!")
            for parallel in (False,True):
                with self.assertRaisesRegex(ValueError,"wrong lease"):
                    self.run_inspect(parallel)
            p.write_bytes(old)

    def test_same_bytes_replacement(self):
        def change(name):
            if name == RIGHT:
                replacement = self.root/"replacement"
                replacement.write_bytes((self.root/LEFT).read_bytes())
                replacement.replace(self.root/LEFT)
        with self.assertRaisesRegex(ValueError,"input changed"):
            self.run_inspect(True,change)

    def test_premature_read_failure(self):
        for side in (LEFT, RIGHT):
            def fail(name):
                if name == side:
                    raise OSError("read failure")
            with self.assertRaisesRegex(OSError,"read failure"):
                self.run_inspect(True,fail)
            self.assertEqual(len(self.calls[RIGHT if side == LEFT else LEFT]),2)


if __name__ == "__main__":
    unittest.main()
