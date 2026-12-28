"""No writes, compilation, device calls or models. --native adds a dry Release inventory."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import runpy
import unittest

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "stage.py"))
INC = (HERE / "Shuffle.inc").read_text()
ENGINE, OBJECTS, check, marker = [D[k] for k in ("ENGINE", "OBJECTS", "check_receipt", "marker")]


def receipt():
    return dict(ENGINE, binary="1"*64, objects={k:D["digest"](k.encode()) for k in OBJECTS})


def diagnostic(enabled, n, steps, available=True):
    # Read the actual format fragments. Model the registered submit intervals,
    # independently of the receipt checker's expected constants.
    fmt = INC.split("std::fprintf(stderr, ")[1].split(",\n            shuffledMerge ?")[0]
    fmt = "".join(map(json.loads, re.findall(r'"(?:[^"\\]|\\.)*"', fmt)))
    counts = [n + step + 1 for step in range(steps)
              if 16385 <= n + step + 1 <= 16447 and n == 16384 and step < 63]
    return (fmt % (json.dumps(available), len(counts), len(counts) if enabled and not available else 0,
                  counts[0] if counts else 0, counts[-1] if counts else 0, json.dumps(enabled),
                  len(counts)*40 if enabled and available else 0, steps)).encode()


class Test(unittest.TestCase):
    def test_controls(self):
        for request in (False, True):
            for n, limit in ((42,450), (16384,64), (32768,64)):
                line = diagnostic(request, n, limit-1)
                info = marker(line, request, n, limit)
                self.assertEqual(info["shuffled"], 2520 if request and n == 16384 else 0)
                for bad in (b"", line+line, line.rstrip(), line+b" ", diagnostic(not request,n,limit-1),
                            diagnostic(request,n,limit-1,False), diagnostic(request,n,limit-2)):
                    with self.assertRaises(ValueError):
                        marker(bad, request, n, limit)
        line = diagnostic(True,16384,63)
        for bad in (line.replace(b"2520",b"2480"), line.replace(b"16447",b"16448"),
                    line.replace(b"16385",b"16384"), line.replace(b'":true',b'":1'),
                    line.replace(b'"fallback":0', b'"fallback":1')):
            with self.assertRaises(ValueError):
                marker(bad, True, 16384,64)
        with self.assertRaises(ValueError):
            marker(line, True, 16385,64)

    def test_guards(self):
        for anchor in ('std::strcmp(mode, "1") == 0', 'std::strcmp(mode, "0") == 0',
                       'std::strcmp(audit, "1") == 0', "gpu == 's'", 'isEqualToString:@"Apple M5 Pro"',
                       "48ull << 30", "c.yarn_factor == 1.0f", "c.context == 40960", "c.layers == 40",
                       "c.heads == 40", "c.kv_heads == 8", "c.vocab == 151936", "!c.tied",
                       "c.hidden == 5120", "c.intermediate == 17408", "!packedCache", "!p.prefix",
                       "!frequencies", "p.gqa == 5", "p.blocks == 256", "step < 63", "p.capacity == 17664",
                       "p.count >= 16385 && p.count <= 16447", "p.position == 16384 + step",
                       "p.threadExecutionWidth != 32", "p.maxTotalThreadsPerThreadgroup < 1024",
                       "maxThreadgroupMemoryLength < 16896", "if (!shuffleAudit) return;"):
            self.assertIn(anchor, INC)
        self.assertEqual(INC.count("std::fprintf("), 1)
        self.assertNotIn("throw", INC)
        with self.assertRaises(ValueError):
            D["transform"](b"", b"other kernel", INC.encode())

    def test_receipts(self):
        r = receipt()
        self.assertEqual(check(r), r)
        for bad in (dict(r, binary=D["STOCK"]), dict(r, binary="0"*64), dict(r, exe="/tmp/oscilla"),
                    dict(r, objects={}), dict(r, schema=True), dict(r, other=1),
                    dict(r, objects={**r["objects"], OBJECTS[0]:r["binary"]}),
                    *(dict(r, **{k:"b"*64}) for k in ("stage", "backend", "shader", "inputs"))):
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            D["slot_path"](HERE/"outside")

    def test_native(self):
        if not NATIVE:
            self.skipTest("pass --native to check local Release inputs in memory")
        files, links, release, h = D["compose"]()
        backend = files["src/"+D["BACKEND"]].decode()
        self.assertEqual(D["digest"](files["stage.json"]), ENGINE["stage"])
        self.assertEqual(D["digest"](backend.encode()), ENGINE["backend"])
        self.assertEqual(files["Command.swift"], (h["BENCH"]/"Sources/oscilla/Command.swift").read_bytes())
        for file in D["COMPILE"][:-1]:
            self.assertEqual(files["src/"+file], (h["NATIVE"]/D["CORE"]/file).read_bytes())
        self.assertIn(h["LIB"]/"OscillaSessionKit.o", release)
        self.assertNotIn(h["LIB"]/"OscillaEngine.o", release)
        self.assertTrue(set(h["BUNDLES"]) <= set(links))
        shader = backend.split('R"shuffle(')[1].split(')shuffle"')[0].encode()
        self.assertEqual(D["digest"](shader), ENGINE["shader"])
        self.assertEqual(backend.count("dispatch(selectedMerge,"), 1)
        self.assertNotIn("dispatch(pass2,", backend)
        self.assertIn("shuffleRequested && eligible && shuffledMerge != nil", backend)
        self.assertIn("selectedMerge = useShuffle ? shuffledMerge : pass2;", backend)
        self.assertIn("auditShuffled += static_cast<unsigned>(selectedMerge == shuffledMerge);", backend)
        self.assertLess(backend.index("[cb waitUntilCompleted];",backend.index("void finish()")),
                        backend.index("        emitShuffle();"))
        self.assertEqual(backend.count("prepareShuffle();"), 1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    NATIVE = parser.parse_args().native
    unittest.main(argv=["test_stage.py", "-v"])
