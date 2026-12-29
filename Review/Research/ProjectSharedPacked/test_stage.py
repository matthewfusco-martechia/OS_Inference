"""All synthetic or source-only. No fixture, model, compiler or device access."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest


D = Path(__file__).resolve().parent
V = runpy.run_path(str(D / "verify.py"))
S = runpy.run_path(str(D / "stage.py"))
encode, digest = V["encode"], S["digest"]
HOST = None
PBENCH = None


def receipt(i, arm):
    return b"M5_SHARED_PACKED " + encode(V["expected"](i, arm))


def fake(i):
    slots = V["SLOTS"][i]
    loaded = i > 2
    rows, final = [], {}
    for seq, slot in enumerate(slots):
        q, alloc = V["admission"](loaded, seq, slot)
        ids = [slot] * (6 if slot == 2 else 27) + [151645]
        n = 160 if slot == 2 else 32704
        final[str(slot)] = dict(cache_sha256=str(1+slot)*64, active_tokens=n+len(ids)-1)
        rows.append(dict(schema=1, run=S["commands"]()[i][1], route="combined", slot=slot,
                         size=32704, length=n, sequence=seq, case=V["NAMES"][slot], forced=False,
                         prompt_sha256=V["PROMPTS"][slot], share=loaded, priority=loaded, eligible=loaded,
                         trigger="contract" if loaded else "alone", service="layer" if loaded else "alone",
                         sharing="shared" if loaded else "alone", owner_denied=True, deferral=None,
                         reuse_enabled=loaded and slot!=2, reused=30660 if loaded and seq==1 else 0,
                         boundary_rows=0, admission=q, allocated_bytes=alloc, final=final, ids=ids,
                         start_ns=(1,20,12)[seq], layer_events_ns=[5,12] if loaded else [], **final[str(slot)]))
    tx = None
    if loaded:
        keep = {k:v for k,v in final.items() if k!=str(slots[1])}
        tx = dict(before=deepcopy(keep), after=deepcopy(keep), ids=rows[1]["ids"][:4],
                  admission=deepcopy(rows[1]["admission"]), removals=1, revoked_calls=3)
    for row in rows:
        row["contract"] = deepcopy(tx)
    return rows


class Offline(unittest.TestCase):
    def test_route(self):
        for index in range(5):
            for arm in ("stock", "packed"):
                checked = V["check_route"](receipt(index,arm), index, arm, fake(index))
                m = checked["receipt"]
                self.assertEqual(m["run"], S["commands"]()[index][1])
                reads = m["attempts"]
                total = (16,16,0,18,18)[index]
                native = total if arm=="packed" else 0
                self.assertEqual(sum(r["products"] for r in reads), 195*native)
                self.assertEqual(sum(r["fused"] for r in reads), 39*native)
                self.assertEqual(sum(r["stock"] for r in reads), total-native)
                if index >= 3:
                    self.assertEqual(checked["max_required_bytes"], 1805<<20)
                    self.assertEqual(checked["retained_bytes"], 36352*48640)
                    self.assertEqual([r["slot"] for r in reads], [index-3,2,4-index,4-index])
                    self.assertEqual([r["matched"] for r in reads], [0,0,30660,30660])

    def test_independent_parent_account(self):
        path = D.parent / "ProjectSharedReceiverCheck/study.py"
        S["trusted"](path, "742417d2fd427defd417b4ac82481767c925abe52a753b95a22b57745e435330")
        base = runpy.run_path(str(path))
        self.assertEqual(base["COMMANDS"], S["commands"]())
        data = {k:dict(name=k,length=160 if k=="chat_short" else 32704) for k in V["NAMES"]}
        for i, cmd in enumerate(base["COMMANDS"]):
            ledger, denied = base["account"](data, cmd)
            self.assertIsNone(denied)
            for j, name in enumerate(cmd[6:]):
                self.assertEqual(ledger[name], V["admission"](i>=3,j,V["NAMES"].index(name)))

    def test_marker_is_exact(self):
        raw = receipt(3,"packed")
        for bad in (b"", raw+raw, raw[:-1], raw+b"note\n", receipt(3,"stock"), receipt(4,"packed"),
                    raw.replace(b'"slot":0',b'"slot":false'), raw.replace(b'624',b'623'),
                    raw.replace(b'30660', b'0'), raw.replace(b'195', b'0'), raw.replace(b'k32', b'g64')):
            with self.assertRaises(ValueError):
                V["check_marker"](bad,3,"packed")
        for i, arm in ((5,"packed"),(False,"stock"),(0,"fallback")):
            with self.assertRaises(ValueError):
                V["check_marker"](raw,i,arm)

    def test_reject_incomplete_or_aliased_rows(self):
        for event, path in ((0,("admission","reserve")), (1,("reused",)), (2,("admission","paused")),
                            (2,("owner_denied",)), (0,("contract","before")), (1,("contract","ids")),
                            (2,("contract","removals")), (1,("final","1")), (2,("slot",)),
                            (0,("layer_events_ns",)), (0,("prompt_sha256",)), (0,("cache_sha256",)),
                            (1,("active_tokens",)), (2,("start_ns",))):
            rows = fake(4)
            target = rows[event]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = None
            with self.assertRaises(ValueError, msg=path):
                V["check_route"](receipt(4,"stock"),4,"stock",rows)

    def test_sources(self):
        self.assertEqual(len(S["pins"]()),7)
        self.assertEqual(len(S["COPY"]),5)
        self.assertEqual(S["R"]["PROFILE"],V["PROFILE"])
        S["trusted"](D/"Bridge.swift.in", S["BRIDGE"])
        with self.assertRaises(ValueError):
            S["trusted"](D/"Bridge.swift.in", "0"*64)
        for src in ("", "import CryptoKit\n"*2):
            with self.assertRaises(ValueError):
                S["reader"](src,"")


class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if HOST is None:
            raise unittest.SkipTest("supply --combined and --pbench for in-memory source checks")
        cls.parent, cls.old = S["R"]["compose"](HOST)
        cls.files, cls.manifest = S["compose"](HOST,PBENCH)
        cls.reader = cls.files[S["READER"]].decode()

    def test_inventory(self):
        m = self.manifest
        self.assertEqual(digest(encode(m)), V["STAGE"])
        self.assertEqual(digest(encode(self.old)), S["PARENT"])
        self.assertEqual(m["parent_stage"], S["PARENT"])
        for k in ("cache","execution","commands","source_sha256","source_plan","revision"):
            self.assertEqual(m[k],self.old[k])
        self.assertEqual(m["packed_execution"], V["expected"](3,"packed")["execution"])
        self.assertEqual({k for k in self.parent if self.parent[k]!=self.files[k]},
                         {S["READER"],S["CONTRACT"],S["PROMPT"],"build.sh"})
        self.assertEqual(set(self.files)-set(self.parent),{S["KIT"]+"/"+k for k in S["COPY"]})
        for name in S["COPY"]:
            self.assertEqual(m["files"][S["KIT"]+"/"+name],m["sources"][name])
            self.assertEqual(self.files["build.sh"].count(('"$kit/'+name+'"').encode()),1)
        self.assertEqual({k:digest(raw) for k,raw in self.files.items()}, m["files"])

    def test_preserve_scheduler_and_writer(self):
        before = self.parent[S["READER"]].decode()
        for start,end in (("private let layerBytes","package final class ProjectReader"),
                          ("        func boundary(", "        // Build a candidate in"),
                          ("            let p = try ProjectMapping(owner: handle, scope: scope, ids: Array(prompt.prefix",
                           "                    withPreparedCache(part.layers"),
                          ("                    let tensors = try part.evaluated", "                    try autoreleasepool {\n                        withPreparedCache(tail.layers"),
                          ("        let output = withPreparedCache(tail.layers", "        let prediction")):
            # Additional error propagation only surrounds the three chunk calls.
            normalized = self.reader.replace("try withPreparedCache(", "withPreparedCache(")
            self.assertEqual(S["section"](before,start,end),S["section"](normalized,start,end))
        at = "        let output = withPreparedCache(tail.layers"
        self.assertTrue(self.reader[self.reader.index(at):].startswith(before[before.index(at):]))
        old = self.parent[S["CONTRACT"]].decode()
        new = self.files[S["CONTRACT"]].decode()
        self.assertEqual(old.split("    let receipt = env")[0],
                         new.split("    let execution = try SharedPackedProfile")[0])
        self.assertEqual(new.count("execution: execution)"),2)
        self.assertLess(new.index("try trial.report(emit)"),new.index("try reader.projectionReceipt("))
        self.assertLess(new.index("try reader.projectionReceipt("),new.index("try acknowledge()"))

    def test_strict_projection(self):
        r = self.reader
        self.assertIn('environment["OS_SHARED_PACKED"] ?? "0"',r)
        self.assertIn('guard setting == "0" || enabled',r)
        self.assertEqual(r.count("try read.issue("),3)
        self.assertNotIn("_ = model(input.text[.newAxis, range]",r)
        self.assertIn("_ = model(input, cache: tail.layers, state: nil)",r)
        self.assertIn("cache.updateAndAttend(",r)
        self.assertIn("_ = cache.update(keys: k, values: v)",r)
        self.assertIn("if index == 39 { return p(input) }",r)
        self.assertIn("M5UnifiedFusion.run(",r)
        self.assertIn("M5Packed.run(modes[i]",r)
        self.assertIn("throw EngineError(\"Fused gate/up unavailable\")",r)
        self.assertIn("MLX.Device.defaultDevice().deviceType == .gpu",r)
        self.assertIn("Apple M5 Pro",r)
        self.assertNotIn("M5Attention",r)
        self.assertNotIn("compiledSiluProduct(",r)
        self.assertNotIn("OS_M5_",r)
        self.assertNotIn("@@",r)
        self.assertLess(r.index("try read.check()"),r.index("model.nextTokenLogits"))
        self.assertLess(r.index("$0.accepts(range"),r.index("try native.build("))
        self.assertIn("let pitch = creating && !last ? 2048 : (creating || matched > 0 ? 2560 : 32768)",r)
        self.assertEqual(r.count("MLX.Stream.gpu.synchronize()"),
                         self.parent[S["READER"]].decode().count("MLX.Stream.gpu.synchronize()"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--combined", type=Path)
    p.add_argument("--pbench", type=Path)
    args, rest = p.parse_known_args()
    HOST, PBENCH = args.combined,args.pbench
    if (HOST is None)!=(PBENCH is None):
        p.error("provide both source roots or neither")
    unittest.main(argv=[__file__, *rest])
