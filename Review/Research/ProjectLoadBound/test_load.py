"""Only synthetic streams and public source. No model directory or process objects."""
import ast
from contextlib import ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"load.py"))
SIZES = [5354381380, 2953517136]
NAMES = L["SHARDS"]


def fake_inspector():
    """Use the exact inspect body with inert three-byte reads and test pins."""
    node, = (n for n in ast.parse(L["read"](L["INSPECT"])).body
             if isinstance(n, ast.FunctionDef) and n.name == "inspect")
    names = L["identity"]()[0]["order"]
    raw = {k: k.encode() for k in ["probe", *names]}
    for k, n in zip(NAMES, (16, 32)):
        raw[k] = n.to_bytes(8, "little") + b" "*(n+12)
    pins = {k: sha256(raw[k]).hexdigest() for k in names}
    ck = dict(order=names, inputs_sha256=pins, checkpoint_sha256="fake", binary_sha256=sha256(raw["probe"]).hexdigest())
    counts = {}

    class File(io.BytesIO):
        def __init__(self, key, _mode):
            super().__init__(raw[key])
            self.key = key

        def fileno(self):
            return self.key

        def read(self, n):
            data = super().read(min(n, 3))
            counts[self.key] = counts.get(self.key, 0) + len(data)
            return data

    class Leaf(str):
        def stat(self):
            return len(raw[self])

        def __truediv__(self, name):
            return Leaf(name)

    stub = SimpleNamespace(O_RDONLY=0, O_NONBLOCK=0, O_CLOEXEC=0, open=lambda leaf, flags: leaf,
                           fdopen=File, fstat=Leaf.stat)
    env = dict(os=stub, stamp=lambda n: n, ORDER=names, INPUTS=pins, ExitStack=ExitStack,
               registration=lambda digest: dict(ck, binary_sha256=digest), sha256=sha256,
               check=L["check"])
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<pinned inspect>", "exec"), env)
    sizes = [len(raw[k]) for k in NAMES]
    lease, scan = L["_tap"](env, ck, sizes)
    # The original descriptor observer creates a second set of globals for
    # registration and ExitStack. Verify that this preserves the hash tap.
    register = runpy.run_path(str(HERE.parent/"ProjectBoundedRoute/route.py"))
    nested = register["_bind"](lease["inspect"], ExitStack=ExitStack, registration=env["registration"])
    receipt = dict(dispatch_allowed=False, checkpoint="fake", whole_process_bound_bytes=None,
                   plan=L["PINS"][L["PLAN"]], shard_bytes=sizes)

    def observer():
        if nested(Leaf(""), Leaf("probe")) != ck:
            raise ValueError("probe identity")
        return receipt.copy()
    return raw, counts, observer, scan


def synthetic_layout(overlap):
    """Virtual offsets only. JSON for all tensor descriptors fits the two header lengths."""
    weights = L["required"]()
    need = L["nbytes"]
    available = SIZES[0] - 8 - 13960
    inventory = []
    for name, shape in sorted(weights.items(), key=lambda p: -need(p[1])):
        slot = int(available < need(shape))
        inventory.append((slot, name, shape))
        if slot == 0:
            available -= need(shape)
    used, records, header = [0, 0], [], [{}, {}]
    for slot, name, shape in reversed(inventory):
        rows, cols, packed = shape
        start = 0 if overlap else used[slot]
        end = start + need(shape)
        used[slot] = max(used[slot], end)
        header[slot][name] = dict(dtype="U32" if packed else "BF16",
                                  shape=[rows, cols] if cols else [rows], data_offsets=[start, end])
        records.append((name, slot, start, *shape))
    lengths = [100_000_000]*2 if overlap else [size-u-8 for size, u in zip(SIZES, used)]
    for i, n in enumerate(lengths):
        if len(json.dumps(header[i], separators=(",", ":")).encode()) > n or 8+n+used[i] > SIZES[i]:
            raise AssertionError("invalid virtual fixture")
    return lengths, [(name, slot, 8+lengths[slot]+start, *shape) for name, slot, start, *shape in records]


class Tests(unittest.TestCase):
    def test_stream_tap(self):
        raw, counts, observe, scan = fake_inspector()
        receipt, info = scan(observe)
        self.assertEqual(info["header_copy_requests"], 48)
        self.assertEqual(info["no_release_input_sum"], 48+len(raw[L["INDEX"]])+2*len(raw[L["CONFIG"]]))
        self.assertFalse(info["dispatch_allowed"])
        self.assertEqual(counts, {k: len(v) for k, v in raw.items()})
        self.assertEqual(scan(observe), (receipt, info))
        self.assertEqual(counts, {k: 2*len(v) for k, v in raw.items()})
        with self.assertRaisesRegex(ValueError, "interrupted"):
            scan(observe)

    def test_same_prefix_changed_payload(self):
        raw, _, observe, scan = fake_inspector()
        scan(observe)
        k = NAMES[0]
        raw[k] = raw[k][:-1]+b"!"
        with self.assertRaisesRegex(ValueError, "changed input"):
            scan(observe)

    def test_does_not_authorize(self):
        for edit in (dict(dispatch_allowed=True), dict(shard_bytes=[10,10]),
                     dict(checkpoint="other"), dict(whole_process_bound_bytes=42)):
            _, _, observe, scan = fake_inspector()
            with self.assertRaisesRegex(ValueError, "scan identity"):
                scan(lambda: dict(observe(), **edit))
        _, _, observe, scan = fake_inspector()
        scan(observe)
        with self.assertRaisesRegex(ValueError, "changed postflight"):
            scan(lambda: dict(observe(), ticket=1))

    def test_interrupted(self):
        _, _, observe, scan = fake_inspector()
        def fail():
            observe()
            raise ValueError("descriptor swap")
        with self.assertRaisesRegex(ValueError, "descriptor swap"):
            scan(fail)
        with self.assertRaisesRegex(ValueError, "interrupted"):
            scan(observe)
        _, _, _, scan = fake_inspector()
        with self.assertRaisesRegex(ValueError, "missing input"):
            scan(lambda: {})

    def test_caps(self):
        for invalid in (0, True, None, -1, 100_000_001, 2**64-1):
            with self.assertRaises(ValueError):
                L["payload"](SIZES, [2, invalid], 50, 40)
        with self.assertRaises(ValueError):
            L["payload"]([32, 300], [25, 100], 16, 15)
        with self.assertRaises(ValueError):
            L["payload"](SIZES, [8, 8], 1+2**21, 10)

    def test_disjoint_and_overlap(self):
        headers, records = synthetic_layout(False)
        self.assertEqual(len(records), 1007)
        self.assertEqual(sum(headers), 114820)
        self.assertEqual(L["audit_views"](SIZES, headers, records), sum(headers))
        huge, collision = synthetic_layout(True)
        self.assertEqual(sum(huge), 200000000)
        # Every shape, word alignment and individual bound succeeds first.
        with self.assertRaisesRegex(ValueError, "overlapping tensors"):
            L["audit_views"](SIZES, huge, collision)

    def test_descriptor_errors(self):
        h, rows = synthetic_layout(False)
        for descriptors in (rows[1:], rows+[rows[-1]], [r for r in rows if not r[0].startswith("lm_head.")]):
            with self.assertRaises(ValueError):
                L["audit_views"](SIZES, h, descriptors)
        for i, change in ((1, 2), (1, True), (2, 0), (2, rows[0][2]+1),
                          (2, SIZES[0]), (3, 131072), (5, 0)):
            r = list(rows[0])
            r[i] = change
            with self.assertRaises(ValueError):
                L["audit_views"](SIZES, h, [r]+rows[1:])

    def test_public(self):
        result = L["report"]()
        self.assertEqual(result, json.loads((HERE/"report.json").read_bytes()))
        self.assertIsNone(result["actual_header_sizes"])
        self.assertFalse(result["dispatch_allowed"] or result["ac_binary_equivalence_attested"])
        meta = result["reviewed_source_with_bounded_metadata"]
        self.assertEqual(meta["no_release_input_sum"], 206291456)
        copy = result["conditional_untied_layout"]
        self.assertEqual(copy["one_copy_bytes"], 8307783680)
        self.assertGreater(copy["mapping_plus_one_full_copy"], 12<<30)
        with self.assertRaisesRegex(ValueError, "foreign checkpoint"):
            L["tapped_data"](dict(plan=dict(checkpoint={})))


if __name__ == "__main__":
    unittest.main()
