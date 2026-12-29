"""Source, challenge and wire tests. No compiler, model, SDK, private stage or device."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A = runpy.run_path(str(HERE/"stage.py"))
H = A["H"]
V = H["helper"](HERE.parent/"ProjectPairedPilot/verify.py",
    "33ea6d67b078a31acaa7bda46ccf5e52f86d826b3f488a3fe060635cb49611f5")
STAGE = "1ce215988c6b8dbecf8de61e8d69b541f70ea12395019d71e4d9b43af9624ffb"
EXPECTED = "ee6df9b1fc719cc6bbad16845bd2eb8bed26c826288eded269627a28e21887f8"
sha, encode, mock, review = A["digest"], A["encode"], A["mock"], V["review"]


def hash_row(slot, order, missing=None, original=False):
    """One synthetic private row for a fixed slot, across all planes and heads."""
    poison = (106+slot) if original or order=="ab" else (149-slot)
    h = sha256()
    for i in range(240):
        width = (64,4,4)[i%3]
        for j in range(8):
            row = bytearray([(i*7+j+slot) % 256])*width
            if missing and missing[:2] == (i,j):
                offset,bit = missing[2:]
                row[offset] ^= (row[offset] ^ poison) & (1<<bit)
            h.update(row)
    return h.hexdigest()


def fault_receipt(i,missed,old=False):
    e = mock(i)
    for b in e["branches"]:
        if len(b["ids"])==23:
            b["active_sha256"] = hash_row(b["slot"],e["order"],missed,old)
    return e


class Faults(unittest.TestCase):
    def test_original_can_miss_bit(self):
        # Same byte skipped in both dispatches. The prior all-orders poison
        # can survive the old digest check. The opposite BA canary cannot.
        for missing in [(0,0,0,0),(119,7,3,7),(237,7,63,1),(239,7,3,4)]:
            first = review(0,fault_receipt(0,missing,True))
            for i in [1,2,3]:
                review(i,fault_receipt(i,missing,True),first)
            first = review(0,fault_receipt(0,missing))
            for i in [1,3]:
                with self.assertRaisesRegex(ValueError,"active bytes differ"):
                    review(i,fault_receipt(i,missing),first)

    def test_orders_complete_write(self):
        baseline = review(0,fault_receipt(0,None))
        for i in range(1,10):
            r = review(i,fault_receipt(i,None),baseline)
            self.assertEqual(r["received_mask"],(3,3,0,2,1)[i//2])

    def test_held_equal_contents_insufficient(self):
        # Portable model of retained identity, not a Swift or alias test.
        class Array:
            def __init__(self,number):
                self.context = number
                self.data = b"unchanged"
        mapping,model = object(),object()
        banks = [[Array(240*s+i+1) for i in range(240)] for s in range(4)]
        held = tuple(tuple((a,a.context) for a in b) for b in banks)
        def verify(active,p,h):
            return (p is mapping and h is model and len(active)==4 and
                    all(len(b)==240 for b in active) and
                    all(a is t and t.context==ctx for b,pin in zip(active,held)
                        for a,(t,ctx) in zip(b,pin)))
        self.assertTrue(verify(banks,mapping,model))
        self.assertFalse(verify(banks,object(),model))
        self.assertFalse(verify(banks,mapping,object()))
        for i in range(4):
            changed = [b.copy() for b in banks]
            changed[i] = banks[i^2] # equal prepared / committed bytes
            self.assertEqual([a.data for a in banks[i]],[a.data for a in changed[i]])
            self.assertFalse(verify(changed,mapping,model))
            changed[i] = banks[i].copy()
            changed[i][0] = Array(banks[i][0].context) # reused handle, new object
            self.assertFalse(verify(changed,mapping,model))
            banks[i][-1].context += 1 # same object, changed handle
            self.assertFalse(verify(banks,mapping,model))
            banks[i][-1].context -= 1
        self.assertTrue(verify(banks,mapping,model))

    def test_wire_faults_and_reference(self):
        self.assertEqual(A["commands"](),V["commands"]())
        first = review(0,mock(0))
        counts = [0,0,0,0]
        for i in range(10):
            e = mock(i)
            r = review(i,e,first if i else None)
            self.assertEqual(r["seeds"],[23,17])
            allowed = (3,3,0,2,1)[i//2]
            self.assertEqual(r["final_ids"],[[18] if allowed&1 else [], [22] if allowed&2 else []])
            self.assertEqual(e["memory"],V["budget"]())
            counts[0] += sum(len(b["control_ids"]) for b in e["branches"])
            counts[1] += sum(len(b["ids"]) for b in e["branches"])
            counts[2] += e["counts"]["submitted"]
            counts[3] += e["counts"]["drained"]
        self.assertEqual(counts,[440,452,10,10])
        for i,mutate in [
            (1,lambda e:e["branches"][0].update(raw_ids=[])),
            (2,lambda e:e.update(raw_address=31)),
            (3,lambda e:e["branches"][0].update(held_sha256="e"*64)),
            (4,lambda e:e["counts"].update(submitted=1)),
            (5,lambda e:e["counts"].update(retries=1)),
            (6,lambda e:e["branches"][0]["ids"].append(18)),
            (7,lambda e:e["counts"].update(published=1)),
            (8,lambda e:e["branches"][1].update(active_tokens=8214)),
            (9,lambda e:e["counts"].update(returned=719)),
            (9,lambda e:e["counts"].update(unmapped=479)),
            (9,lambda e:e["counts"].update(staged_mask=1)),
        ]:
            e=mock(i)
            mutate(e)
            with self.assertRaises(ValueError):
                review(i,e,first)


class Overlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.parent = H["compose"]()
        cls.files, cls.meta = A["compose"]()

    def test_source_lineage_and_override_isolation(self):
        self.assertEqual(sha(encode(self.meta)),STAGE)
        self.assertEqual(self.meta["generated"],EXPECTED)
        self.assertEqual(sha(encode(self.parent)),A["PRIOR_STAGE"])
        self.assertEqual(H["compose"](),(self.old,self.parent))
        self.assertEqual(set(self.files),set(self.old))
        self.assertEqual({k for k in self.files if self.files[k]!=self.old[k]},
                         {A["CPP"],A["READER"],A["RECEIPT"]})
        self.assertFalse(self.meta["production"])
        self.assertEqual(self.meta["commands"],V["commands"]())
        for name, binding in [("check","compose"),("stage","check"),
                              ("build_receipt","check"),("build_receipt","validate_build")]:
            self.assertIs(A[name].__globals__[binding],A[binding])
            self.assertIs(H[name].__globals__[binding],H[binding])
        for fn,source in [("native",A["CPP"]),("reader",A["READER"])]:
            with self.assertRaises(ValueError):
                A[fn](self.old[source].decode()*2)
            with self.assertRaises(ValueError):
                A[fn](self.files[source].decode())

    def test_native_challenge_boundaries(self):
        original=self.old[A["CPP"]].decode()
        text=self.files[A["CPP"]].decode()
        self.assertIn("(0x6au + slot) ^ (reverse ? 0xffu : 0u)",text)
        self.assertEqual(text.count("poison(s,c.request.reverse)"),2)
        self.assertIn("active,poison(s,c.request.reverse),size-active",text)
        self.assertIn("const size_t pad=active+(c.receipt.drained ? stride(i) : 0)",text)
        self.assertIn("std::all_of(d+pad,d+size,[marker]",text)
        self.assertEqual(text.split("struct Controller")[1].split("bool osc_pair_copy")[0],
                         original.split("struct Controller")[1].split("bool osc_pair_copy")[0])
        self.assertEqual(text.split("bool osc_pair_run")[1].split("bool osc_pair_compare")[0],
                         original.split("bool osc_pair_run")[1].split("bool osc_pair_compare")[0])
        for slot in range(2):
            self.assertEqual((106+slot)^(149-slot),255)
            for i in range(240):
                w=(64,4,4)[i%3]
                for j in range(8):
                    start=(j*2560+2069)*w
                    end=(j+1)*2560*w
                    self.assertEqual(end-start-w,490*w)
                    self.assertLessEqual(end,8*2560*w)

    def test_custody_lifetime(self):
        source=self.files[A["READER"]].decode()
        original=self.old[A["READER"]].decode()
        self.assertEqual(source.split("#if OS_PROJECT_PAIRED_HOST")[0],
                         original.split("#if OS_PROJECT_PAIRED_HOST")[0])
        # No fresh MLX allocations, data views or transfers in the new guard.
        for token in ("MLXArray(",".asData(",".withUnsafeBytes","eval(",".digest("):
            self.assertEqual(source.count(token),original.count(token))
        actor=source.split("private final class PairedActor")[1].split("extension ProjectReader")[0]
        keys=("try lease.requireActive","try custody?()","guard valid(),","events[slot].append(id)")
        self.assertEqual([actor.index(k) for k in keys],sorted(actor.index(k) for k in keys))
        trial=source.split("func pairTrial(")[1]
        offset=0
        for k in ("try generate(","try enter(owner)","originalMapping = map","prior.append(",
                  "try enter(owner)","try admit(","try pairPrepare(","candidates.append(",
                  "try verifyCustody()", "checkPrivate(prior + candidates)", "actor.custody = verifyCustody",
                  "osc_pair_open(", "compare: false","try verifyCustody()", "osc_pair_run(",
                  "compare: true","try pairDigest(","let unmapped = osc_pair_close(",
                  "try verifyCustody()", "let counts:"):
            offset=trial.index(k,offset)+len(k)
        for k in ("t === original.tensors[i]","Self.identity(t) == handles[i]",
                  "p === originalMapping","p.owner === self.handle","currentGrant === lease",
                  "contexts.insert(","objects.insert(","actor.custody = nil"):
            self.assertIn(k,source)

    def test_release_inventory_and_replay(self):
        reference=A["release_reference"]()
        self.assertEqual(len(reference),20)
        self.assertEqual(sha(encode(reference)),A["RELEASE"])
        helper=self.files[A["RECEIPT"]].decode()
        self.assertIn(A["RELEASE"],helper)
        self.assertLess(helper.index("unreviewed Release objects"),helper.index('if when=="before"'))
        self.assertIn('before.read_bytes()==encode(inputs)',helper)
        doc=dict(schema=1,stage_sha256=STAGE,binary="a"*64,release=reference,
                 objects={name:sha(name.encode()) for name in A["OBJECTS"]},release_rechecked=True)
        self.assertEqual(A["validate_build"](doc,self.meta),doc)
        for key in reference:
            other=deepcopy(doc)
            other["release"][key]="b"*64 # well-formed but unreviewed
            H["validate_build"](other,self.meta)
            with self.assertRaisesRegex(ValueError,"unreviewed Release"):
                A["validate_build"](other,self.meta)
        for mutation in (lambda d:d.update(release_rechecked=False),
                         lambda d:d["release"].pop("MLX.o"),
                         lambda d:d["objects"].pop("Host.cpp.o")):
            other=deepcopy(doc)
            mutation(other)
            with self.assertRaises(ValueError):
                A["validate_build"](other,self.meta)
        for key in ("production","commands","files","stage","release_sha256"):
            stage=deepcopy(self.meta)
            stage[key]=True
            with self.assertRaises(ValueError):
                A["validate_build"](dict(doc,stage_sha256=sha(encode(stage))),stage)


if __name__=="__main__":
    unittest.main()
