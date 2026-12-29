"""CPU-only regressions. The optional source check reads the pinned v9 checkout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy
import unittest


HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"pitch.py"))
geometry, bank, intervals, bill = (P[k] for k in ("geometry","bank","copied_intervals","retirement_bill"))
M = 1 << 20
PAGE = 16384

parser = ArgumentParser(add_help=False)
parser.add_argument("--parent", type=Path)
args, rest = parser.parse_known_args()


def example():
    identity = (11, 12, 13, 14, 15, 2, 30660, 16352, 2303, 23, 24, 25, 26)
    old = tuple(range(1, 241))
    new = tuple(range(300, 380))
    returns = tuple((i, key) for i,key in enumerate(old) if i%6 in (0,3))
    return dict(expected=identity, current=identity, old=old, new=new, returned=returns,
                ack=(identity, old, new, 100*M, 16), authorized=True, drained=True, active_equal=True)


class Pitch(unittest.TestCase):
    def test_pinned_panels(self):
        v = P["assessment"]()
        self.assertEqual(v, json.loads((HERE/"report.json").read_bytes()))
        self.assertEqual(v["observed"]["g64_observed_b"], 2430*M)
        self.assertEqual(v["observed"]["k32_inventory_pitches"], [30720,2560,2560,512])
        self.assertFalse(v["observed"]["k32_restore_observed"] or v["dispatch_allowed"] or v["credit_granted"])
        self.assertIsNone(v["process_bound"])

    def test_extent_and_head_alignment(self):
        for pitch, pages in ((16384, (512,64,64,512,32,32)), (16896, (528,66,66,528,33,33)),
                             (16416, (513,65,65,513,33,33)), (2560, (80,10,10,80,5,5)),
                             (2304, (72,9,9,72,5,5))):
            layout = geometry(pitch)
            self.assertEqual([x["alignment_rows"] for x in layout], [32,256,256,32,512,512])
            for x, count in zip(layout, pages, strict=True):
                self.assertEqual(x["whole_plane"], count*PAGE)
                self.assertEqual(x["payload"], pitch*8*x["width"])
                self.assertEqual(x["native_extent_aligned"], x["payload"]%PAGE==0)
                self.assertLess(x["whole_plane"]-x["payload"], PAGE)
                self.assertGreaterEqual(x["individually_mapped_heads"], x["whole_plane"])
        self.assertEqual([i for i,x in enumerate(geometry(2304)) if not x["native_extent_aligned"]], [4,5])
        self.assertEqual([i for i,x in enumerate(geometry(16416)) if not x["native_extent_aligned"]], [1,2,4,5])
        self.assertEqual(bank(2304,basis="whole_plane")-bank(2304,basis="payload"), 80*8192)

    def test_balances(self):
        q = P["assessment"]()["hypothetical_k32"]
        self.assertEqual(q["a"], 783*M+3*M//4)
        self.assertEqual(q["b"], q["a"])
        self.assertEqual(q["ticket"], q["future_ticket"])
        self.assertEqual(q["ticket"], 2560*48640)
        self.assertEqual(q["b_original"]["bytes"], 2565*M)
        self.assertEqual(q["edited_without_fit"]["bytes"], 3230*M)
        self.assertEqual(q["b_if_every_head_mapped"]["bytes"], 2620*M)
        self.assertEqual(q["b_code_only_tight_new_shader"]["remaining"], 55*M//4)
        self.assertEqual(q["b_by_plane_lower_bound"]["remaining"], 15*M)
        # Discarding padding by charging only the active chat payload invents
        # room past the actual logical reserve, even when its IDs are known.
        self.assertLess(q["b_original"]["bytes"]-q["ticket"]+q["active_chat"], 2560*M)
        self.assertFalse(q["b_original"]["within_kv"])

    def test_copy_barrier(self):
        q = P["migration"](P["CODES"])
        self.assertEqual(q["planes"], 80)
        self.assertEqual(q["copy_active_bytes"], 80*8*2303*64)
        self.assertEqual(q["unused_new_bytes"], 80*8*64)
        self.assertEqual(q["old_and_new_before_b"]["bytes"], 7485*M//4)
        self.assertEqual(q["b_while_unsettled"]["bytes"], 2655*M)
        self.assertEqual(q["b_after_independent_retirement"]["bytes"], 2555*M)
        self.assertFalse(q["a_replacement_after_b"]["within_kv"])
        # One incomplete plane still prevents releasing the whole bank.
        x = example()
        for returns in ((), x["returned"][:-1], x["returned"]):
            self.assertEqual(bill(**dict(x, returned=returns, ack=None))["b"]["bytes"], 2655*M)
        result = bill(**dict(x, returned=x["returned"][::-1]))
        self.assertEqual(result["b"]["bytes"], 2555*M)
        self.assertFalse(result["credit_granted"])
        b = P["budget"]
        self.assertTrue(b(2555*M,2555*M)["within_kv"])
        self.assertFalse(b(2555*M,2555*M-1)["within_kv"])

    def test_invalid_ack_or_custody(self):
        x = example()
        key, ids, new, amount, epoch = x["ack"]
        returns = x["returned"]
        for problem in (dict(drained=False), dict(authorized=False), dict(authorized=1),
                        dict(active_equal=False), dict(returned=returns[:-1]), dict(returned=returns+returns[:1]),
                        dict(returned=returns[:-1]+((1,ids[1]),)), dict(returned=((0,ids[3]),)+returns[1:]),
                        dict(new=(ids[1],)+new[1:]), dict(ack=(key,ids,new,amount,epoch-1)),
                        dict(ack=(key,ids,new,amount-1,epoch)), dict(ack=(key,ids,new[::-1],amount,epoch))):
            result = bill(**dict(x, **problem))
            self.assertEqual(result["outcome"], "quarantine")
            self.assertFalse(result["b"]["within_kv"])
        for i in range(len(key)):
            revised = key[:i]+(key[i]+1,)+key[i+1:]
            self.assertEqual(bill(**dict(x, current=revised))["outcome"], "quarantine")
            self.assertEqual(bill(**dict(x, ack=(revised,ids,new,amount,epoch)))["outcome"], "quarantine")

    def test_one_physical_code_plane(self):
        # No model bytes. Distinct head sentinels catch flattening and stale strides.
        old = bytearray([255])*(2560*8*64)
        compact = bytearray(2304*8*64)
        for h in range(8):
            s = h*2560*64
            old[s:s+2303*64] = bytes([h+1])*(2303*64)
        for s, d, count in intervals(2560,2304,2303,64):
            compact[d:d+count] = old[s:s+count]
        for h in range(8):
            d = h*2304*64
            self.assertEqual(compact[d:d+2303*64],bytes([h+1])*(2303*64))
            self.assertEqual(compact[d+2303*64:d+2304*64],bytes(64))
        with self.assertRaises(ValueError):
            intervals(2560,2303,2303,64)

    def test_dual_v_metadata(self):
        q = P["assessment"]()["hypothetical_k32"]["dual_v_metadata"]
        self.assertEqual(q["extra"], 80*81920)
        self.assertEqual(q["chat_main"], 215*M//2)
        self.assertEqual(q["during_a"]["bytes"], 3325*M//2)
        self.assertEqual(q["b_no_release_credit"]["remaining"], 0)
        self.assertFalse(P["budget"](q["b_no_release_credit"]["bytes"]+1)["within_kv"])
        self.assertEqual(q["b_after_return"]["remaining"], 25*M//4)
        # The final *written* row is 2302 even when two steps are queued.
        block = bytearray(81920)
        for h in range(8):
            for step in range(255):
                p = 4*(2304*h+2048+step)
                block[p:p+4] = (step+1).to_bytes(4, "little")
            end = 4*2304*(h+1)
            self.assertEqual(block[end-8:end], (255).to_bytes(8, "little"))
        self.assertEqual(block[73728:], bytes(8192))

    @unittest.skipUnless(args.parent, "optional pinned reader source")
    def test_pinned_reader(self):
        pins = {
            "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift":
                "673ebf8add472360f920510c79bb5da7e217a1a1b4723b42c3d3b856be77d92c",
            "Sources/OscillaEngine/ProjectBudget.cpp":
                "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
            "Sources/OscillaEngine/ProjectPrefix.cpp":
                "df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
            "Sources/OscillaEngine/Engine.cpp":
                "855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
            "Sources/OscillaEngine/Metal/MetalBackend.mm":
                "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
            "Research/ProjectSession/AppleArchive.swift":
                "5686283f89aecf5d484c731b7c82386de571d72a2112dc072e040d3ff00026a1",
        }
        for name, pin in pins.items():
            self.assertEqual(sha256((args.parent/name).read_bytes()).hexdigest(), pin)
        r = (args.parent/next(iter(pins))).read_text()
        self.assertEqual(r.count("branches[agent]"),3)
        self.assertNotIn("branches[",r.split("private func generateLocked(")[1].split("branches[agent] = branch")[0])
        self.assertIn("let tail = try ProjectTail(project: mapping", r)
        self.assertIn("let digest = try branch.digest", r)


if __name__ == "__main__":
    unittest.main(argv=["test_pitch", *rest])
