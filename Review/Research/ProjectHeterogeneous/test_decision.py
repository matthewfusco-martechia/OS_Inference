"""Pure arithmetic and archive tests. Optional --developer reads five SDK headers."""
from fractions import Fraction as F
from pathlib import Path
import runpy
import sys
import unittest

HERE=Path(__file__).resolve().parent
D=runpy.run_path(str(HERE/"decision.py"))
DEV=None
if "--developer" in sys.argv:
    i=sys.argv.index("--developer")
    DEV=Path(sys.argv[i+1])
    del sys.argv[i:i+2]


class TestDecision(unittest.TestCase):
    def test_coupled_widths_and_bytes(self):
        for n,w in ((8192,2048),(32704,2044)):
            for groups in range(1,8):
                roles=(640,128,128,640,2176,2176,640)
                self.assertTrue(all(c*groups%64==0 for c in roles))
                # Complete K extent for every individual projection, down last.
                weights=39*groups*sum(c*k for c,k in zip(roles,(5120,)*6+(17408,),strict=True))
                moves=[]
                history=0
                for start in range(0,n-1,w):
                    m=min(w,n-1-start)
                    q,k,v,o,g,u,y=(c*groups for c in roles)
                    moves.extend((m*(5120+q+k+v),m*(q+q)+(start+m)*(k+v),m*(5120+o),
                                  m*(5120+g+(u if n==8192 else 0)),m*(17408+y)))
                    history+=start*(k+v)
                a=D["traffic"](n,groups)
                self.assertEqual(a["joins"],39*len(moves))
                self.assertEqual(a["packed_private_bytes"],weights//2+weights//64*4)
                self.assertEqual(a["bf16_private_bytes"],2*weights)
                self.assertEqual(a["staged_bytes"],2*39*sum(moves))
                self.assertEqual(a["staged_max_one_join_bytes"],2*max(moves))
                self.assertEqual(a["attention_history_bytes"],2*39*history)
        for bad in ((8192,0),(32704,8),(8192,True),(4096,1)):
            self.assertRaises(ValueError,D["traffic"],*bad)

    def test_window(self):
        # Unequal role times. A side unit still needs to join at every boundary.
        self.assertEqual(D["charge"]([2,9],[7,4],F(1)),16)
        self.assertEqual(D["charge"]([2,9],[7,4],F(0)),22)
        self.assertEqual(D["charge"]([2,9],[7,4],F(3,4)),F(35,2))
        self.assertRaises(ValueError,D["charge"],[1],[1,2],1)
        self.assertRaises(ValueError,D["charge"],[1],[1],F(101,100))
        # At perfect overlap, a 10 TOP/s incumbent doing 10 TOP of work
        # requires another 10 TOP/s to halve its time.
        self.assertEqual(D["continuous"]([F(1)],[F(10)],F(1,2)),10000)
        self.assertIsNone(D["continuous"]([F(1)],[F(10)],0))
        self.assertEqual(D["continuous"]([F(1)],[F(10)],1),0)
        args=(8192,2,[F(1)]*5,[F(10)]*5)
        self.assertIsNone(D["evaluate"](*args,F(7,2),[F(1)]*5,us=0))
        good=D["evaluate"](*args,F(4),[F(1)]*5,us=0)
        self.assertEqual(good["minimum_tops"],3.125)
        self.assertEqual(good["overlap_needed_at_proxy_pct"],80)
        self.assertIsNone(D["evaluate"](*args,F(4),[F(1)]*5,us=0,gbps=1))

    def test_immutable_inputs_and_numerics(self):
        self.assertRaises(ValueError,D["FRT"]["read"],D["FRT"]["AC"],b"{}")
        self.assertRaises(ValueError,D["module"],HERE/"decision.py","0"*64)
        stub=D["OP"]["replay"]
        root=D["BANK"]/"matrix-plan-01/data"
        self.assertRaises(ValueError,stub,root,D["PLAN"],"f"*64)
        proof=D["cancellation"]()
        self.assertEqual(proof["ordered_scalar"],dict(fp32="3f800000",bf16="3f80"))
        self.assertEqual(proof["ordered_pairs"],dict(fp32="00000000",bf16="0000"))

    def test_archive(self):
        report=D["report"]()
        self.assertIs(report["dispatch_allowed"],False)
        for key in ("independent_resource_tops","measured_overlap","allocation_bound"):
            self.assertIsNone(report[key])
        for n,ideal,joined,staged in (
                ("8192",(4.684,34.902),(8.983,41.511),(17.209,63.243)),
                ("32704",(5.869,35.480),(8.915,41.056),(17.350,61.121))):
            data=report["lengths"][n]
            self.assertLess(data["matrix_k64_tops"],data["matrix_control_tops"])
            self.assertLess(data["hypothetical_second_at_gpu_rates"]["pct_below_original"],60)
            for i,case in enumerate(("original30","original60")):
                d=data["targets"][case]
                self.assertEqual(d["ideal_arbitrary_fraction_tops"],ideal[i])
                self.assertEqual(d["aliased"]["minimum_tops"],joined[i])
                self.assertEqual(d["copied"]["minimum_tops"],staged[i])
                self.assertEqual(d["aliased"]["groups"],(2,5)[i])
                self.assertGreater(d["copied"]["minimum_tops"],d["partial"]["minimum_tops"])
                self.assertGreater(d["partial"]["minimum_tops"],d["aliased"]["minimum_tops"])
                if case=="original60" or n=="32704":
                    self.assertLess(d["capacity_sensitivity"]["room_after_private_packed_copy_mib"],0)
                if case=="original60":
                    self.assertGreater(d["aliased"]["overlap_needed_at_proxy_pct"],100)

    @unittest.skipUnless(DEV,"optional static public SDK check")
    def test_public_headers_only(self):
        frameworks=DEV/"Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks"
        core=frameworks/"CoreML.framework/Headers"
        vec=frameworks/"Accelerate.framework/Frameworks/vecLib.framework/Headers/BNNS"
        sme=DEV/"Toolchains/XcodeDefault.xctoolchain/usr/lib/clang/21/include/arm_sme.h"
        for path,pin,names in (
            (sme,"47f2f45580ba3cc347c0989e8318438a4c1d07a12285198b0a9930e1d467698f",
             ("__arm_has_sme","svcntsw","svmopa_za32_bf16_m","svmopa_za32_f32_m","svst1_hor_za32")),
            (core/"MLMultiArray.h","732f4063b9466e93752bb76e68ad930ec957e41b3128e9743768d1179bc563c1",
             ("MLMultiArrayDataTypeFloat16","MLMultiArrayDataTypeFloat32")),
            (core/"MLModelConfiguration.h","20a2fe5ecf2576caab0d6e5f178df0effc360eadad641bc9ba14189655ac388e",
             ("MLComputeUnitsCPUAndNeuralEngine",)),
            (vec/"bnns.h","564f06b2b81c2c7ed3cc49a13cdf9a2a56667b9726034d230008e206f541e4ed",
             ("BNNSMatMulWorkspaceSize","BNNSMatMul(")),
            (vec/"bnns_constants.h","a1cb539208d047c6d8fa33b635c504f7747d698250ef8f3610823e20dcd917d3",
             ("BNNSDataTypeBFloat16",))):
            raw=path.read_bytes()
            self.assertEqual(D["sha256"](raw).hexdigest(),pin)
            for name in names:
                self.assertIn(name,raw.decode())


if __name__=="__main__":
    unittest.main()
