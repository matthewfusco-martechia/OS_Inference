"""Portable, synthetic schedule tests. Never opens a private shader or reader."""
from pathlib import Path
import itertools
import runpy
import struct
import unittest
from unittest import mock

C = runpy.run_path(str(Path(__file__).resolve().with_name("check.py")))
N = C["native"]


def spine(fused):
    """Minimal structural double. Arithmetic bodies here are intentionally opaque."""
    name = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    step = "32" if fused else "BN"
    off = " + panel_offset" if fused else ""
    finish = N["STORE"]
    if fused:
        code=N["read"](N["S"]+"m5_unified_fusion_source.py",N["PINS"][N["S"]+"m5_unified_fusion_source.py"])
        finish=N["assigned"](code,"EPILOGUE").rstrip()[:-2]
    return """template <opaque>
METAL_FUNC void """+name+"""(
    device U* y,
    opaque) {
  const int y_col = tid.x * """+step+""";
  loader_w_t loader_w(w + y_col * K_w, scale + y_col * K_g, bias + y_col * K_g,
      simd_lid);
"""+N["DECL"]+"""
  Dtile.clear();
  loader_w.fetch(0);
  loader_w.store(Ws"""+off+""");
  """+N["BARRIER"]+"""
"""+N["LOOP"]+"""
    if (more) loader_w.fetch(k + BK);
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      a_next[s][m][0] = read0(kn);
      a_next[s][m][1] = read1(kn);
      const threadgroup T* ws = Ws + (it & 1) * tile_size + 1;
      for (short j = 0; j < BN / 16; j += 2)
          BaseNAXFrag::mma(Dtile, a_cur[s][m][1][c], ws, metal::bool_constant<true>{});
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < 4; s++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size"""+off+""");
    }
    """+N["BARRIER"]+"""
  }
  if (rows <= 0) { return; }
"""+N["YS"]+"\n"+finish+"\n}"


class Check(unittest.TestCase):
    def test_every_consecutive_M_partition(self):
        for n in (8192,32704):
            r=C["windows"](n)
            count=0
            for cuts in itertools.product((0,1),repeat=len(r)-1):
                total=part=0
                for width,cut in zip(r,(*cuts,1)):
                    part+=width
                    if cut:
                        total+=(part+63)//64
                        part=0
                count+=1
                self.assertEqual(total,128 if n==8192 else 511+int(any(cuts)))
            self.assertEqual(count,1<<(len(r)-1))
            self.assertEqual(C["widened"](r,len(r)),128 if n==8192 else 511)

    def test_all_output_owners(self):
        for n in (8192,32704):
            for m in set(C["windows"](n)):
                roles=[0,2,3,4,5,6] if n==32704 else range(7)
                self.assertEqual(sum(C["ownership"](n,m,i) for i in roles),13056)
                self.assertEqual(C["dispatch"](n,m,0)[2],32 if n==32704 else 64)
                self.assertEqual([i for i in roles if not C["dispatch"](n,m,i)[3]],
                                 [4] if n==32704 else [3])
        for args in [(8192,2044,1),(32704,2043,1),(8192,2047,7),(8192,2048,True),
                     (32704,2045,2),(8192,8191,3),(16384,2048,1)]:
            self.assertRaises(ValueError,C["dispatch"],*args)

    def test_lane_coverage_ragged(self):
        # Pinned lane proof for the unmodified vector fetch. Each clamped
        # source word may be read, but no clamped row may be stored.
        path="Research/ProjectPromptOverlap/budget.py"
        N["read"](path,"00ea1a5b2642d4e8a7e10cb208b829d5e77a0f89126b4c127cf494fcad283127")
        coverage=runpy.run_path(str(N["ROOT"]/path))["coverage"]
        self.assertEqual([coverage(m) for m in [2048,2047,2044,2043]],[0,16,64,80])

    def test_opaque_K16_stream(self):
        for k in (5120,17408):
            ev=list(C["schedule"](k))
            self.assertEqual(ev.count(("sync",)),1+2*k//64)
            self.assertEqual(C["verify"](k,ev),[list(range(0,k,16))]*2)
            for pivot in (("sync",),("consume",1,0),("write",1,0),("move",)):
                bad=ev.copy()
                bad.remove(pivot)
                self.assertRaises(ValueError,C["verify"],k,bad)
            bad=ev.copy()
            i=bad.index(("consume",0,0))
            bad[i],bad[i+1]=bad[i+1],bad[i]
            self.assertRaisesRegex(ValueError,"K16",C["verify"],k,bad)
            bad=ev.copy()
            bad.remove(("move",))
            bad.insert(bad.index(("consume",1,0)),("move",))
            self.assertRaises(ValueError,C["verify"],k,bad)
            bad=ev.copy()
            i=bad.index(("write",1,0))
            bad[i]=("write",0,0)
            self.assertRaisesRegex(ValueError,"hazard",C["verify"],k,bad)

    def test_synchronized_barriers(self):
        ev=list(C["schedule"](5120))
        # Missing either transition between successive waves breaks every-lane ownership.
        for i in [i for i,e in enumerate(ev) if e==("sync",)][1:3]:
            self.assertRaises(ValueError,C["verify"],5120,ev[:i]+ev[i+1:])

    def test_first_dependency(self):
        # One exact nonzero term on the peer up plane. A prematurely moved
        # X at K16=0 differs before the gate can conceal the incorrect value.
        word=lambda v:struct.pack("<f",v)
        x=[1]+[0]*63+[2]+[0]*63
        up=lambda base: x[base]*(8*.125)
        self.assertNotEqual(word(up(0)),word(up(64)))
        self.assertEqual(word(0*up(0)),word(0*up(64)))
        self.assertNotEqual(word(-0.),word(0.))
        # Merging live KV across a chunk boundary is not legal. A group
        # with [-8,7], unit spacing and interior .25 rounds to zero there.
        live=.25
        restored=round(live+8)-8
        self.assertNotEqual(word(live*.5),word(restored*.5))

    def test_source_contract(self):
        _,_,observer=N["controls"]()
        for fused,step in ((False,"BN"),(True,"32")):
            old=spine(fused)
            out=N["helper"](old,fused)
            tap=N["helper"](old,fused,observer if fused else "fp")
            self.assertEqual(tap.count("threadgroup_barrier("),3)
            self.assertEqual(out.count("BaseNAXFrag::mma("),2)
            self.assertEqual(tap.count("gateAudit.store_rows" if fused else "fpRows +"),2)
            self.assertEqual(out.count("metal::precise::exp"),2*int(fused))
            self.assertEqual(out.count("a_next[s][m][0] = read0(kn)"),1)
            self.assertIn("y += "+step+";",tap)
            self.assertIn("loader_peer(w + (y_col + "+step+")",out)
            self.assertLess(tap.index("mma(Dpeer"),tap.index("= a_next[s]"))
            self.assertLess(tap.rindex(N["BARRIER"]),tap.index("return;"))
            if fused:
                self.assertIn("Dpeer.frag_at(0, f + 2)",tap)
                self.assertEqual(tap.count("panel_offset"),3)
                self.assertIn("* N + (y_col + 32)",tap)
            for mutation in ("Dtile.clear();",N["BARRIER"],"bias + y_col","a_cur[s][m][1][c]"):
                self.assertRaises(ValueError,N["helper"],old.replace(mutation,"stale",1),fused)

    def test_swift_and_rejections(self):
        files=N["wrappers"]()
        self.assertEqual(len(files),4)
        for name,body in files.items():
            if "Fusion" in name:
                self.assertIn(b"n / 64 * 128",body)
                self.assertIn(b"uint(gateCodes_shape[0]) / 64u",body)
                self.assertIn(b"[2044, 2043].contains",body)
            else:
                self.assertIn(b"n / 128 * tile.threads",body)
                self.assertIn(b"uint(codes_shape[0]) / 128u",body)
                self.assertNotIn(b"nax128",body)
            self.assertIn(b"rhsTiles[2 * 64 * 72]",body)
            self.assertEqual(b".float32" in body,"Tap" in name)
        for bad in ({},{k:b"unknown" for k in N["INPUTS"]}):
            self.assertRaises(ValueError,C["checked_render"],bad)
        with mock.patch.dict(N,compose=lambda inputs:{**files,"TwinSource.swift":b"not real"}):
            self.assertRaisesRegex(ValueError,"composition",C["checked_render"],{})

    def test_accounting(self):
        rows=C["review"]()["lengths"]
        for n,r in rows.items():
            blocks=39*len(C["windows"](int(n)))
            self.assertEqual(r["logical_X_bytes_avoided"],blocks*2048*330301440//64)
            self.assertEqual(r["unchanged_K64_RHS_visits_per_block"],2580480)
            self.assertGreater(r["goals"]["original_60"]["exposed_X_fraction"],1)
            self.assertLess(r["projection_hot_proxy_current_pct"],3)
        self.assertLess(rows["8192"]["full_window_GU_plus_FP32_taps"],12<<30)
        self.assertGreater(rows["32704"]["full_window_GU_plus_FP32_taps"],12<<30)
        self.assertEqual(rows["32704"]["M_by_max_chunks"],[512]*15+[511])

    def test_whole_wait_veto(self):
        clock=C["veto_wait"]
        def panel(ns=(97,97,97,97)):
            return [(case,order,100,t) for case,order,t in zip(
                ("dictionary","logbook","dictionary","logbook"),("AB","BA","BA","AB"),ns)]
        cases={8192:panel(),32704:panel()}
        self.assertEqual(clock(cases),[])
        cases[32704]=panel((97,97,97,98))
        self.assertIn((32704,"3%"),clock(cases))
        cases[32704]=panel((80,105,95,80))
        self.assertEqual(clock(cases),[(32704,"BA")])
        cases[32704]=panel((80,92,80,110))
        self.assertEqual(clock(cases),[(32704,"logbook")])
        self.assertRaises(ValueError,clock,{8192:panel()})
        for bad in (panel()[:-1],panel()[::-1],panel((94,True,91,90))):
            self.assertRaises(ValueError,clock,{8192:panel(),32704:bad})


if __name__=="__main__":
    unittest.main()
