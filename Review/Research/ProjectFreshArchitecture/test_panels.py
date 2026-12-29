"""CPU address arithmetic on synthetic groups plus an offline calculation."""
from pathlib import Path
import runpy
import unittest

P = runpy.run_path(str(Path(__file__).with_name("panels.py")))


class Panels(unittest.TestCase):
    def test_one_tile_inverse_and_guards(self):
        for k,n in set(P["roles"]().values()):
            for fused in ((False,True) if n == 17408 else (False,)):
                width = 32 if fused else 64
                for panel, group in ((0,0),(7,17),(n//width-1,k//64-1)):
                    base = (panel*(k//64)+group)*2304
                    slots = P["mapping"](k,n,panel,group,fused)
                    seen = set()
                    for i,(src,idx,c,m) in enumerate(slots):
                        row,g = divmod(idx,k//64)
                        self.assertEqual((src,row,g), (int(fused and i>=32),panel*width+i%width,group))
                        self.assertEqual(c%16,0)
                        self.assertEqual(m%4,0)
                        self.assertEqual(divmod(c-base,32), (i,0))
                        self.assertEqual(divmod(m-base-2048,4), (i,0))
                        seen.update(range(c,c+32))
                        seen.update(range(m,m+4))
                    self.assertEqual(len(slots),64)
                    self.assertEqual(seen,set(range(base,base+2304)))
                    self.assertLessEqual(base+2304,k*n*9//16*(1+fused))
                for a,b in ((-1,0),(0,-1),(n//width,0),(0,k//64)):
                    self.assertRaises(ValueError, P["mapping"], k,n,a,b,fused)
        self.assertRaises(ValueError, P["mapping"], 17408,5120,0,0,True)

    def test_footprint_and_thresholds(self):
        result = P["report"]()
        for name, r in result["address_regions_128B_original_vs_packed"].items():
            self.assertEqual(r["first_group"], [192,18])
            self.assertEqual(r["whole_k"], [4896,4896] if name=="down" else [1440,1440])
        for size,mult,max_layers,threshold in (("8192",4,14,3.71016),("32704",16,6,4.98953)):
            v = result["lengths"][size]
            f = v["ffn_projections"]
            self.assertEqual(f["coefficients"],3*5120*17408)
            self.assertEqual(f["layer_bytes"],150405120)
            r = v["all_projections"]
            self.assertEqual(r["tiles"],80640)
            self.assertEqual(r["layer_bytes"],185794560)
            self.assertEqual(r["all_bytes"],7245987840)
            self.assertEqual(r["per_chunk_pack_read_write_bytes"],14491975680*mult)
            self.assertEqual(r["duplicate_layers_at_most"],max_layers)
            self.assertFalse(r["fits_second_copy"])
            self.assertAlmostEqual(r["cases"]["exclusive"]["required_stage_cut_pct"],threshold,places=5)
            for scope in (r,f):
                self.assertLess(scope["cases"]["exclusive"]["free_pack_proxy_saved_pct"],3)
                self.assertIsNone(scope["cases"]["exclusive"]["once_pack_logical_gbps_if_exposed"])
                self.assertGreater(scope["proxy_s"],scope["cases"]["inclusive"]["transferred_s"]-v["need_30_s"])


if __name__ == "__main__":
    unittest.main()
