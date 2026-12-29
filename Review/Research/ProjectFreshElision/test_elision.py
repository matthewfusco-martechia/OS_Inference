"""No model, native imports, generated inputs or third-party packages."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

E=SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('elision.py'))))


class Elision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=E.inputs()

    def test_collision_and_live_precision(self):
        x=E.examples()
        self.assertTrue(x['sample_tags_equal'])
        self.assertEqual(x['representatives'], [0,1])
        self.assertEqual(x['inverse'], [0,1,0,0,1])
        self.assertEqual(x['same_affine_group_codes'], [14,14])
        self.assertEqual(x['dot_bf16'], ['3f80','3f81'])
        self.assertEqual(x['attention_on_repeated_T'], [1,0])

    def test_signed_zero_roundtrip_and_rejection(self):
        plus=(0,)*17408
        minus=plus[:-1]+(0x8000,)
        rows=[plus,plus,minus,plus,minus]
        idx,inv=E.compact(rows)
        self.assertEqual(idx,[0,2])
        self.assertEqual([rows[idx[i]] for i in inv],rows)
        for w in [False,-1,65536,0x7f80,0xff80,0x7f81,0xffff]:
            with self.assertRaises(ValueError):
                E.compact([plus,plus[:-1]+(w,)])

    def test_tail_and_stripe_rounding(self):
        for m in [2048,2047,2044,2043]:
            self.assertEqual(E.tiles(m,m,64),0)
            self.assertEqual(E.tiles(m,1985,64),0)
            self.assertEqual(E.tiles(m,1984,64),1)
            self.assertEqual(E.tiles(m,1920,64),2)
            self.assertEqual(E.tiles(m,1793,256),0)
            self.assertEqual(E.tiles(m,1792,256),4)
            self.assertEqual(E.tiles(m,1,256),28)
            self.assertEqual(E.tiles(m,1,64),31)
        for a in [(2048,0,64),(2044,2045,64),(0,1,64),(2048,True,64),(2043,1,32)]:
            with self.assertRaises(ValueError):
                E.tiles(*a)

    def test_census_and_nonuniform_multiplicity(self):
        n=8192
        rows=self.data[E.GPU.format(n)]['rows']
        census=[(*k,m,m) for k,m in E.sites(n).items()]
        self.assertEqual(E.upper(n,rows,census,64),0)
        # One pair of rows saves no tile. A class with 65 instead of
        # two members removes a full tile from gate/up and its activation.
        for distinct,credit in [(2047,0),(1984,1)]:
            i=census.index((0,0,7,2048,2048))
            trial=census.copy()
            trial[i]=(0,0,7,2048,distinct)
            duration=sum(r[8]-r[7] for r in rows if r[0]==r[1]==0 and r[2] in (7,8))
            self.assertEqual(E.upper(n,rows,trial,64),duration*credit/32)
        for trial in [census[:-1],census+[census[0]],census[:-1]+[(3,38,9,2048,2047)]]:
            with self.assertRaises(ValueError):
                E.upper(n,rows,trial,64)
        with self.assertRaises(ValueError):
            E.upper(n,rows[:-1],census,64)

    def test_decision(self):
        for n,missing,all_tiles,ffn_tiles in [(8192,1,[2,5,20],[2,6,24]),
                                              (32704,65,[2,9,28],[2,11,None])]:
            x=E.analyze(self.data,n)
            self.assertEqual(sum(x['live_counts']),n-1)
            self.assertEqual(x['dense_padding'],missing)
            self.assertLess(x['first_input_and_qkv_max_pct'],1.1)
            self.assertLess(x['if_first_qkv_one_others_1921_tags_pct']['64'],3)
            for name,expect in [('all_projections_and_activation',all_tiles),('full_ffn',ffn_tiles)]:
                self.assertEqual(x[name]['required_tiles'],[[i,i] for i in expect])
            self.assertLess(x['locality_ab_ba_pct'][1],0)


if __name__=='__main__':
    unittest.main()
