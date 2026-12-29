"""Only archived public aggregates, CPU arithmetic and invented intervals."""
from fractions import Fraction as F
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

M = runpy.run_path(str(Path(__file__).with_name("plan.py")))


def command(chunk,role,begin,end):
    return [chunk,0,role,2048,0,0,0,begin,end]


class TestPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=M["report"]()

    def test_overlap(self):
        part=M["partitions"]([command(0,4,0,3),command(1,7,2,9),command(1,5,6,10),
                              command(1,1,7,8),command(2,7,10,11)])
        self.assertEqual(sum(part.values()),11)
        self.assertEqual(M["fraction"](part,11,{4,5,7},True),(F(7,11),F(9,11)))
        self.assertEqual(M["fraction"](part,11,{4,5,7}),(F(10,11),F(1)))
        with self.assertRaises(ValueError):M["partitions"]([command(1,7,8,7)])

    def test_finite(self):
        speed=M["speed"]
        self.assertIsNone(speed(F(1,2),F(1,2)))
        self.assertIsNone(speed(F(1,3),F(1,2)))
        self.assertEqual(speed(F(1,2),F(1,4)),2)
        self.assertEqual(speed(F(3,4),F(1,4)),F(3,2))
        with self.assertRaises(ValueError):speed(F(17,16),F(1,2))

    def test_all_roles(self):
        search=self.r["minimum_common_x_by_role_count"]
        self.assertIsNone(search["original60"]["1"])
        self.assertEqual(search["original30"]["2"]["roles"],["attention","gate_up"])
        self.assertEqual(search["original60"]["3"]["common_x"],2.759546)
        self.assertGreater(search["original60"]["4"]["common_x"],2.25)
        self.assertLess(search["original60"]["5"]["common_x"],2.25)
        self.assertIs(self.r["dispatch"],False)
        self.assertIs(self.r["measured_candidate"],False)
        self.assertIs(self.r["timing_claim"],False)

    def test_archive(self):
        for n,calls,largest,need in (("8192",1521,"gate_up",4.396816),
                                     ("32704",5577,"attention",3.517914)):
            p=self.r["lengths"][n]
            self.assertEqual(p["count"],calls)
            self.assertEqual(p["largest_command_class"],largest)
            self.assertEqual(p["band_screen"]["required_mixed_saving_vs_full_pct"],need)
            t=p["targets"]["original60"]
            self.assertGreater(t["all_pairs_cut_pct"],t["cut_pct"])
            for role in M["ROLES"].values():
                self.assertEqual(p["scopes"][role]["required_x"]["original60"],[None,None])
        self.assertLess(self.r["lengths"]["8192"]["band_screen"]
                        ["whole_pct_at_prior_hot_plus_3pct_tax"],3)

    def test_bad_comparator(self):
        # A 5% improvement on serial can lose against an unchanged block.
        d=F(2,3)
        self.assertGreater(F(11,10)*F(95,100),1)
        for t in (0,F(1,100),F(1,10)):
            y=M["mixed_needed"](d,t)
            self.assertEqual(d*(1-(1+t)*(1-y)),F(3,100))
        self.assertIsNone(M["mixed_needed"](F(2,100),0))
        with self.assertRaises(ValueError): M["mixed_needed"](d,-1)

    def test_tamper(self):
        with patch.object(Path,"read_bytes",return_value=b'{}'):
            with self.assertRaises(ValueError):M["report"]()
        with patch.object(Path,"resolve",return_value=Path("/other")):
            with self.assertRaises(ValueError):M["report"]()


if __name__=="__main__":
    unittest.main()
