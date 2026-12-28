"""Planning arithmetic. The result is a projection rather than a timing trial."""
from pathlib import Path
import runpy
import unittest

payback = runpy.run_path(str(Path(__file__).with_name("scorecard.py")))["payback"]


class Returns(unittest.TestCase):
    def setUp(self):
        self.first = dict(same_power=True,elapsed_s=13,fresh_elapsed_s=10)
        self.repeat = dict(same_power=True,two_visits_saved_pct=-2,reused=8,
                           fresh_launch_visible_s=7,launch_visible_s=6,
                           fresh_elapsed_s=12,elapsed_s=11)

    def test_complete_middle_visits(self):
        self.assertEqual(payback(self.first,self.repeat),"4")
        self.repeat.update(elapsed_s=9)
        self.assertEqual(payback(self.first,self.repeat),"2")

    def test_strict_saving(self):
        self.repeat.update(launch_visible_s=4)
        self.assertEqual(payback(self.first,self.repeat),"2")
        self.repeat.update(launch_visible_s=3.9)
        self.assertEqual(payback(self.first,self.repeat),"1")

    def test_no_saving(self):
        for elapsed in (12,13):
            self.repeat.update(elapsed_s=elapsed)
            self.assertEqual(payback(self.first,self.repeat),"No gain")

    def test_no_extrapolation(self):
        for attr in [dict(reused=0),dict(two_visits_saved_pct=None),dict(fresh_elapsed_s=None)]:
            self.assertEqual(payback(self.first,dict(self.repeat,**attr)),"—")

    def test_inconsistent_power(self):
        with self.assertRaises(ValueError):
            payback(dict(self.first,same_power=False),self.repeat)


if __name__=="__main__":
    unittest.main()
