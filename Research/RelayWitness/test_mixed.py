from pathlib import Path
import runpy
import unittest

m = runpy.run_path(str(Path(__file__).with_name("mixed.py")))
pin = "a"*64


class Comparison(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(index=i,path=p,workload=pin,peak=10<<30,start=0,prepared=10,
                          submitted=20,synchronized=60,drained=100 if p=="control" else 80,
                          **dict.fromkeys(m["REQUIRED"],True)) for i,p in enumerate(m["ORDER"])]

    def test_full_cost(self):
        r = m["score"](self.rows,pin)
        self.assertTrue(r["faster_in_both"])
        self.assertFalse(r["whole_request_eligible"])
        self.assertEqual(m["reads"](32),2*m["reads"](64))
        self.rows[2]["drained"]=101
        self.assertFalse(m["score"](self.rows,pin)["faster_in_both"])

    def test_veto(self):
        for key, value in [("peak",12<<30), ("path","control"), ("prepared",30),
                           ("workload","b"*64), *[(k,False) for k in m["REQUIRED"]]]:
            rows = self.rows.copy()
            rows[1] = dict(rows[1],**{key:value})
            with self.assertRaises(ValueError):
                m["score"](rows,pin)


if __name__=="__main__":
    unittest.main()
