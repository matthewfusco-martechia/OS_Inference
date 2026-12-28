"""Light CPU checks. No staging, model, GPU, raw traces or private files."""
from pathlib import Path
import copy
import runpy
import unittest


t = runpy.run_path(str(Path(__file__).with_name("project_tail_run.py")))


def fixtures(n=32704):
    trace = dict(rows=[[0]*6+[20]+[0]*2+[50]], window_ns=250, peak_active=120, n=n)
    points = [[i,30+i*5,0 if i in (0,40) else 10,80,5,90+i//2] for i in range(0,41,4)]
    return trace,dict(n=n,layers=40,rows=points)


class TailTest(unittest.TestCase):
    def test_order(self):
        for n in (8192,32704):
            trace, inputs = fixtures(n)
            summary = t["boundaries"](inputs, trace)
            self.assertEqual(summary["checkpoints"],9)
            self.assertEqual(summary["eval_wall_s"],90e-9)
            self.assertEqual(summary["peak_increase_bytes"],20)

    def test_bad_clocks_counts_peaks(self):
        trace, base = fixtures()
        for edit in [
            lambda x: x.update(n=8192),
            lambda x: x.update(layers=39),
            lambda x: x["rows"].pop(),
            lambda x: x["rows"][1].__setitem__(2,0),
            lambda x: x["rows"][1].__setitem__(2,25),
            lambda x: x["rows"][2].__setitem__(5,86),
            lambda x: x["rows"][2].__setitem__(3,0),
            lambda x: x["rows"][2].__setitem__(0,7),
            lambda x: x["rows"][-1].__setitem__(5,121),
        ]:
            inputs = copy.deepcopy(base)
            edit(inputs)
            with self.assertRaises(ValueError):
                t["boundaries"](inputs,trace)

    def test_control_and_probe_distinct(self):
        for n in (8192,32704):
            plan = t["layout"](n,"1"*64,"2"*64)
            a, b = plan["builds"][str(n)].values()
            self.assertNotEqual(a["binary"],b["binary"])
            self.assertEqual(a["settings"],b["settings"])
            self.assertEqual(plan["schedule"],[f"dictionary-current-{n}",f"dictionary-gpu-{n}"])
            self.assertEqual(b["build"],"m5tails" if n==8192 else "m5taill")
            for repeated in ("2"*64,a["binary"],"xxx"):
                with self.assertRaises(ValueError):
                    t["layout"](n,repeated,"2"*64)

    def test_process_limits(self):
        def sample(time,b):
            return [time,time,b]+[0]*9
        row = dict(ended_unix=10.,created_unix=1,ttft_s=3.,decode_tps=63.,peak_gib=1.,
                   peak_rss_bytes=512,swapouts_pages=0)
        a,b = sample(.84,2**30), sample(2.1,2**29)
        polls = [[.84,True],[2.1,True],[3.5,False]]
        report = t["monitor"]([a,b],polls,row,"valid")
        self.assertEqual(report["positive"],2)
        self.assertEqual(report["missed_s"],[3.5])
        for trace, times, payload in [
            ([a,b],polls,dict(row,swapouts_pages=1)),
            ([a,b],polls[:-2],row),
            ([a,b],polls+[[4.8,True]],row),
            ([a,sample(2.1,0)],polls,row),
            ([a,sample(2.1,12*2**30)],polls,dict(row,peak_gib=12.)),
        ]:
            with self.assertRaises(ValueError):
                t["monitor"](trace,times,payload,"reject")


if __name__ == "__main__":
    unittest.main()
