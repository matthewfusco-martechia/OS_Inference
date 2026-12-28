"""Bind the synthetic receipt and route to the original control plan."""
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"packed.py"))
T = runpy.run_path(str(HERE.parent/"ProjectLiveCheck/check_interactive_test.py"))


class TestPacket(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = M["S"]["context"](M["ROOT"],TOKENIZER)

    def test_freeze(self):
        for n in (8192,32704):
            p = M["plan"](self.ctx,"a"*64,n)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                write = lambda data:(root/"plan.json").write_bytes(data)
                raw = M["encode"](p)
                write(raw)
                self.assertEqual(M["encode"](M["validate"](self.ctx,root,M["digest"](raw))),raw)
                for item in (dict(arms=p["arms"][::-1]),dict(commands=p["commands"][:-2]),dict(sources="f"*64),
                             dict(paired_p95_ceiling=1.10),dict(sampler="a"*64),dict(controls=[])):
                    raw = M["encode"](dict(p,**item))
                    write(raw)
                    with self.assertRaises(ValueError):
                        M["validate"](self.ctx,root,M["digest"](raw))

    def test_clock_and_arm(self):
        n = 8192
        p = M["plan"](self.ctx,"b"*64,n)
        row,refs = T["example"](n,"alone","alone","direct")
        cmd = p["commands"][0]
        row["run"] = cmd[1]
        j = row["chat"]
        mark = dict(run=cmd[1],n=n,mode="alone",value=0,requested=False,profile=M["D"]["PROFILE"],
                    schema=1,fallback="none",route="stock",modes=[],jobs=[
                        dict(slot=2,active_rows=134,prompt_rows=128,reused_rows=0,private_rows=134,
                             processed_rows=128,chunk_rows=[],prefix_rows=0,calls=0,tail_calls=0,
                             active_bytes=134*46080,allocated_bytes=j["allocated_bytes"],prediction_ns=j["first_ns"]-1,
                             first_ns=j["first_ns"],visible_ns=j["visible_ns"])])
        counter = dict(resident_bytes=1000,dirty_bytes=650,swapped_or_compressed_bytes=50,
                       reclaimable_bytes=0,clean_bytes=400,wired_bytes=1050)
        obs = dict(rows={"mapped file":counter,"TOTAL":counter},seconds=1.0)
        trace = dict(command=cmd,binary_sha256=p["binary"],power_start="AC Power",power_end="AC Power",
                     attempted=1,samples=[obs],missed=[],swapouts=0,sampled_peak_bytes=1050,elapsed_s=2.,wall_s=2.)
        data = dict(trace=trace,started_ns=1000,ended_ns=2_000_001_000,elapsed_ns=2_000_000_000,
                    ack_ns=1_600_000_000,swap_before=15,swap_after=15,pin="a"*64,index=0,events=[row],
                    arm="stock",marker=mark)
        review = lambda x:M["summarize"](self.ctx,dict(p,controls=refs),"a"*64,[x])
        self.assertEqual(review(data)["summary"]["probe_count"],0)
        for change in (dict(index=1),dict(arm="packed"),dict(ack_ns=1000),dict(marker=dict(mark,n=32704)),
                       dict(marker=dict(mark,modes=["nax64"])),dict(swap_after=16)):
            with self.assertRaises(ValueError):
                review(dict(data,**change))


if __name__=="__main__":
    TOKENIZER = Path(sys.argv.pop(1))
    unittest.main()
