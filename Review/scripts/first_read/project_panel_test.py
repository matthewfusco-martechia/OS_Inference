"""CPU proof of panel addressing and rejection behavior. No device required."""
import copy
import json
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
runner = runpy.run_path(str(HERE/"project_panel_run.py"))
probe = runner["micro"]
cases = list(probe["api"]["attention_cases"](False))


def store(row, head, segment, end, pitch):
    # Offsets in BF16 elements. A converter lane writes 16 such elements.
    if row >> 5 == end >> 5:
        return (row*64+head*8+segment)*16
    base = (row & ~31)*64 + head*256
    inner = (segment*32+(row & 31) if pitch==16 else
             (segment >> 1)*64+(row & 31)*2+(segment & 1))
    return 16*(base+inner)


def fetch(row, head, segment, end, pitch):
    # Reconstruct the separate K and V loop addressing. Each K pair
    # advances along rows. Each V pair advances along columns.
    kb, lane_row = divmod(row,32)
    if kb == end//32:
        return kb*32*1024+head*128+lane_row*1024+segment*16
    base = kb*32*1024+head*32*128
    if pitch == 16:
        return base+segment*32*16+lane_row*16
    ik, r = divmod(lane_row,16)
    pair,half = divmod(segment,2)
    return base+ik*16*32+(2*pair)*32*16+r*32+half*16


def rows():
    names = list(probe["METHODS"])
    result = []
    for pos,geo in cases:
        record = dict(pos, **geo, device="Apple M5 Pro",phase="full",ram_bytes=48*2**30,
                      methods=names,inverse_values_each=(pos["start"]+pos["m"])*1024,
                      inverse_bf16_diff_count=[0,0,0,0],panel_sources=probe["IDENTITY"],
                      fallback_checks=12,warmup_bf16_diff_count=dict.fromkeys(names,0),
                      warmup_nonfinite_count=dict.fromkeys(names,0),mlx_active_before=[1]*16,
                      mlx_peak_active=[2]*16,trials=[
                          dict(method=names[i],ns=10+i,bf16_diff_count=0,nonfinite_count=0,
                               mlx_peak_growth_bytes=1) for i in probe["ORDER"]])
        result.append(record)
    return result


def replay(records):
    return probe["replay"](b"\n".join(json.dumps(row).encode() for row in records))


class PanelTest(unittest.TestCase):
    def test_tiles_and_inverse(self):
        # Check each complete production tile class, including the
        # history/current seam and every partial final key block.
        partial = set()
        for pos,_ in cases:
            start, end = pos["start"],pos["start"]+pos["m"]
            partial.add(end%32)
            for pitch in (16,32):
                blocks = {0,start//32,end//32-1,(end-1)//32}
                for block in blocks:
                    lo,hi = block*32,min(end,(block+1)*32)
                    seen = set()
                    for row in range(lo,hi):
                        for head in range(8):
                            for segment in range(8):
                                off = store(row,head,segment,end,pitch)
                                self.assertEqual(off,fetch(row,head,segment,end,pitch))
                                self.assertEqual(off%16,0)
                                if hi-lo==32:
                                    # The independent inverse is a reshape
                                    # and permutation, as in the Swift audit.
                                    where = off-lo*1024
                                    panels, channel = divmod(where,pitch)
                                    which, token = divmod(panels,32)
                                    h, p = divmod(which,128//pitch)
                                    self.assertEqual((lo+token,h,p*pitch+channel),
                                                     (row,head,segment*16))
                                else:
                                    self.assertEqual(off,row*1024+head*128+segment*16)
                                seen.add(off)
                    self.assertEqual(seen,set(range(lo*1024,hi*1024,16)))
        self.assertEqual(partial,{0,4,8,12,16,20,24,28,31})

    def test_key_bounds(self):
        self.assertEqual(len(cases),18)
        for pos,_ in cases:
            start,m = pos["start"],pos["m"]
            end = start+m
            for q in range(0,m,64):
                limit = min((end+31)//32,(start+q+95)//32)
                visible = min((start+q)//32,end//32)
                self.assertLess(visible,limit)
                self.assertEqual(limit,(start+min(q+64,m)+31)//32)
                self.assertLessEqual(32*visible,start+q)
                self.assertLess(start+q,32*(visible+1))

    def test_inverse_and_timing_contract(self):
        good = rows()
        result = replay(good)
        self.assertTrue(result["exact"])
        self.assertEqual(result["inverse_values_per_method"],602869760)
        self.assertEqual(result["attention_values_per_pass"],188426240)
        self.assertEqual(result["trials"],288)
        for edit in [lambda d:d.pop(),lambda d:d[0].update(panel_sources="0"*64),
                     lambda d:d[-1].update(inverse_bf16_diff_count=[0,1,0,0]),
                     lambda d:d[2].update(fallback_checks=0),
                     lambda d:d[9]["trials"][0].update(method="panels")]:
            bad = copy.deepcopy(good)
            edit(bad)
            with self.assertRaises(ValueError):
                replay(bad)
        good[0]["trials"][-1]["bf16_diff_count"] = 1
        self.assertFalse(replay(good)["exact"])

    def test_engine_contract(self):
        data = runner["layout"](*[str(i)*64 for i in range(1,5)])
        _,controls = runner["v"]["archive"]()
        self.assertEqual(data["schedule"][-3:],["logbook-candidate-32704",
                                                "logbook-current-32704","logbook-original-32704"])
        for name in data["schedule"]:
            phase,role,spec,alias = runner["request"](name,data)
            ref = controls["32704",phase]
            marker = controls["32704","dictionary"]["marker"]
            if role=="candidate":
                marker = marker+["panels"]
            elif role in ("original","fallback"):
                marker = []
            row = dict(ref,arm=alias,binary_sha256=spec["binary"],settings=spec["settings"],marker=marker)
            runner["validate"](row,name,data,controls)
            if role=="candidate":
                with self.assertRaises(ValueError):
                    runner["validate"](dict(row,marker=marker[:-1]),name,data,controls)
            if phase=="audit":
                with self.assertRaises(ValueError):
                    runner["validate"](dict(row,cache_sha256="f"*64),name,data,controls)
        with self.assertRaises(ValueError):
            runner["request"]("dictionary-candidate-8192",data)


if __name__=="__main__":
    unittest.main()
