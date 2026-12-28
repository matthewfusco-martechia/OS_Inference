"""Unit checks for paired summaries. Uses no hardware or saved measurements."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


P = runpy.run_path(str(Path(__file__).resolve().with_name("paired.py")))


def controls():
    lengths = {}
    for size in ("8192","32704"):
        x = {f"{task}-{size}-{j}":t for j,t in ((1,9.0),(2,11.0)) for task in ("dictionary","logbook")}
        y = {k:4.0 for k in x}
        lengths[size] = dict(per_document_s=dict(original=x,current=y),mean_s=dict(original=10.,current=4.),
                             peak_gib={},correct_fields_per_panel=10,saved_pct=60,target30_s=7,target60_s=4)
    return dict(lengths=lengths,timed_predictions=1024,cache_audits=4,max_gpu_start_pct=15)


def matrix(n):
    rows = {}
    for s in ("00","10","01","11"):
        share,urgent = s[0]=="1",s[1]=="1"
        rows[s] = dict(loaded=True,contract=False,forced=False,switches=s,
                       b="agent_b",chat="chat_short",trigger="read-250",exact=2,count=3,
                       emitted=45,processed=(2*n+128)-((6144 if n==8192 else 30660) if share else 0),
                       deferred=(n==32704 and not share), ticket_ok=True,ticket_ns=200e6 if urgent else 15e9,
                       sampled_below_12_gib=True,missed_polls=0,swapouts=0,all_visible=True,
                       finish_ns=15e9 if share else 25e9,agents_end_ns=15e9 if share else 26e9,
                       done_ns=28e9,elapsed_s=30,retained=(500 if share else 800)*2**20,
                       sampled_peak_bytes=10<<30)
    return rows


class Paired(unittest.TestCase):
    def test_leave_one_and_requirement(self):
        for r in P["ac"](controls()).values():
            self.assertTrue(r["targets"]["60"]["reached_on_mean"])
            self.assertFalse(r["targets"]["60"]["each_pair_meets"])
            self.assertEqual(r["targets"]["60"]["further_reduction_pct"],0)
            self.assertLess(r["leave_one_pair_out_range_pct"][0],60)
            self.assertGreater(r["leave_one_pair_out_range_pct"][1],60)

    def test_drift(self):
        case = controls()
        case["lengths"]["8192"]["mean_s"]["current"] += 1
        with self.assertRaises(ValueError):
            P["ac"](case)
        case = controls()
        case["lengths"]["32704"]["per_document_s"]["current"].popitem()
        with self.assertRaises(ValueError):
            P["ac"](case)

    def test_four_switch_modes(self):
        for n in (8192,32704):
            result = P["compare_modes"](matrix(n),n)
            self.assertTrue(result["priority_reduces_wait"])
            self.assertTrue(result["completion_guard"])
            self.assertEqual(result["joint_completion_saved_pct"],40)
            self.assertEqual(result["retained_cache_saving_mib"],300 if n==8192 else None)

    def test_do_not_qualify_wrong_comparison(self):
        for bad in (dict(processed=15),dict(deferred=True),dict(count=4),dict(b="unrelated"),
                    dict(trigger="decode-8"),dict(forced=True),dict(switches="01")):
            m = matrix(8192)
            m["11"].update(bad)
            with self.assertRaises(ValueError):
                P["compare_modes"](m,8192)
        m = matrix(32704)
        m["10"]["missed_polls"]=1
        self.assertFalse(P["compare_modes"](m,32704)["observations_complete"])

    def test_small_sample_does_not_claim_p95(self):
        m = matrix(8192)
        duplicate = deepcopy(m["11"])
        duplicate["trigger"]="decode-8"
        data = dict(complete=True,n=8192,profile="smoke",runs=[*m.values(),duplicate],
                    summary=dict(observations_complete=True,slowest_background_s=26),
                    matched_predictions=225,matched_active_caches=15)
        self.assertFalse(P["combinations"](data)["p95_established"])
        data["runs"].append(duplicate)
        with self.assertRaises(ValueError):
            P["combinations"](data)


if __name__=="__main__":
    unittest.main()
