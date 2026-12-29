"""Public screen readings and CPU-only synthetic repetitions. No access to any real tail."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).resolve().with_name("review.py")))
Warm = R["Warm"]


def make_fixture(n=32704, stage="generation"):
    # Build transformed *in-memory* inputs for the post-replay calculation. No raw hardware seal.
    name = R["SCREENS"][n]
    meta, report = R["reference"](name)
    p = R["BANK"]/name/"data"
    sp = json.loads(R["pin"](p/"plan.json", meta["pin"]))
    registry = json.loads(R["pin"](p/"registry.json", meta["evidence"]))
    commands, arms = Warm.schedule(n,stage)
    plan = dict(sp, commands=commands, arms=arms, paired_p95_ceiling=1.10, profile=stage)
    pin = sha256(R["W"]["encode"](plan)).hexdigest()
    copies = {}
    rows, records = [], []
    for i, command in enumerate(commands):
        _, label, mode, value = command
        j = ({"0":1,"8":5,"16":6}[value] if stage=="generation" else
             0 if mode=="alone" else 3 if int(value)<900 else 8)
        filename = f"{j:02}.json"
        if j not in copies:
            copies[j] = json.loads(R["pin"](p/filename, registry["files"][filename]))
        data = deepcopy(copies[j])
        data.update(index=i, pin=pin)
        e = data["events"][0]
        e.update(run=label, value=int(value))
        if mode=="deadline":
            e["opened_ns"] = e["agent_a"]["opened_ns"] = e["due_ns"]-int(value)*1_000_000
        rows.append(dict(report["runs"][j],command=command,value=int(value)))
        records.append(data)
    scores = Warm.outcome(rows,plan)
    replay = dict(pin=pin, scores=plan["scores"], runs=rows, summary=scores)
    link = dict(schema=1, stage=stage, profile=stage, n=n, host=plan["host"], binary=plan["binary"],
        ring=arms[0], screen_pin=meta["pin"], screen_stamp=meta["evidence"], tail_pin=pin,
        tail_stamp="a"*64, registered_pairs=100, complete=True, target_met=scores["target_met"],
        prior_32k_a_miss=n==32704, release_qualified=False, scheduled_ratio=scores["from_intended_arrival"]["ratio"],
        submitted_ratio=scores["from_submit"]["ratio"], missed_target_arrivals=0)
    return plan,replay,records,link


class Continuity(unittest.TestCase):
    def test_historical_status(self):
        history = R["predecessors"]()
        c = history["combined_32704"]
        self.assertEqual((c["sampled_peak_at"],c["sampled_margin_bytes"]),(24,5944848))
        self.assertEqual(c["loaded"]["agent_b"]["deferred"],8)
        self.assertEqual(c["loaded"]["unrelated"]["used_shared"],0)
        self.assertEqual(c["loaded"]["unrelated"]["deferred"],16)
        u = history["unrelated_32704"]
        self.assertGreater(u["finish_ratio"],1.1)
        self.assertLess(max(u["repeat_ratios"]),1.1)
        self.assertFalse(u["original_failure_overturned"])
        self.assertFalse(u["p95_eligible"])
        self.assertFalse(history["service_8192"]["chat_scored"])
        self.assertFalse(history["service_32704"]["credit"])
        self.assertEqual(history["service_32704"]["over_limit_bytes"],57100736)
        self.assertEqual(history["service_32704"]["agent_quality_failures"],
                         ["fresh-a","fresh-edited-a","fresh-edited-b"])
        self.assertEqual(history["service_32704"]["loaded_verified"],0)
        self.assertEqual(history["service_32704"]["unstarted"],["fit","stock-edited","fit-edited"])
        self.assertEqual(history["restore_fit"]["32704"]["edit_at_allocated_saved"],630<<20)
        self.assertFalse(history["excluded"]["c-screen-8192-01"]["scored"])
        self.assertFalse(history["warm_screens"]["8192"]["p95_established"])

    def test_stopped_is_never_promoted(self):
        short = R["reference"]("rs-8192-01")[1]
        long = R["reference"]("rs-32704-01")[1]
        for changes in (dict(complete=True),dict(terminal=dict(long["terminal"],reason="")),
                        dict(terminal=dict(long["terminal"],failed_guard={"sampled_peak_bytes":1})),
                        dict(terminal=dict(long["terminal"],verified=7)),dict(fit=[]),
                        dict(forced_ids=640),dict(short=None),dict(agent_quality_failures=[]),
                        dict(timing_eligible=True),dict(release_qualified=True)):
            with self.assertRaises(ValueError):
                R["stopped_service"](short,dict(long,**changes))

    def test_ratio_is_not_pairwise(self):
        d = R["queue_test"]([100,300]*50,[300]*100,[20]*100)
        self.assertEqual(d["measured"]["p95_ns"],d["idle_p95_ns"])
        self.assertEqual(d["within_own_idle"],50)
        self.assertEqual(d["still_late_with_zero_queue"],50)
        with self.assertRaises(ValueError):
            R["queue_test"]([1]*99,[2]*100,[1]*100)

    def test_queue_floor_integer_edges(self):
        for n in (5,6):
            y = [110]*(100-n)+[112]*n
            d = R["queue_test"]([100]*100,y,[1]*100)
            self.assertEqual(d["zero_queue_only"]["above_cutoff"],n)
            self.assertEqual(d["zero_queue_only"]["excess_count"],n-5)
            self.assertEqual(d["zero_queue_only"]["p95_ns"],109 if n==5 else 111)
            self.assertEqual(R["queue_test"]([100]*100,y,[2]*100)["zero_queue_only"]["above_cutoff"],0)

    def test_selected_arms_and_quality(self):
        for n in (8192,32704):
            for stage in ("generation","prompt"):
                args = make_fixture(n,stage)
                result = R["review"](*args)
                self.assertTrue(result["latency_usable"])
                self.assertEqual(result["target_met"],args[-1]["target_met"])
                j = result["joint"]
                self.assertEqual(j["post_chat_progress"],100)
                self.assertEqual(j["progress_and_correct"],100 if n==8192 else 0)
                self.assertEqual(result["kv_max_required_bytes"],660602880 if n==8192 else 1793064960)
                self.assertGreater(result["nonterminal_resume_max_ns"],0)
                self.assertFalse(result["release_qualified"])
                self.assertFalse(result["background_slowdown_established"])

    def test_stale_and_missing(self):
        plan,report,records,link = make_fixture()
        for key in ("screen_pin","screen_stamp","tail_pin","profile","stage","ring","binary"):
            with self.assertRaises(ValueError):
                R["review"](plan,report,records,dict(link,**{key:"x"}))
        with self.assertRaises(ValueError):
            R["review"](plan,report,records[:-1],link)
        e = records[1]["events"][0]
        for obj,key,wrong in ((e["agent_b"],"reused",0),(e["chat"],"reused",1),(e,"owner_denied",False),
                              (e["agent_a"],"native_resume_ns",1),(e["agent_a"],"resume_ns",1),
                              (e["final"]["2"],"cache_sha256","0"*64),
                              (e["chat"]["admission"],"paused",0),(e["agent_b"]["admission"],"required",1),
                              (report["summary"],"target_met",not link["target_met"])):
            old = obj[key]
            obj[key] = wrong
            with self.assertRaises(ValueError, msg=key):
                R["review"](plan,report,records,link)
            obj[key] = old

    def test_visibility_veto_preserves_score(self):
        args = make_fixture(8192)
        job = args[2][1]["events"][0]["agent_b"]
        job["visible_ns"] = job["token_times_ns"][1]+1
        result = R["review"](*args)
        self.assertFalse(result["latency_usable"])
        self.assertEqual(result["target_met"],args[-1]["target_met"])
        self.assertIsNone(result["conditional_diagnostics"])
        self.assertNotIn("timely_progress",result["joint"])

    def test_stop_only_does_not_prove_continuation(self):
        _,r,rows,_ = make_fixture()
        e = rows[1]["events"][0]
        a = e["agent_a"]
        k = a["drained_ordinal"]
        a["ids"] = a["ids"][:k]+[151643]
        progress = R["continuity"](32704,e,r["runs"][1],rows[1]["marker"])
        self.assertTrue(progress["in_window"])
        self.assertEqual(progress["post_chat_nonstop"],0)
        self.assertIsNone(progress["resumed_ns"])

    def test_resource_veto_does_not_erase_work(self):
        p,r,rows,link = make_fixture(8192)
        high = 12<<30
        rows[0]["trace"]["sampled_peak_bytes"] = high
        r["runs"][0].update(sampled_peak_bytes=high,sampled_below_12_gib=False)
        r["summary"] = Warm.outcome(r["runs"],p)
        link["target_met"] = False
        result = R["review"](p,r,rows,link)
        self.assertFalse(result["resources_ok"])
        self.assertFalse(result["paired_target_with_all_correct_progress"])
        self.assertEqual(result["joint"]["progress_and_correct"],100)
        self.assertIsNone(result["conditional_diagnostics"])


if __name__ == "__main__":
    unittest.main()
