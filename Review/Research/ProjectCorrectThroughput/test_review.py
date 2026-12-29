"""Model-free checks over the two sealed smoke studies and invented aggregates."""
from copy import deepcopy
from json import loads
from pathlib import Path
import runpy
import unittest

M = runpy.run_path(str(Path(__file__).with_name("review.py")))


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.classic = M["helpers"]()
        cls.results = {n:M["smoke"](n) for n in M["SMOKE"]}
        cls.folder = M["ROOT"] / "docs/prefill/project-cycle2/evidence/c-smoke-32704-01/data"
        cls.pin = M["PLANS"][32704, "smoke"]
        cls.stamp = M["SMOKE"][32704]
        cls.plan, cls.rows, cls.verified = M["load"](cls.folder, cls.pin, cls.stamp, cls.c)

    def test_only_paired_queues(self):
        for n, result in self.results.items():
            self.assertEqual(result["excluded"], [*range(9), 13])
            for mode, i in zip(("00","11","10","01"), range(9, 13), strict=True):
                r = result["arms"][mode]
                self.assertEqual(r["indices"], [i])
                self.assertEqual(r["jobs"]["attempted"], 3)
                self.assertEqual(r["jobs"]["primary_exact"], r["jobs"]["correct"])
                self.assertEqual(r["jobs"]["wrong"], int(n == 32704))
                self.assertEqual((r["jobs"]["truncated"], r["jobs"]["capped_exact"]), (0, 0))
                self.assertEqual(r["agents"]["correct"], 2 if n == 8192 else 1)
                self.assertEqual(r["chat"]["correct"], 1)
                self.assertEqual(r["all_three"]["correct"], int(n == 8192))
                self.assertLess(r["last_callback_ns"], r["service_ns"])
                self.assertLess(r["service_ns"], r["process_ns"])
                self.assertEqual(r["deferrals"], int(n == 32704 and mode[0] == "0"))
            self.assertFalse(result["phase_order_confounded"])

    def test_inclusive_denominators_and_no_failed_credit(self):
        x = self.results[32704]["arms"]["11"]
        self.assertEqual(x["jobs"]["failed"], 1)
        self.assertEqual(x["service_ns"], 57_048_623_625)
        self.assertEqual(x["process_ns"], 61_263_516_542)
        self.assertEqual(x["jobs"]["correct_per_service_min"], 120e9 / x["service_ns"])
        self.assertEqual(x["jobs"]["correct_per_process_min"], 120e9 / x["process_ns"])
        self.assertEqual(x["jobs"]["service_ns_per_correct"], x["service_ns"]/2)
        for key in ("all_three","agent_a"):
            self.assertEqual(x[key]["correct_per_service_min"], 0)
            for metric in ("service_ns_per_correct","process_ns_per_correct","mean_correct_latency_ns",
                           "mean_correct_stop_latency_ns"):
                self.assertIsNone(x[key][metric])
        self.assertEqual(x["all_three"]["failed_service_ns"], x["service_ns"])
        self.assertEqual(x["agents"]["mean_correct_latency_ns"], x["service_ns"])

    def test_nested_chat_subtracted_once(self):
        for k, i in (("11", 10), ("00", 9)):
            a, b, t = self.rows[i]["events"]
            x = self.results[32704]["arms"][k]
            own = a["end_ns"] - a["start_ns"]
            if k == "11":
                own -= t["end_ns"] - t["start_ns"]
            self.assertEqual(x["jobs"]["failed_service_ns"], own)
            self.assertEqual(x["service_ns"], own + b["end_ns"] - b["start_ns"]
                             + t["end_ns"] - t["start_ns"] + x["between_calls_ns"])
            self.assertEqual(x["chat"]["mean_correct_latency_ns"], t["end_ns"] - t["arrival_ns"])
            self.assertEqual(x["chat"]["mean_correct_stop_latency_ns"], t["last_ns"] - t["arrival_ns"])
            self.assertLessEqual(x["rejected_attempt_ns"], x["between_calls_ns"])

    def test_multiple_queues_are_pooled(self):
        # Delay the last FIFO return in the second queue, keeping the true last ID fixed.
        rows = [deepcopy(self.rows[9]) for _ in range(2)]
        runs = [deepcopy(self.verified["runs"][9]) for _ in range(2)]
        for e in rows[1]["events"]:
            e["done_ns"] += 2_000_000_000
        rows[1]["events"][2]["end_ns"] += 2_000_000_000
        rows[1]["elapsed_ns"] += 2_000_000_000
        runs[1]["done_ns"] += 2_000_000_000
        result = M["aggregate"]([0,1], rows, runs)
        self.assertEqual(result["jobs"]["correct_per_service_min"], 240e9 / sum(r["done_ns"] for r in runs))
        self.assertEqual(result["all_three"]["failed"], 2)
        first = self.results[32704]["arms"]["00"]["chat"]
        self.assertEqual(result["chat"]["mean_correct_stop_latency_ns"], first["mean_correct_stop_latency_ns"])
        self.assertEqual(result["chat"]["mean_correct_latency_ns"], first["mean_correct_latency_ns"]+1e9)
        for invalid in ([9,9], [9,10], [6], [8]):
            with self.assertRaises(ValueError):
                M["aggregate"](invalid, self.rows, self.verified["runs"])

    def test_mode_and_screen_freeze(self):
        for n in M["SMOKE"]:
            commands = self.c["D"]["commands"](n, "screen")
            groups = M["panels"](commands, "screen")
            self.assertEqual(len(groups), 8)
            self.assertEqual(sorted(i for g in groups.values() for i in g.values()), list(range(10,42)))
            plan = self.c["read"](self.folder.parent.parent/f"c-smoke-{n}-01/data",
                                  "plan.json", M["PLANS"][n, "smoke"])
            expected = dict(loads(plan), profile="screen", commands=commands)
            self.assertEqual(self.c["digest"](self.c["encode"](expected)), M["PLANS"][n, "screen"])
            design = M["workload_design"](expected, groups)
            for k, d in design.items():
                if d["phase"] == "read":
                    self.assertEqual(d["switch_order"], ["00","11","10","01"])
                    self.assertIsNone(d["agent_a_prestop_ids_remaining"])
                    self.assertEqual(d["arrival_boundary"], "before_first_id")
                else:
                    self.assertEqual(d["switch_order"], ["01","10","11","00"])
                    remaining = (27 if n == 8192 else 20) - int(k.split("-")[-1])
                    self.assertEqual(d["agent_a_prestop_ids_remaining"], remaining)
                    self.assertEqual(d["arrival_boundary"], "during_answer" if remaining else "terminal_boundary")
            commands[10][3:5] = commands[11][3:5]
            with self.assertRaises(ValueError):
                M["panels"](commands, "screen")
            with self.assertRaises(ValueError):
                M["panels"](commands[:-1], "screen")

    def test_exact_but_capped_is_not_a_completion(self):
        n = 8192
        _, rows, report = M["load"](self.folder.parent.parent/f"c-smoke-{n}-01/data",
                                   M["PLANS"][n, "smoke"], M["SMOKE"][n], self.c)
        # Mutate only the secondary metric's inputs. Keep the original exact
        # text score with spaces through the cap instead of a terminal stop.
        i = 10
        event = rows[i]["events"][2]
        runs = report["runs"]
        score = runs[i]["tasks"]["chat_short"]["score"]
        self.assertTrue(score["exact"] and score["stopped"])
        ts = event["token_times_ns"]
        count = 65-len(ts)
        event["ids"][-1:] = [220]*count
        ts[-1:] = range(ts[-1]-count+1, ts[-1]+1)
        with self.assertRaisesRegex(ValueError, "stop score"):
            M["aggregate"]([i], rows, runs)
        score["stopped"] = False
        result = M["aggregate"]([i], rows, runs)
        for name, primary in (("chat",1), ("jobs",3), ("all_three",1)):
            x = result[name]
            self.assertEqual((x["primary_exact"], x["correct"]), (primary, primary-1))
            self.assertEqual((x["wrong"], x["truncated"], x["capped_exact"]), (0, 1, 1))
        self.assertIsNone(result["chat"]["mean_correct_stop_latency_ns"])
        self.assertIsNone(result["all_three"]["mean_correct_latency_ns"])
        self.assertEqual(result["jobs"]["correct_per_service_min"], 120e9/result["service_ns"])
        self.assertEqual(result["all_three"]["failed_service_ns"], result["service_ns"])
        score["exact"] = False
        runs[i]["exact"] -= 1
        x = M["aggregate"]([i], rows, runs)["jobs"]
        self.assertEqual((x["correct"],x["wrong"],x["truncated"],x["capped_exact"]), (2,0,1,0))

    def test_invalid_completion_clocks(self):
        for field, delta in (("last_ns", -1), ("done_ns", 1), ("end_ns", None)):
            rows = [deepcopy(self.rows[10])]
            t = rows[0]["events"][2]
            t[field] = t[field] + delta if delta is not None else t["resume_ns"] + 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                M["aggregate"]([0], rows, [self.verified["runs"][10]])

    def test_nested_delay_and_stop_on_id_64(self):
        n = 8192
        _, rows, report = M["load"](self.folder.parent.parent/f"c-smoke-{n}-01/data",
                                   M["PLANS"][n, "smoke"], M["SMOKE"][n], self.c)
        i = 10
        a, b, t = rows[i]["events"]
        totals = M["aggregate"]([i], rows, report["runs"])
        for event, name in ((a, "agent_a"), (b, "second_agent"), (t, "chat")):
            self.assertEqual(totals[name]["mean_correct_stop_latency_ns"],event["last_ns"]-event["arrival_ns"])
            self.assertEqual(totals[name]["mean_correct_latency_ns"],event["end_ns"]-event["arrival_ns"])
        self.assertEqual(totals["all_three"]["mean_correct_stop_latency_ns"], totals["last_callback_ns"])
        self.assertEqual(totals["all_three"]["mean_correct_latency_ns"], totals["service_ns"])
        # Retain the first stop at exactly 64. Delay the stop callback inside an
        # uninterrupted projection interval, keeping all return clocks fixed.
        padding = 64-len(t["ids"])
        t["ids"][-1:-1] = [220]*padding
        t["token_times_ns"][-1:-1] = range(t["last_ns"]-padding,t["last_ns"])
        delta = (t["end_ns"]-t["last_ns"])//2
        self.assertGreater(delta, 0)
        t["last_ns"] += delta
        t["token_times_ns"][-1] += delta
        changed = M["aggregate"]([i], rows, report["runs"])
        self.assertEqual(changed["jobs"]["correct"], 3)
        self.assertEqual(changed["chat"]["mean_correct_stop_latency_ns"],
                         totals["chat"]["mean_correct_stop_latency_ns"] + delta)
        self.assertEqual(changed["chat"]["mean_correct_latency_ns"], totals["chat"]["mean_correct_latency_ns"])
        self.assertEqual(changed["all_three"], totals["all_three"])

    def test_wrong_boundaries(self):
        for pin, stamp in [(self.pin, "0"*64), (M["PLANS"][8192, "smoke"], self.stamp),
                           (M["PLANS"][32704, "screen"], self.stamp)]:
            with self.assertRaises(ValueError):
                M["load"](self.folder, pin, stamp, self.c)

    def test_tamper_after_authentication(self):
        # These checks also catch semantic drift if an input has been re-encoded.
        for path in [
            ("plan","limit"), ("plan","reserve"), ("row","elapsed_ns"), ("row","trace","sampled_peak_bytes"),
            ("row","events",0,"admission","required"), ("row","events",1,"allocated_bytes"),
            ("row","events",1,"peak_mlx_bytes"), ("row","events",1,"token_times_ns",0),
            ("report","runs",10,"exact"), ("report","runs",10,"tasks","agent_a","call_ns"),
            ("report","runs",10,"finish_ns"), ("report","runs",10,"done_ns"),
            ("report","runs",10,"retained"), ("report","summary","total_device_s"),
            ("report","summary","tests","agent_b.read-250.chat_short","11","exact_per_minute"),
        ]:
            with self.subTest(path=path):
                plan, report = deepcopy(self.plan), deepcopy(self.verified)
                rows = list(self.rows)
                rows[10] = deepcopy(rows[10])
                obj = {"row":rows[10], "plan":plan, "report":report}
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] += 1
                with self.assertRaises(ValueError):
                    M["recheck"](self.c, self.classic, plan, rows, report)
        with self.assertRaises(ValueError):
            M["recheck"](self.c, self.classic, self.plan, self.rows[:-1], self.verified)

    def test_score_cannot_promote_an_incorrect_task(self):
        report = deepcopy(self.verified)
        for run in report["runs"]:
            if "agent_a" in run["tasks"]:
                score = run["tasks"]["agent_a"]["score"]
                score.update(exact=True, correct=dict.fromkeys(score["correct"], True))
                run["exact"] += 1
        with self.assertRaisesRegex(ValueError, "decimal score"):
            M["recheck"](self.c, self.classic, self.plan, self.rows, report)


if __name__ == "__main__":
    unittest.main()
