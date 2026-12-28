"""Offline tests. Optional --k32 points at the archived, already seen K32-02 folder."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

R=runpy.run_path(str(Path(__file__).with_name("review.py")))
stamp=R["digest"]
ARCHIVE=None


def record(label,document,i,group,correct):
    key={label:correct}
    first=9 if group=="k32" else 10
    return dict(name=f"trial{i}",document=document,position=(14050,18138)[(i//2)%2],kind="single",
                group=group,ttft_s=first,decode_tps=63,forced_completion_s=first+1,
                predictions_sha256=stamp([group,i]),sampled_peak_gib=10,samples=50,foreign_markers=False,
                visible_ids=6,stop_id=151645,stopped=True,reached_limit=False,visible=True,
                exact=correct,format_ok=True,expected={label:str(123450+document)},raw_slot_correct=key.copy(),
                fields=key,correct_positions=int(correct))


def pair(i,initial):
    label=("Elm","Ash")[i%2]
    a=record(label,i//4,i,64 if initial else "g64",i!=2)
    b=record(label,i//4,i,"k32",True)
    return dict(n=8192 if initial and i==0 else 32704,name=R["CASES"][i] if initial else a["name"],
                control=a,candidate=b,lost=[],raw_slot_losses=[],lost_checks=[])


def registry(tag,n):
    return dict(plan_sha256=stamp([tag,"plan"]),evidence_sha256=stamp([tag,"evidence"]),
                complete=True,failures=[],pending_indices=[],processes=n)


def scenario():
    """Only synthetic positives can test the complete chain through the decision."""
    seen=dict(registry("original",18),pairs=[pair(i,True) for i in range(9)],group_sizes=R["GROUPS"],
              archive_long_control_ids_verified=512,eligible_for_unseen=True)
    reverse=dict(deepcopy(seen),**registry("repeat",18),first_plan=seen["plan_sha256"],
                 first_evidence=seen["evidence_sha256"],forced_ids_checked_against_first=1152,
                 repeat_screen_passed=True,no_mean_loss_either_size_in_both_orders=True,
                 no_mean_loss_either_size=True)
    source=dict(plan=seen["plan_sha256"],evidence=seen["evidence_sha256"])
    audit=dict(registry("audit",4),prior=dict(source,executable=R["BINARY"],rows_bound=18,
               rows_replayed=[0,1,2,3]),executable=stamp("probe"),groups=R["GROUPS"],profile="k32",
               same_profile_repeatable=True,partial=False,rows=[])
    for i,n in enumerate((8192,32704,32704,8192)):
        k=int(n==32704)
        ids=seen["pairs"][k]["candidate"]["predictions_sha256"]
        audit["rows"].append(dict(index=i,repeat=i>=2,length=n,prompt_rows=n,final_rows=n+63,
                   active_bytes=(n+63)*48640,prompt_sha256=R["BASELINES"][n],ids_sha256=ids,
                   prior=dict(ids=ids,index=1+2*k),first_changed_id=None,samples=100,sampled_peak_gib=11,
                   prefill_sha256=stamp(["pre",n]),final_sha256=stamp(["post",n])))
    pairs=[pair(i,False) for i in range(16)]
    controls=dict(registry("controls",16),phase="diagnostic",qualification={},pairs=[],
                  rows=[deepcopy(p["control"]) for p in pairs])
    binding=dict(seen=dict(source,profile="k32"),diagnostic=dict(plan=controls["plan_sha256"],
                 evidence=controls["evidence_sha256"],g64=stamp("diagnostic")))
    panel=dict(registry("diagnostic",32),phase="diagnostic",qualification=binding,pairs=pairs,
               paired_quality_preserved=True,rows=[p[k] for p in pairs for k in R["ROLES"]])
    return seen, {"reverse":("repeat",{},reverse),"cache":("active-kv",{},audit),
                  "controls":("panel",{},controls),"cross":("panel",{},panel)}


class Review(unittest.TestCase):
    def test_views(self):
        order=R["field_order"]("chat")
        target=dict(zip(order,("111111","222222","333333","444444")))
        runs=["1111111","222222","444444","222222"]
        row=dict(expected=target,visible_text=" ".join(runs),raw_runs=runs,visible_ids=28,
                 stop_id=151645,stopped=True,reached_limit=False,fields=dict.fromkeys(order,False),
                 raw_slot_correct=dict.fromkeys(order,False),correct_positions=0,exact=False,
                 format_ok=False,visible=True)
        row["raw_slot_correct"]["middle"]=True
        result=R["decompose"]("chat",row)
        # The duplicated second code earns only one anywhere match.
        self.assertEqual((result["frozen"],result["raw_slot"],result["anywhere"]),(0,1,2))
        self.assertEqual(result["slots"][2]["raw_source_slot"],4)
        self.assertEqual(result["stop_ordinal"],29)
        for mutation in (dict(stop_id=None),dict(visible_ids=64),dict(correct_positions=1),
                         dict(format_ok=True),dict(exact=True),dict(raw_runs=runs[1:])):
            with self.assertRaises(ValueError):
                R["decompose"]("chat",dict(row,**mutation))

    def test_linkage(self):
        start,bank=scenario()
        self.assertFalse(R["review"](bank)["observed"])
        good=R["linked_decision"](start,bank)
        self.assertTrue(good["confirmation_ready"],good)
        self.assertFalse(good["release_qualified"])
        json.dumps(good,allow_nan=False)
        for key in bank:
            for version in ({k:v for k,v in bank.items() if k!=key},dict(bank,duplicate=bank[key])):
                self.assertFalse(R["linked_decision"](start,version)["confirmation_ready"])
        bank["used"]=("panel",{},{"phase":"confirmation"})
        self.assertFalse(R["linked_decision"](start,bank)["checks"]["unused"])

    def test_hard_failures(self):
        # Keep optimistic flags intact. Reject a contrary measurement or changed link.
        mutations=[
          ("seen_quality",lambda s,r,a,c,p:s.update(archive_long_control_ids_verified=511)),
          ("seen_quality",lambda s,r,a,c,p:s["pairs"][1]["candidate"].update(foreign_markers=True)),
          ("seen_quality",lambda s,r,a,c,p:s["pairs"][0]["candidate"].update(sampled_peak_gib=12)),
          ("seen_quality",lambda s,r,a,c,p:s["pairs"][0]["candidate"].update(visible_ids=64,stop_id=None,
                                                       stopped=False,reached_limit=True)),
          ("seen_quality",lambda s,r,a,c,p:s["pairs"][0]["candidate"]["raw_slot_correct"].update(Elm=False)),
          ("initial_8k_ttft_s",lambda s,r,a,c,p:s["pairs"][0]["candidate"].update(ttft_s=10.1,
                                                       forced_completion_s=11.1)),
          ("initial_8k_forced_completion_s",lambda s,r,a,c,p:s["pairs"][0]["candidate"].update(
                                                       decode_tps=21,forced_completion_s=12)),
          ("initial_32k_ttft_s",lambda s,r,a,c,p:s["pairs"][2]["candidate"].update(ttft_s=20,
                                                       forced_completion_s=21)),
          ("reverse",lambda s,r,a,c,p:r.update(first_evidence=stamp("substituted"))),
          ("reverse",lambda s,r,a,c,p:r["pairs"][6]["control"].update(predictions_sha256=stamp("other"))),
          ("reverse",lambda s,r,a,c,p:r["pairs"][0]["candidate"].update(ttft_s=11,forced_completion_s=12)),
          ("reverse",lambda s,r,a,c,p:r["pairs"][1]["candidate"].update(decode_tps=float("nan"))),
          ("active",lambda s,r,a,c,p:a["prior"].update(plan=stamp("prior"))),
          ("active",lambda s,r,a,c,p:a["rows"][1].update(prompt_sha256=R["BASELINES"][8192])),
          ("active",lambda s,r,a,c,p:a["rows"][3].update(first_changed_id=63)),
          ("active",lambda s,r,a,c,p:a["rows"][2].update(final_sha256=stamp("changed"))),
          ("active",lambda s,r,a,c,p:a["rows"][3].update(active_bytes=1)),
          ("diagnostic",lambda s,r,a,c,p:p["qualification"]["seen"].update(profile="v32")),
          ("diagnostic",lambda s,r,a,c,p:c.update(evidence_sha256=stamp("prior"))),
          ("diagnostic",lambda s,r,a,c,p:c["rows"][2].update(predictions_sha256=stamp("new IDs"))),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"][2]["candidate"].update(exact=False)),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"][6]["candidate"].update(format_ok=False)),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"][1]["candidate"].update(decode_tps=3,
                                                       forced_completion_s=30)),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"][1]["candidate"].update(ttft_s=30,
                                                       forced_completion_s=31)),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"][0]["candidate"].update(document=2)),
          ("diagnostic",lambda s,r,a,c,p:p["pairs"].pop()),
          ("diagnostic",lambda s,r,a,c,p:p.update(pending_indices=[31])),
        ]
        for index,(key,mutate) in enumerate(mutations):
            with self.subTest(index=index,gate=key):
                first,bank=scenario()
                mutate(first,*(entry[2] for entry in bank.values()))
                result=R["linked_decision"](first,bank)
                self.assertFalse(result["checks"][key])
                self.assertFalse(result["confirmation_ready"])
                self.assertTrue(result["blockers"])

    def test_pinned_evidence(self):
        if ARCHIVE is None:
            self.skipTest("optional --k32 archive not supplied")
        def read(name):
            return json.loads((ARCHIVE/name).read_bytes())
        plan=read("data/plan.json")
        traces=[read(f"data/{i:02}.trace.json") for i in range(18)]
        times=R["intervals"](plan,traces)
        self.assertEqual((times["poll_attempts"],times["exit_misses"]),(1118,2))
        self.assertEqual(times["long"]["over_60s"],7)
        self.assertAlmostEqual(times["long"]["median_s"],446.4234945)
        initial=read("verified.json")
        bank={"primary":("selective",dict(recovery_intervals=times),initial)}
        result=R["review"](bank)
        self.assertTrue(result["decision"]["checks"]["seen_quality"])
        for m in R["METRICS"]:
            self.assertFalse(result["decision"]["checks"]["initial_8k_"+m])
            self.assertTrue(result["decision"]["checks"]["initial_32k_"+m])
            self.assertEqual(result["long"][m]["wins"],3)
        self.assertFalse(result["decision"]["confirmation_ready"])
        for side,want in (("control",[28,37,40,4]),("candidate",[47,47,47,7])):
            self.assertEqual([result["long"][side][k] for k in ("frozen","raw_slot","anywhere","exact")],want)
        t=result["long"]["ttft_s"]
        self.assertAlmostEqual(t["delta_pct"],-3.3760495)
        self.assertAlmostEqual(t["leave_one_out"]["chat"],-0.56408845)
        case=result["cases"][6]["candidate"]
        self.assertEqual(case["stop_ordinal"],49)
        self.assertEqual([s["label"] for s in case["slots"] if not s["frozen"]],["Elm"])
        json.dumps(result,allow_nan=False)
        with self.assertRaises(ValueError):
            R["intervals"](plan,traces[::-1])
        for obj in (times,initial):
            obj["extraneous"]=True
            with self.assertRaises(ValueError):
                R["review"](bank)
            del obj["extraneous"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k32",type=Path)
    args,passthrough=parser.parse_known_args()
    ARCHIVE=args.k32
    unittest.main(argv=["test_review.py",*passthrough])
