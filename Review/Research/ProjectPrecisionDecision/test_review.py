"""Immutable published reports + in-memory synthetic extensions only."""
from copy import deepcopy
from pathlib import Path
import json
import runpy
import unittest

V=runpy.run_path(str(Path(__file__).with_name("review.py")))
B=V["public_bank"]()
R=V["review"]
H=V["H"]
S=B["k32-02"][2]
C=B["panel-01"][2]
BASE=dict(plan_sha256="1"*64,evidence_sha256="2"*64,release_qualified=False)
stamp=V["digest"]


def panel(gains=(),loss=None,resource=None,stop_only=False):
    q=dict(seen=dict(plan=H["PLAN"],evidence=H["EVIDENCE"],profile="k32"),
           diagnostic=dict(V["identity"](C),g64=V["G64"]))
    rows,pairs,bad=[],[],[]
    for i,original in enumerate(C["rows"]):
        a=deepcopy(original)
        b=dict(deepcopy(a),group="k32")
        label,=a["fields"]
        b["ttft_s"]-=.1
        b["forced_completion_s"]-=.1
        if i in gains or i==loss:
            b["predictions_sha256"]=stamp(["synthetic",i])
            if stop_only and i==loss:
                b.update(stopped=False,reached_limit=True,visible_ids=64,stop_id=None)
                b["details"].update(visible_ids=64,stop=None)
            else:
                yes=i in gains
                text=b["expected"][label] if yes else "000000"
                b.update(exact=yes,correct_positions=int(yes),fields={label:yes},raw_slot_correct={label:yes},
                         format_ok=True,raw_runs=[text],visible_text=text,visible_ids=6)
                b["details"].update(exact=yes,visible_ids=6,kind="target" if yes else "malformed",
                                    bare_code=True,other_station=None)
        for r in ([a,b] if i%4 in (0,3) else [b,a]):
            rows.append(r)
            if len(rows)-1==resource:
                r["sampled_peak_gib"]=12
                bad.append(dict(name=r["name"],group=r["group"],memory=True,privacy=False))
                break
        if len(rows)%2:
            break
        eq=b["predictions_sha256"]==a["predictions_sha256"]
        losses=[label] if i==loss and not stop_only else []
        checks=(["stopped"] if stop_only else ["exact"]) if i==loss else []
        pairs.append(dict(control=a,candidate=b,name=a["name"],n=32704,strict_gain=i in gains,
                          strict_loss=bool(losses),gained=[label] if i in gains else [],lost=losses,
                          lost_checks=checks,raw_slot_losses=losses,same_forced_ids=eq,
                          different_ids=int(not eq),first_changed_index=None if eq else 0))
        if i==loss:
            bad.append(dict(name=a["name"],quality_loss=True))
        if bad:
            break
    return dict(BASE,phase="diagnostic",qualification=q,rows=rows,pairs=pairs,processes=len(rows),
                pending_indices=list(range(len(rows),32)),failures=bad,
                complete=not bad,paired_quality_preserved=not bad)


def eight(slower=False):
    orig={}
    for arm,role in zip(("g64","k32"),H["ROLES"]):
        v=S["pairs"][0][role]
        orig[arm]=dict(score=v,ttft_s=v["ttft_s"],forced_s=v["forced_completion_s"])
    t=dict(A=4.,B=3.75,C=4.25,D=3.8 if slower else 3.5)
    rows=[]
    audit=B["audit-k32-01"][2]["rows"][0]
    for i,c in enumerate("ABDCABDCBCADCDBADACB"):
        arm,mode=V["CELLS"][c]
        ids=deepcopy(orig[arm]["score"])
        hashes={k+"_sha256":(audit.get(k+"_sha256") if arm=="k32" and k!="active" else stamp([arm,k]))
                if i<4 else None for k in ("prefill","final","active")}
        rows.append(dict(hashes,name="baseline",index=i,cell=c,arm=arm,mode=mode,block=i//4,audit=i<4,
                         score=ids,power="AC Power",peak_bytes=91,allocated_bytes=ids["allocated_bytes"],
                         first_changed_id=None,swapouts=0,failures=[],ttft_s=t[c],forced_s=t[c]+2))
    comps={a+b:dict(clocks={k:dict(worst_mean_delta_pct=100*((t[b]+z)/(t[a]+z)-1))
                            for z,k in [(0,"ttft_s"),(2,"forced_s")]}) for a,b in ("AB","AC","AD","BD","CD")}
    d=dict(comparisons=comps,warrants_follow_up_8k_only=not slower)
    return dict(BASE,cases=rows,parent_pin=H["PLAN"],parent_evidence=H["EVIDENCE"],documents=1,
                original=orig,original_gate_unchanged=True,original_first_changed_id=32,original_changed_ids=32,
                failures=[],pending=[],complete=True,timing_diagnostic=d,timing_eligible=False,eligible_for_unseen=False)


def fast():
    f=deepcopy(B["fast-k32-01"][2])
    rows=f["rows"]
    rows.append(dict(deepcopy(rows[-1]),arm="reference",index=7))
    for i in range(8):
        r=rows[i^1]
        t=10. if r["arm"]=="reference" else 9.
        rows.append(dict(r,index=i+8,audit=False,cache=None,ttft_s=t,forced_completion_s=t+3,decode_tps=21.))
    f.update(BASE,attempts=16,checked_processes=16,processes=16,compared_ids=1024,matched_ids=1024,
             failures=[],partial=False,complete=True,timed_pairs=4,audit_pairs=4,matched_active_pairs=4,
             faster_screen=True,matched_through_stop_pairs=8,pairs=[{} for _ in range(8)])
    return f


def add(kind,r):
    return R(dict(B,test=(kind,{},r)))


def width():
    rows=[]
    for j,p in enumerate(S["pairs"][1:],1):
        for profile in ((1,0) if j%4 in (0,1) else (0,1)):
            role=H["ROLES"][profile]
            score=p[role]
            rows.append(dict(case=p["name"],index=len(rows),arm=("g64","k32")[profile],
                 prior_index=2*j+(profile^int(j%4>=2)),ids_sha256=score["predictions_sha256"],
                 matched_anchor=True,matching_ids=64,first_changed_index=None,forced_completion_s=13.,
                 ttft_s=10.,decode_tps=21.,allocation_bytes=score["allocated_bytes"],matched_through_stop=True,
                 strict=score["exact"],fields=score["fields"],raw_slots=score["raw_slot_correct"],
                 correct=score["correct_positions"],stop_id=score["stop_id"],visible_ids=score["visible_ids"],
                 foreign_marker=False,sampled_peak_gib=10.,failures=[]))
    return dict(BASE,prior=dict(plan=H["PLAN"],evidence=H["EVIDENCE"]),rows=rows,pairs=[{}]*8,complete=True,
                partial=False,attempts=16,processes=16,compared_ids=1024,matched_ids=1024,no_mean_loss=True,failures=[])


def service(n,registration):
    packed=n==10
    k=(3 if n==5 else 6)
    jobs=[]
    for i in range(n):
        idx,arm=V["PACKED"][i] if packed else (i,None)
        names=["agent_a","agent_b","chat_short"]
        forced=n==14 and i in (0,1,2,6,7)
        tasks={task:dict(emitted=64 if forced else 7 if task=="chat_short" else 28,
                         score=dict(exact=True,stopped=True)) for task in (names if i>=k else [names[idx%3]])}
        jobs.append(dict(index=i,exact=len(tasks),count=len(tasks),case_index=idx,arm=arm,all_visible=True,
                         tasks=tasks,forced=forced,failures=[]))
    return dict(registration,n=32704,runs=jobs,failures=[],verified=n,complete=True,contract_verified=True,
                timing_eligible=False,release_qualified=False,pending=[],cancelled_prefix_ids={5:8,10:16,14:4}[n])


class Test(unittest.TestCase):
    def test_pinned(self):
        before=stamp(B)
        d=R(B)
        self.assertEqual(d["screen"]["by_size"]["32704"]["fields"],[28,47])
        self.assertEqual(d["screen"]["through_stop_same"],5)
        self.assertEqual(d["screen"]["forced_equal"],0)
        self.assertEqual(d["panel_control"]["by_label"]["Elm"]["prior_correct"],4)
        self.assertEqual([x["correct"][1] for x in d["orders"]],[7,8,6])
        self.assertTrue(d["decision"]["review_diagnostic_only"])
        self.assertFalse(d["decision"]["confirmation_ready"])
        self.assertEqual(before,stamp(B))
        json.dumps(d,allow_nan=False)

    def test_late_loss_wins_nothing(self):
        for i in (1,15):
            q=add("panel",panel([0,3,6],i))
            d=q["panel"]["test"]
            self.assertEqual(d["total"]["vetoes"],[i])
            self.assertEqual(d["cells"][i]["label"],"Ash")
            self.assertEqual(d["pending_indices"],list(range(2*i+2,32)))
            self.assertTrue(q["decision"]["panel_vetoes"])
            self.assertFalse(q["decision"]["review_diagnostic_only"])
            self.assertIsNone(d["clocks_hold"])
        self.assertEqual((d["total"]["g64_correct"],d["total"]["k32_correct"]),(12,14))

    def test_same_exact_but_lost_stop(self):
        d=add("panel",panel([0],1,stop_only=True))["panel"]["test"]
        self.assertEqual(d["total"]["losses"],[])
        self.assertEqual(d["total"]["vetoes"],[1])
        self.assertEqual(d["cells"][1]["correct_stop"],[True,False])

    def test_first_reverse_launch_unsafe(self):
        d=add("panel",panel(resource=2))["panel"]["test"]
        self.assertEqual(d["total"]["compared"],1)
        self.assertEqual(d["cells"][1]["unattempted"],["g64"])
        self.assertEqual(d["cells"][1]["status"],"unsafe")
        self.assertFalse(d["paired_preserved"])

    def test_no_transfer_credit(self):
        d=add("panel",panel([0]))
        self.assertTrue(d["panel"]["test"]["qualifies_diagnostic"])
        self.assertTrue(d["decision"]["checks"]["diagnostic"])
        self.assertFalse(d["decision"]["confirmation_ready"])
        self.assertFalse(add("panel",panel())["panel"]["test"]["qualifies_diagnostic"])

    def test_changed_scope_lineage_or_stop(self):
        for where in ("phase","parent","g64","order","continued","loss"):
            r=panel([0],1)
            if where=="phase": r["phase"]="other"
            if where=="parent": r["qualification"]["seen"]["evidence"]="f"*64
            if where=="g64": r["rows"][0]["predictions_sha256"]="5"*64
            if where=="order": r["rows"][2:]=r["rows"][2:][::-1]
            if where=="continued":
                r["rows"].append(panel()["rows"][4])
                r.update(processes=5,pending_indices=list(range(5,32)))
            if where=="loss": r["pairs"][1]["lost"]=[]
            with self.subTest(where=where),self.assertRaises(ValueError):
                add("panel",r)

    def test_factorial_orders_and_8k_hold(self):
        d=add("control8k",eight())
        self.assertEqual(d["decision"]["packed_8k_followup"],["test"])
        self.assertFalse(d["decision"]["checks"]["initial_8k_ttft_s"])
        q=add("control8k",eight(True))["control8k"]["test"]
        self.assertFalse(q["followup_supported"])
        self.assertEqual(q["metric_holds"],[["BD","ttft_s"],["BD","forced_s"]])
        r=eight()
        r["cases"][5]["ttft_s"]+=.1
        with self.assertRaises(ValueError):
            add("control8k",r)

    def test_8k_last_forced_id_is_not_a_wrong_answer(self):
        r=eight()
        cases=r["cases"][:4]
        cases[-1]["score"]["predictions_sha256"]="f"*64
        cases[-1].update(first_changed_id=63,failures=["anchor_drift"])
        r.update(cases=cases,complete=False,pending=list(range(4,20)),timing_diagnostic=None,
                 failures=[dict(index=3,codes=["anchor_drift"])])
        q=add("control8k",r)["control8k"]["test"]
        self.assertTrue(q["observations"][-1]["exact"])
        self.assertFalse(q["observations"][-1]["forced_equal"])
        self.assertEqual(len(q["unattempted"]),16)
        self.assertFalse(q["comparisons"])

    def test_fast_separate_registrations(self):
        f=add("fast-k32",fast())["fast"]
        a,b=f["fast-k32-01"],f["test"]
        self.assertEqual((a["observations"][7]["status"],a["compared_ids"],a["strict"]),
                         ("spent_without_result",448,5))
        self.assertEqual((b["matched_ids"],b["strict"]),(1024,12))
        self.assertEqual(b["matching_but_wrong"],["archive_logbook"])
        self.assertTrue(b["timing_screen"])
        r=fast()
        r["rows"][7]["cache"]["final_sha256"]="1"*64
        with self.assertRaises(ValueError):
            add("fast-k32",r)

    def test_no_relabelled_failure(self):
        r=fast()
        r["rows"][5]["strict"]=True
        with self.assertRaises(ValueError):
            add("fast-k32",r)
        b=deepcopy(B)
        b["fast-k32-01"][2]["evidence_sha256"]="a"*64
        with self.assertRaises(ValueError):
            R(b)

    def test_native_width_order(self):
        w=width()
        r=add("native-width",w)["native_width"]["test"]
        self.assertEqual((r["matched_ids"],r["strict"]),(1024,11))
        w["rows"][0]["ttft_s"]+=.25
        w["rows"][0]["forced_completion_s"]+=.25
        with self.assertRaises(ValueError):
            add("native-width",w)
        w["no_mean_loss"]=False
        self.assertFalse(add("native-width",w)["native_width"]["test"]["timing_screen"])

    def test_receiver_requires_complete_fast_registration(self):
        sk=dict(pin="3"*64,stamp="4"*64)
        re=dict(pin="5"*64,stamp="6"*64)
        f=fast()
        ref=dict(pin=f["plan_sha256"],stamp=f["evidence_sha256"],screen=f["prior"])
        packed=dict(service(10,dict(pin="7"*64,stamp="8"*64)),parent=dict(re,shared=sk,fast=ref),
                    comparison=dict(evaluated=True,misses=["loaded maximum sampled peak increased"],
                                    followup_warranted=False))
        b=dict(B,fast=("fast-k32",{},f),a=("shared-k32",{},service(14,sk)),
               b=("receiver",{},dict(service(5,re),parent=sk)),c=("shared-packed",{},packed))
        r=R(b)["service"]["c"]
        self.assertFalse(r["followup"])
        self.assertEqual(r["completed_tasks"],{"natural":18,"forced":0})
        old=B["fast-k32-01"][2]
        ref.update(pin=old["plan_sha256"],stamp=old["evidence_sha256"])
        with self.assertRaises(ValueError):
            R(b)

    def test_clean_negative_or_operational_failure(self):
        order=B["order-01"][2]
        case=next(r for r in order["cases"] if r["arm"]=="k32" and r["name"]=="sham")
        holds=["birch_not_recovered","no_positional_gain"]
        rows=[dict(deepcopy(case),index=i,mode=m) for i,m in enumerate(("reference","shadow","bf16"))]
        rows[2].update(quality=dict(quality_holds=holds,changes={k:dict(lost=[],gained=[]) for k in
                        ("official","raw_slot","anywhere")}),failures=holds,
                        comparison=dict(controls_match=True,candidate_checked=True))
        pilot=dict(BASE,parent_pin=order["plan_sha256"],parent_evidence=order["evidence_sha256"],cases=rows,
                   timing_eligible=False,eligible_for_unseen=False,pending=list(range(3,9)),complete=False,
                   failures=[dict(index=2,codes=holds)])
        d=add("early-keys",pilot)["ordered_interventions"]
        self.assertEqual(d["next_for_review"],"tail-values")
        rows[2]["failures"]=pilot["failures"][0]["codes"]=holds+["memory"]
        self.assertIsNone(add("early-keys",pilot)["ordered_interventions"]["next_for_review"])
        with self.assertRaises(ValueError):
            add("tail-values",pilot)


if __name__=="__main__":
    unittest.main()
