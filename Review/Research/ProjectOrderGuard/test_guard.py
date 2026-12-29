"""CPU-only mutations of the published G64 controls. No paired capture needed."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

G=runpy.run_path(str(Path(__file__).with_name("guard.py")))
P=G["P"]
C,get=G["package"](G["ROOT"],"panel-01")
check=G["crossed"]


def fixture(loss=None,cap=False,unsafe=None):
    """Synthesize all four gains, a post-stop-only change and an optional terminal veto."""
    qualification=dict(seen=dict(plan=P["H"]["PLAN"],evidence=P["H"]["EVIDENCE"],profile="k32"),
                       diagnostic=dict(P["identity"](C),g64=P["G64"]))
    pairs,rows,streams,issues=[],[],[],[]
    for i,original in enumerate(C["rows"]):
        a=deepcopy(original)
        b=dict(deepcopy(a),group="k32")
        label,=a["fields"]
        x=get(f"{i:02}.result.json")["token_ids"]
        y=list(x)
        gain=not a["exact"]
        if i==loss and cap:
            y=x[:6]+[220]*58
            b.update(stopped=False,reached_limit=True,visible_ids=64,stop_id=None,
                     visible_text=a["visible_text"]+" "*58)
            b["details"].update(visible_ids=64,stop=None)
        elif gain or i==loss:
            text=b["expected"][label] if gain else "000000"
            y=[int(d)+15 for d in text]+[151645]+[220]*57
            b.update(exact=gain,fields={label:gain},correct_positions=int(gain),
                     raw_slot_correct={label:gain},format_ok=True,raw_runs=[text],
                     visible_text=text,visible_ids=6,stop_id=151645)
            b["details"].update(exact=gain,visible_ids=6,kind="target" if gain else "malformed",
                                bare_code=True,other_station=None)
        elif i==1:
            y[20]=(y[20]+1)%100
        b["predictions_sha256"]=G["A"]["stamp"](y)
        sequence=[(a,x),(b,y)]
        for r,s in (sequence if i%4 in (0,3) else sequence[::-1]):
            rows.append(r)
            streams.append(s)
            if len(rows)-1==unsafe:
                r["sampled_peak_gib"]=12
                issues.append(dict(name=r["name"],group=r["group"],memory=True,privacy=False))
                break
        if len(rows)%2:
            break
        lost=[label] if i==loss and not cap else []
        checks=(["stopped"] if cap else ["exact"]) if i==loss else []
        changes=[j for j in range(64) if x[j]!=y[j]]
        lo,hi=sorted([a["visible_ids"],b["visible_ids"]])
        pairs.append(dict(control=a,candidate=b,name=a["name"],n=32704,
                          strict_gain=gain,strict_loss=bool(lost),gained=[label] if gain else [],
                          lost=lost,lost_checks=checks,raw_slot_losses=lost,same_forced_ids=x==y,
                          first_changed_index=changes[0] if changes else None,different_ids=len(changes),
                          different_before_either_stop=sum(j<lo for j in changes),
                          different_after_both_stops=sum(j>hi for j in changes)))
        if i==loss:
            issues.append(dict(name=a["name"],quality_loss=True))
        if issues:
            break
    return dict(phase="diagnostic",qualification=qualification,plan_sha256="1"*64,
                evidence_sha256="2"*64,release_qualified=False,rows=rows,pairs=pairs,
                processes=len(rows),pending_indices=list(range(len(rows),32)),failures=issues,
                complete=not issues,paired_quality_preserved=not issues),streams


class Guard(unittest.TestCase):
    def test_one_document_three_orders(self):
        r=G["review"]()
        self.assertFalse(r["release_qualified"])
        p=r["ordered"]["profiles"]
        self.assertEqual(p["g64"]["all_three"],["Oak","Pine"])
        self.assertEqual([x["sixth"]["start"] for x in p["g64"]["rows"].values()],[59,59,58])
        change=p["g64"]["changes"]["original_to_sham"]
        self.assertEqual((change["net"],change["gained"],change["lost"]),(0,["Alder"],["Maple"]))
        k=p["k32"]["rows"]
        self.assertEqual([x["slots"] for x in k.values()],[7,8,6])
        self.assertEqual([x["first_mismatch_to_bare_list_and_stop"] for x in k.values()],[48,None,42])
        self.assertEqual([x["single_deletion"] for x in k.values()],["Elm",None,"Birch"])
        self.assertEqual([x["final_code_present"] for x in k.values()],[False,True,True])
        panel=r["singletons"]
        self.assertEqual([d["g64_correct"] for d in panel["documents"]],[2,3,4,3])
        self.assertIsNone(panel["k32_all_four_stopped_exact"])

    def test_alignment_requires_all_digits_and_stop(self):
        _,raw=G["package"](G["ROOT"],"order-01")
        ids=raw("05.result.json")["token_ids"]
        ref=G["A"]["reference"]("sham")
        for i,t in [(42,15+(ids[42]-14)%10),(48,220)]:
            y=list(ids)
            y[i]=t
            self.assertIsNone(G["deletion"](y,ref[1],ref[0]))
        ids[3]=True
        with self.assertRaises(ValueError):
            G["observed"](ids)

    def test_last_loss_survives_positive_net(self):
        doc,seq=fixture(15)
        r=check(C,doc,seq)
        self.assertEqual(sum(d["k32_correct"] for d in r["documents"]),15)
        self.assertEqual(r["documents"][-1]["losses"],[15])
        self.assertFalse(r["loss_free_complete"])
        doc.update(complete=True,paired_quality_preserved=True,failures=[])
        with self.assertRaises(ValueError):
            check(C,doc,seq)

    def test_capped_exact_is_a_veto(self):
        r=check(C,*fixture(15,cap=True))
        self.assertEqual(sum(d["k32_correct"] for d in r["documents"]),16)
        self.assertEqual(r["k32_all_four_stopped_exact"],3)
        self.assertEqual(r["documents"][-1]["vetoes"],[15])
        self.assertFalse(r["loss_free_complete"])
        self.assertEqual(r["paired_id_changes"][-1]["phase"],"stop")

    def test_post_stop_change_and_false_offsets(self):
        doc,seq=fixture()
        r=check(C,doc,seq)
        d=r["paired_id_changes"][1]
        self.assertEqual((d["forced_id"],d["through_stop_id"],d["phase"]),(20,None,"post_stop"))
        for key,value in [("first_changed_index",21),("different_after_both_stops",0),
                          ("different_before_either_stop",1)]:
            bad=deepcopy(doc)
            bad["pairs"][1][key]=value
            with self.assertRaises(ValueError):
                check(C,bad,seq)

    def test_no_credit_for_incomplete_group(self):
        r=check(C,*fixture(unsafe=8))
        self.assertEqual(r["complete_documents"],1)
        self.assertIsNone(r["documents"][1]["k32_correct"])
        self.assertEqual(r["documents"][1]["protected_cells_not_compared"],[4,5,7])
        self.assertIsNone(r["k32_all_four_stopped_exact"])

    def test_wrong_phase_misaligned_or_unbound(self):
        doc,seq=fixture()
        for streams in [seq[:-1],seq[::-1]]:
            with self.assertRaises(ValueError):
                check(C,doc,streams)
        with self.assertRaises(ValueError):
            check(C,dict(doc,phase="other"),seq)
        doc["rows"][0]["position"]=18138
        with self.assertRaises(ValueError):
            check(C,doc,seq)


if __name__=="__main__":
    unittest.main()
