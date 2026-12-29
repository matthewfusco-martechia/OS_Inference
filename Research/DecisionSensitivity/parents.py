"""Fixed completed public report summaries. Never load trial data or input files."""
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
G=runpy.run_path(str(HERE/"stage.py"))
X,S,F,check,sha,pin=(G[k] for k in ("X","S","F","require","sha","pin"))
equal=X["equal"]
BANK=S["ROOT"]/"Review/docs/prefill/project-cycle2/evidence"
INDEX={
 "order-01":"e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c",
 "choice-01":"d6eeb95f8ec23882cb9644e435bee8bcc05e802b78a4a162b0ddd4a97a0f4a94",
 "tailv-01":"72c0dc6ba90444d17e42e97552376f5e9a04ad1ef40da0f33ce8ec6986a3992a",
 "digit-01":"7ac94b7444a8d37ea1e2fba70c9a7d0937c4353bfb3d0066ecc77b29a5ccae2c",
 "oldv-01":"13e11509faafce8171106d08094554bb4619d3bcedf0c493a904b41f0831cce6",
 "g-history-01":"caf936f95133833b1e2f2feab8363e882d2660e950031b731770ffbec357f90b",
 "current-01":"828b08950daa33a84963edbaa0910746d034d846fcd26b68e1dba2499fb42643",
 "order-scale-01":"5c2ba235f637c9d85410010acf8e265351488744b1f5f65896c27e81bce60390",
}
GRADER="e1fc0ffd50031de97cab4a2db680f5edfbf8d0a0a8eae73867dd27c323a232ca"


def read(name):
    path=BANK/name
    index=json.loads(G["checked"](path/"index.json",INDEX[name]))
    reg=index["study"]
    data=json.loads(G["checked"](path/"verified.json",index["report_sha256"]))
    done=name in ("order-01","choice-01","digit-01")
    check(data["plan_sha256"]==reg["pin"]==index["files"]["plan.json"]
          and data["evidence_sha256"]==reg["evidence"]==pin(index["files"])
          and reg["stopped"] is (not done) and data["complete"] is done and
          data["release_qualified"] is False and data.get("assisted",False) is False and
          data.get("supplied_history",False) is False and bool(data["failures"])!=done,"report identity")
    return data


def spell(ids):
    visible,_=F["stream"](ids)
    check(all(t==220 or 15<=t<=24 for t in visible),"unsupported visible alphabet")
    return "".join(" " if t==220 else str(t-15) for t in visible).strip()


def score(ids,names,targets):
    # Secondary, strict plain-output cross-check. The unchanged primary scorer,
    # full tokenizer and foreign-marker scan remain external mandatory gates.
    check(len(set(names))==len(set(targets))==len(targets)==len(names)==8,"codebook")
    g=F["grade"](ids,targets)
    text=spell(ids)
    runs=text.split()
    plain=0<len(runs)<=8
    slots={}
    for i,label in enumerate(names):
        u=runs[i] if i<len(runs) else ""
        tag=("unresolved" if not plain else "absent" if not u else
             "correct" if g["raw"][i] else "other_station" if u in targets else
             "malformed" if len(u)!=6 else "other_number")
        slots[label]=dict(slot=i+1,official=g["position"][i],raw_slot=g["raw"][i],anywhere=g["present"][i],
                          observed=tag,source=names[targets.index(u)] if u in targets else None)
    return dict(predictions_sha256=F["stamp"](ids),visible_ids=g["visible"],stop=g["stop"],
                visible=bool(text),exact=g["exact"],correct_positions=sum(g["position"]),
                shape="plain" if plain else "unresolved",format_ok=g["format_ok"],
                numeric_runs=len(runs),malformed_runs=g["malformed_runs"],slots=slots,
                first_field_sha256=sha(text[:text.index(runs[0])+len(runs[0])].encode()) if runs else None)


def fields(row,vals):
    equal({k:row[k] for k in vals},vals,"prior comparison")


def names(row):
    check(sorted(v["slot"] for v in row["slots"].values())==list(range(1,9)),"slot map")
    return sorted(row["slots"],key=lambda k:row["slots"][k]["slot"])


def pair(report):
    return [report["plan_sha256"],report["evidence_sha256"]]


def link(d):
    order,c,v,digit=(d[n] for n in ("order-01","choice-01","tailv-01","digit-01"))
    equal([c["parent_pin"],c["parent_evidence"]],pair(order),"choice parent")
    for n in ("tailv-01","oldv-01","g-history-01","order-scale-01"):
        r=d[n]
        equal([r["order_pin"],r["order_evidence"]],pair(order),"order parent")
    check(len(c["cases"])==len(order["cases"])==6 and len(c["pairs"])==3,"scope")
    # The independently scored exchange has all eight values with unique source
    # labels. Reorder those by the registered slots, never by a treatment output.
    ex=order["cases"][2]
    fields(ex,dict(name="exchange",arm="k32",exact=True,correct_positions=8,stop=151645,visible_ids=55))
    book=dict(zip(names(ex),spell(c["cases"][4]["token_ids"]).split(),strict=True))
    check(len(set(book.values()))==8 and all(len(v)==6 for v in book.values()),"anchor answer")
    controls={}
    for j,index in enumerate((5,1,2)):
        ref,a,b=order["cases"][index],c["cases"][2*j],c["cases"][2*j+1]
        name=("sham","original","exchange")[j]
        labels=names(ref)
        targets=[book[k] for k in labels]
        ids=a["token_ids"]
        grade=score(ids,labels,targets)
        fields(ref,dict(grade,name=name,arm="k32",failures=[]))
        for mode,x in zip(("off","on"),(a,b)):
            fields(x,dict(grade,mode=mode,arm="k32",name=name,token_ids=ids,failures=[]))
            fields(x["state"],dict(anchor_match=True,prompt_sha256=S["PROMPTS"][name],
                  prompt_rows=32704,final_rows=32767,prefill_sha256=a["state"]["prefill_sha256"],
                  final_sha256=a["state"]["final_sha256"],stop_index=grade["visible_ids"]))
        controls[name]=dict(ids=ids,names=labels,target=targets,grade=grade,
                            prompt=a["state"]["prompt_sha256"],prefill=a["state"]["prefill_sha256"],
                            final=a["state"]["final_sha256"])
    ref=controls["sham"]
    ids=ref["ids"]
    gold=F["canonical"](ref["target"])
    check(ids[:42]==gold[:42] and ids[42]!=gold[42] and ids[48]==gold[-1]==151645,"first missed ID")
    dec=c["pairs"][0]["decisions"][0]
    fields(dec,dict(index=42,eligible=True,prefix="correct",emitted=ids[42],expected=gold[42],
                    alternative=ids[42],first_error_here=True,prior_error=None))
    ranks={x["id"]:x for x in dec["selected"]}
    gap=ranks[gold[42]]["score"]-ranks[ids[42]]["score"]
    check(ranks[gold[42]]["rank"]==3 and gap==dec["expected_minus_alternative"]["raw"]==-4.5,"stock logits")
    ref["decision"]=dec
    check(v["plane"]=="value" and len(v["cases"])==3,"V-only coverage")
    for j,(role,r) in enumerate(zip(("reference","shadow","bf16"),v["cases"])):
        fields(r,dict(score(r["token_ids"],ref["names"],ref["target"]),name="sham",arm="k32",mode=role))
        fields(r["state"],dict(prompt_sha256=ref["prompt"],prefill_sha256=ref["prefill"]))
        if j<2:
            fields(r,dict(token_ids=ids,failures=[]))
            fields(r["state"],dict(final_sha256=ref["final"]))
    delta=[i for i,(x,y) in enumerate(zip(ids,v["cases"][2]["token_ids"],strict=True)) if x!=y]
    compare=v["triplets"][0]["comparison"]
    check(delta==compare["differing_indices"]==[63] and compare["candidate_checked"] is True and
          len(compare["changed_final_planes"])==234 and compare["controls_match"] is True,"late change")
    check(len(digit["cases"])==4,"width contrasts")
    for i,row in enumerate(digit["cases"]):
        branch=0 if i<2 else 2
        fields(row,dict(name="original",arm="k32" if i<2 else "g32",failures=[],
                        token_ids=digit["cases"][branch]["token_ids"]))
    k,g=[digit["cases"][i]["token_ids"] for i in (0,2)]
    check(k==controls["original"]["ids"] and k[:43]==g[:43] and k[43]!=g[43] and
          g[42]==F["canonical"](controls["original"]["target"])[42],"width attribution")
    missing={}
    for name,idx in (("oldv-01",0),("g-history-01",0),("current-01",1),("order-scale-01",1)):
        rows=d[name]["cases"]
        check(len(rows)==idx+1 and rows[-1]["phase"]=="collect" and
              rows[-1]["failures"]==["load"] and "token_ids" not in rows[-1],"incomplete contrast")
        missing[name]=dict(stopped_index=idx,scored_treatment=False)
    return ref,dict(unique_sham_demands=1,sham_control_fields=ref["grade"]["correct_positions"],
                    correct_prefix=42,stock_target_rank=3,stock_target_gap=gap,
                    target_digit_alternatives=sum(v[0]==ref["target"][6][0] for v in book.values()),
                    wrong_digit_alternatives=sum(int(v[0])+15==ids[42] for v in book.values()),
                    first_stop=48,final64_values_only_differing_indices=delta,
                    final64_values_changed_final_planes=234,final64_values_scored_gain=False,
                    joined_width_first_difference=43,joined_width_common_history_at_48=False,
                    holds=missing,isolated_positive_demonstrated=False,launch_allowed=False)


def frozen():
    G["checked"](S["OLD"]/"ProjectListOrder/study.py",GRADER)
    return link({n:read(n) for n in INDEX})


if __name__=="__main__":
    import sys
    sys.stdout.buffer.write(G["encode"](frozen()[1]))
