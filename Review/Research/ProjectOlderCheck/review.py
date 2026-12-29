"""Keep the original K negative and the conditional V-only trial distinct."""
from pathlib import Path
import runpy

V = runpy.run_path(str(Path(__file__).resolve().parent.parent/"ProjectOlderValues/study.py"))
G,K,R,encode,digest,read,check = (V[k] for k in ("G","K","R","encode","digest","read","check"))


def link(parent,r,child):
    """Rebuild the exact changes allowed after the single qualified sham failure."""
    p=digest(encode(parent))
    s=r["evidence_sha256"]
    check(r["plan_sha256"]==p and R["stamp"](s) and G["disposition"](r)=="scored_negative"
          and not r["complete"] and parent["study"]=="older-keys" and parent["stage"]==K["STAGE"]
          and parent["runner"]==G["RUNNER"] and r["keys"]==parent["keys"]
          and (r["parent_pin"],r["parent_evidence"])==G["VALUES"],"older-key negative")
    a,b,c=r["cases"]
    check(a["token_ids"]==b["token_ids"] and a["token_ids"][:42]==c["token_ids"][:42]
          and a["state"]["cut_sha256"]==b["state"]["cut_sha256"] and c["state"]["changed_samples"]>0
          and c["comparison"]["changed_cut_planes"]>0,"parent control or state")
    prefix=dict(pin=p,evidence=s,stage=parent["stage"],binary=parent["registered_cli"]["k32"],
                holds=c["failures"],first_difference=c["comparison"]["first_difference"],
                cut=a["state"]["cut_sha256"],candidate_ids=c["predictions_sha256"],
                sidecar=b["state"]["sidecar_sha256"],inputs=b["state"]["inputs_sha256"],
                samples=[x["state"]["samples_sha256"] for x in (b,c)])
    binary=child["registered_cli"]["k32"]
    check(R["stamp"](binary) and binary not in (prefix["binary"],parent["keys"]["binary"],
                                               parent["values"]["binary"]),"reused binary")
    expected=dict(parent,study="older-values",runner=digest(read(V["HERE"]/"study.py")),gate=V["S"]["GATE"],
                  key_runner=G["RUNNER"],stager=V["STAGER"],stage=V["STAGE"],plane="value",tags=V["TAGS"],
                  registered_cli={"k32":binary},older=prefix,parent_pin=p,parent_evidence=s,
                  build_inputs=digest(V["inputs"](parent["objects"])))
    check(encode(expected)==encode(child),"different value registration")
    return prefix


def validate(plan,d,p,s,stopped,check_rows):
    check_rows(d,p,s,stopped)
    fields=("study","plane","order_pin","order_evidence","parent_pin","parent_evidence",
            "keys","choice_index","stage","values","older")
    check(encode({k:d[k] for k in fields})==encode({k:plan[k] for k in fields}) and
          d["study"]=="older-values" and d["plane"]=="value" and d["stage"]==V["STAGE"]
          and d["parent_disposition"]=="scored_negative" and d["disposition"]==G["disposition"](d)
          and (d["disposition"]=="recovered_for_review") is (not stopped),"V-only decision")
    previous=plan["older"]
    for i,row in enumerate(d["cases"]):
        if "token_ids" not in row:
            check(row["failures"] and stopped,"missing value observation")
            continue
        mode=R["SCHEDULE"][i][1]
        check(row["mode"]==mode and row["plane"]=="value" and type(row["tag"]) is int and
              row["tag"]==V["TAGS"][mode],"V-only witness")
        t=row["state"]
        if i<2:
            check((t["cut_sha256"]!=previous["cut"])==("parent_cut_drift" in row["failures"]),
                  "older-key cut")
        if i:
            reused=(t["sidecar_sha256"]==previous["sidecar"] or
                    t["inputs_sha256"]==previous["inputs"] or t["samples_sha256"] in previous["samples"])
            check(reused==("older_key_witness_reused" in row["failures"]),"reused key observations")
    return d


def resolve(bank,plan,prior,older_parents,older_check,parse):
    older=prior(bank,plan["parent_pin"],plan["parent_evidence"],("older-keys",),allow_stopped=True)
    path=Path(older[0])
    parent=parse(read(path/"plan.json",older[1]))
    flags=older_parents(bank,parent)
    index=parse(read(path.parent/"index.json"))
    check(index["study"]==dict(kind="older-keys",pin=older[1],evidence=older[2],stopped=True),
          "parent disposition")
    r=parse(read(path.parent/"verified.json",index["report_sha256"]))
    older_check(r,older[1],older[2],True)
    link(parent,r,plan)
    return [*flags,"--older",*older]
