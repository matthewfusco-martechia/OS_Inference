"""Offline contrasts of paired controls and asymmetric layouts, including failed quality pairs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
if sha256((HERE/"screen.py").read_bytes()).hexdigest()!="52cf60dee55951698418f6a7946263df3e6026da0ad485f5cb29bbdaba2ebeca":
    raise ValueError("screen source")
s = runpy.run_path(str(HERE/"screen.py"))
check,g = s["check"],s["g"]
HISTORY = "a5adab41783c7b860ad8565e8e9f406e6c4505cbdcb98ab0cc6e304117bc1b42"


def classify(values):
    """A pattern describes equality across the four settings. It cannot identify an internal layer."""
    if set(values)!={"g64","k32","v32","g32"}:
        return "incomplete"
    a,b,c,d = (values[k] for k in ("g64","k32","v32","g32"))
    if a==b==c==d:
        return "unchanged"
    if a==c and b==d:
        return "tracks_key_width"
    if a==b and c==d:
        return "tracks_value_width"
    if a==b==c:
        return "both_changes_required_here"
    return "mixed"


def analyze(tokenizer,arms):
    past = g["Study"](s["ROOT"],tokenizer)
    past.replay(s["EVIDENCE"],s["PARENT"],evidence=HISTORY)
    previous = past.registered(s["EVIDENCE"],s["PARENT"])
    old,_,_ = past.history(s["EVIDENCE"],s["PARENT"],previous,18)
    studies = {}
    cases = {key:{"g64":old[key+(64,)][0]["token_ids"],"g32":old[key+(32,)][0]["token_ids"]}
             for key in s["ORDER"]}
    for root,pin,evidence in arms:
        root = Path(root)
        profile = json.loads(g["bounded"](root/"plan.json",pin))["profile"]
        check(profile not in studies,"duplicate arm")
        run = s["Screen"](tokenizer,profile)
        count = len(list(root.glob("*.trace.json")))
        review = run.replay(root,pin,partial=count<18,evidence=evidence)
        check(all(issue["failures"]==["quality_loss"] for issue in review["failures"]),
              "integrity, privacy, or resource failure")
        data,_,_ = run.history(root,pin,run.registered(root,pin),count)
        studies[profile] = dict(plan=pin,evidence=evidence,pairs=len(review["pairs"]),
                                pending=review["pending_indices"],failed=review["failures"])
        for pair in review["pairs"]:
            key = (pair["n"],pair["name"])
            check(cases[key]["g64"]==data[key+(64,)][0]["token_ids"],"historical control disagreement")
            cases[key][profile] = data[key+(profile,)][0]["token_ids"]
    results = []
    for (n,name),streams in cases.items():
        _,case,_,_ = past.data[n,name]
        samples = {}
        for group,ids in streams.items():
            score,_,answer = past.lib["evaluate"](past.tok,name,case,ids)
            end = score["visible_ids"]
            diff = next((i for i,(a,b) in enumerate(zip(streams["g64"],ids,strict=True)) if a!=b),None)
            samples[group] = dict(first_id=ids[0],first_changed_index=diff,strict=score["exact"],
                                  correct=score["correct_positions"],stop=ids[end] if end<64 else None,
                                  visible_ids=end,answer=answer)
        def pattern(field):
            return classify({k:v[field] for k,v in samples.items()})
        results.append(dict(n=n,name=name,samples=samples,first_id_pattern=pattern("first_id"),
                            strict_pattern=pattern("strict"),answer_pattern=pattern("answer")))
    return dict(studies=studies,previous_plan=s["PARENT"],previous_evidence=HISTORY,cases=results,
                scope="Matched answers only. Historical G32 and G64 come from an earlier experiment. "
                      "New arms enter only as complete pairs with all 64 G64 IDs reproduced. The first "
                      "prediction comes before native decode. A later difference can still originate in "
                      "the prompt cache. Equal replies do not prove matching hidden states.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--arm",nargs=3,action="append",metavar=("DIR","PIN","EVIDENCE"),default=[])
    args=p.parse_args()
    print(json.dumps(analyze(args.tokenizer,args.arm),indent=2,allow_nan=False))
