"""Render the pinned 32K cohort, independently of future edited-answer probes."""
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SOURCE = HERE/"review.py"
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!="eea1703d105014e8263a5d1b36d50071d323432d374020d365df3c0fd06176ba":
    raise ValueError("strict comparison source")
Q = runpy.run_path(str(SOURCE))
STAMP = "401730eccec9d22d9dd16c4b780f319a5ffb3c392b5805443104c0744a961348"


def snapshot():
    report = Q["review"]()
    verify(report)
    path = HERE/"report.json"
    if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=STAMP:
        raise ValueError("changed public summary")
    return report


def verify(r):
    raw = (json.dumps(r,sort_keys=True,indent=2)+"\n").encode()
    if sha256(raw).hexdigest()!=STAMP:
        raise ValueError("different cohort, score or policy")


def display(r,table):
    verify(r)
    pairs,quality = r["paired_outcomes"],r["paired"]
    fails = r["failures"]
    short = [x for x in fails if x["missing_slot"]]
    only = [x for x in fails if x["status"]=="last_only"]
    early = [x for x in short if x["final"]=="earlier"]
    lines = []
    def frac(v,k,of):
        return f'{v[k]}/{v[of]}'
    for arm,label in (("g64","G64"),("k32","K32/V64")):
        v = quality[arm]
        lines.append([label,frac(v,"exact_stopped","demands"),frac(v,"stopped","demands"),
                      *[frac(v,k,"slots") for k in ("official","raw","anywhere")]])
    out = ["<h3>Which 32K questions improved?</h3>",
           f'<p>One vote per full prompt digest. The frozen set covers {r["unique_demands"]} requests in '
           f'{r["forced_replies"]} fixed-length and {r["natural_replies"]} natural replies. '
           'The paired comparison below excludes two edits with a G64 control only in this set. '
           'All documents were previously seen.</p>',
           table(["Cache","Strict with stop","Stopped","Scored fields","Raw positions","Present anywhere"],
                 lines,"Same ten requests per profile. Field counts give credit for individual codes. "
                 "Strict credit requires the complete ordered answer and a stop."),
           f'<p>K32 kept {len(pairs["retained"])} strict successes, gained {len(pairs["gain"])}, '
           f'lost {len(pairs["loss"])} and missed {len(pairs["missed_both"])} on both profiles. '
           'These results measure a precision change. They give no speed or release credit.</p>',
           f'<details><summary>Why the last code can look missing · {len(fails)} failed combinations</summary>',
           f'<p>Including the two G64 edits, {len(short)} failed combinations had fewer numeric runs than requested. '
           f'{len(early)} of those already contained the last code earlier. Only {len(only)} ended one code '
           'short after a correct prefix. Raw positions keep malformed runs. The original score extracts '
           'complete six-digit codes first. Repeated executions count once per profile.</p>']
    tag = {"malformed":"Wrong digit count","cap":"No stop by 64","last_only":"Final code omitted",
           "identity_or_order":"Wrong code or order","other_literal":"Different numeric code"}
    label = {"absent":"Absent","earlier":"Early","on_slot":"In place"}
    rows = [[escape(x["name"].replace("_"," ")),x["profile"].upper(),tag[x["status"]],
             frac(x,"official","slots"),frac(x,"raw","slots"),label[x["final"]],
             str(x["forced"]),str(x["natural"])] for x in fails]
    out.append(table(["Request","Keys","Failure","Scored","Raw","Last code","Fixed","Natural"],
                     rows,"Fixed and natural are counts of archived replies. No supplied history or assisted output is included."))
    out.append('<p>Review the <a href="evidence/k32-02/verified.json">precision pairs</a>, '
               '<a href="evidence/order-01/verified.json">three question orders</a> and '
               '<a href="evidence/rc-32704-01/verified.json">G64 edit controls</a>.</p></details>')
    return "".join(out)
