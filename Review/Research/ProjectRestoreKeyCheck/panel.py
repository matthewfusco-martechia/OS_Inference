"""Display replay of decimal fixtures. The catalog additionally requires a complete tokenizer replay."""
from hashlib import sha256
from html import escape
from pathlib import Path
import runpy

SOURCE = Path(__file__).resolve().with_name("study.py")
if SOURCE.is_symlink() or sha256(SOURCE.read_bytes()).hexdigest()!="62858851267640140428c1a174f42b795d21915218ca1d45cb3672be9b878a77":
    raise ValueError("collector")
S = runpy.run_path(str(SOURCE))
bind,check,C,M = (S[k] for k in ("bind","check","C","M"))


class DecimalRuns:
    """Limited second check for this contract. Non-digit pieces cannot become a correct literal."""
    def decode(self,ids,skip_special_tokens=True):
        return "".join(str(t-15) if 15<=t<=24 else " " if t==220 else "#" for t in ids)


def display_replay(folder,meta,bank):
    ctx = (DecimalRuns(),{})
    refs = bind(M["controls"],EVIDENCE=bank,_index=bind(M["_index"],EVIDENCE=bank))(ctx)
    def unchanged(n,context):
        check(n==32704 and context is ctx,"unverified fixtures")
        return refs["fixtures"]
    plan = bind(S["plan"],C=dict(C,compound=unchanged))
    read = bind(S["registered"],plan=plan)
    _,_,r = bind(S["inspect"],registered=read)(folder,meta["pin"],refs,ctx)
    check(meta["evidence"]==r["evidence"] and meta["stopped"] is (not r["complete"]),"wrong key seal")
    return r


def view(name,r,link,table):
    q = r["quality"]
    count = q["agents_measured"]
    n = q["strict_stopped"]
    check(r["complete"] is (r["terminal"]["reason"]=="") and
          r["quality_prerequisite"] is (r["complete"] and q["eligible"]) and
          q["ticket_scored"] is False and q["agents_required"]==4 and
          r["fresh_only"] and r["history_reuse"]==0 and not any(r[k] for k in
          ("chat_quality_assessed","release_qualified","live_admission","timing_eligible","restoration_tested")),
          "bad scope")
    state = (("fresh checks passed" if r["quality_prerequisite"] else "answer miss") if r["complete"]
             else "stopped · "+escape(r["terminal"]["reason"]))
    out = [f'<details><summary>32K · Fresh answers after a midpoint edit · {state}</summary>',
           f'<p>Strict answers through stop on the {count} paired agent cases observed so far out of four. '
           f'G64 {n["g64"]}/{count}. K32/V64 {n["k32"]}/{count}. '
           'Only the middle public value changes. The original A and B controls require all 64 IDs and '
           'their own active cache digests to match the published K32 results.</p>' if count else
           '<p>No paired answer was verified.</p>']
    lines = []
    for job in M["JOBS"][:count]:
        c = q["cases"][job]
        for arm in ("g64","k32"):
            x = c[arm]
            pos = x["score"]["correct"]
            widths = " · ".join(map(str,x["run_widths"])) or "–"
            changed = x["obsolete_middle"]
            lines.append([escape(job),arm.upper(),("Yes" if x["strict_stop"] else "No"),
                          "cap" if x["stop_index"] is None else str(x["stop_index"]+1),
                          f'{sum(pos.values())}/{len(pos)}',widths,
                          ", ".join(escape(k) for k in C["FIELDS"] if not x["run_position"][k]) or "–",
                          "–" if changed is None else ("Yes" if changed else "No")])
    if lines:
        out.append(table(["Case","Keys","Strict","Stop ID position","Original fields","Digits per run",
                          "Wrong or missing run positions","Old middle present"],lines))
    ticket = "checked without an accuracy score" if q["ticket_measured"] else "unmeasured"
    out.append("<p>The original field score extracts six-digit codes first. The position check keeps all numeric runs, "
               "including short ones. Predictions after stop count only toward the forced stream check. "
               f'The separate 256-ID ticket is {ticket}. No archive, shared execution, timing credit or admission. '
               +link(name)+"</p></details>")
    return "".join(out)
