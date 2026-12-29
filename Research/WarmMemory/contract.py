"""Supplement to a complete, independently guarded supervisor. No execution or dispatch."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
INTERRUPT = HERE.parents[1]/"Development/Review/Research/ProjectGenerationInterrupt/study.py"
PIN = "ada5de19abca2dd0b2c5847037af6b1262aa124aafcb2961978bc6e1fbfb8dff"
ARMS = ("watch", "relief", "relief", "watch", "relief", "watch", "watch", "relief")
FIELDS = ("blocks","used","allocated","internal","compressed","footprint","rss","peak_footprint","peak_rss")
PEAKS = ("sampled_peak_bytes","peak_mlx_bytes","lifetime_rss_bytes","lifetime_footprint_bytes")
M = 1 << 20


def require(value, message):
    if not value:
        raise ValueError(message)


def command(i):
    require(type(i) is int and 0 <= i < len(ARMS), "index")
    return ["interactive", f"heap-32704-{i:02}", "alone", "0"]


def strip(marker, i):
    """After the original timestamp normalization. Remove only our one extra field."""
    cmd = command(i)
    clean = dict(marker)
    data = clean.pop("heap")
    require(set(data) == {"variant","goal","reported","start_ns","end_ns","points_ns","counters"}
            and data["variant"] == ARMS[i] and marker["run"] == cmd[1] and marker["arm"] == "old"
            and marker["mode"] == "alone" and marker["ring"] == "one" and marker["n"] == 32704
            and marker["decoders"] == [], "variant")
    action = data["variant"] == "relief"
    goal = data["goal"]
    report = data["reported"]
    start,end = data["start_ns"],data["end_ns"]
    require(all(type(x) is int and 0 <= x < 1<<62 for x in (goal,report,start,end))
            and goal == (8*M if action else 0) and (action or report == 0), "pressure request")
    ticks,counters = data["points_ns"],data["counters"]
    require(type(ticks) is type(counters) is list and len(ticks)==len(counters)==6, "incomplete sweeps")
    last = peak_f = peak_r = 0
    marks = []
    for t,v in zip(ticks,counters):
        require(type(t) is type(v) is list and len(t)==2 and len(v)==len(FIELDS)
                and all(type(z) is int and 0<=z<1<<62 for z in t+v) and 0<t[0]<=t[1] and
                t[0]>=last, "bad clock or type")
        p = dict(zip(FIELDS,v))
        require(p["blocks"] and 0 < p["used"] <= p["allocated"] and
                p["peak_rss"]>=max(peak_r,p["rss"])>0 and
                p["peak_footprint"]>=max(peak_f,p["footprint"])>0, "bad witness")
        peak_f,peak_r,last = p["peak_footprint"],p["peak_rss"],t[1]
        marks.append(p)
    pre,b = marker["preload"],marker["before"]
    require(ticks[2][1]<=start<=end<=ticks[3][0] and ticks[4][1]<pre["start_ns"]<=pre["end_ns"]
            <=ticks[5][0]<=ticks[5][1]<=pre["reset_ns"]<=b["at_ns"] and
            b["peak_footprint_bytes"]>=peak_f and b["peak_resident_bytes"]>=peak_r, "wrong interval")
    def delta(a,b):
        return {k:marks[b][k]-marks[a][k] for k in FIELDS}
    return clean,dict(index=i, variant=ARMS[i], reported_bytes=report, action_ns=end-start,
                      before_action_ns=start, through_reset_ns=pre["reset_ns"],
                      reader_open=delta(0,1), tokenizer=delta(1,2), change=delta(2,3),
                      through_reset=delta(1,5), sweep_ns=sum(b-a for a,b in ticks))


def verify(ctx, plan, event, marker, cmd, trial_arm, ack):
    """Supplemental hook for a future sender policy. The caller authenticates the entire panel."""
    i = [command(k) for k in range(8)].index(cmd)
    clean, detail = strip(marker,i)
    require(ARMS[i] == trial_arm and INTERRUPT.resolve()==INTERRUPT
            and sha256(INTERRUPT.read_bytes()).hexdigest()==PIN, "policy")
    policy = runpy.run_path(str(INTERRUPT))["Interrupt"]
    row = policy.verify(ctx,plan,event,clean,cmd,"old",ack)
    return dict(row, heap=detail)


def compare(rows):
    """After original process/sampler and visibility checks, never a new acceptance criterion."""
    require(len(rows)==8, "uncompleted diagnostic")
    for i, r in enumerate(rows):
        require(r["heap"]["index"]==i and r["heap"]["variant"]==ARMS[i] and r["command"]==command(i)
                and r["missed_polls"]==r["swapouts"]==0 and r["ticket_correct"] is True and r["all_visible"] is True
                and all(type(r[k]) is int and r[k] > 0 for k in PEAKS), "original safeguards")
    groups = {arm:[r for r in rows if r["heap"]["variant"]==arm] for arm in ("watch","relief")}
    peaks = {arm:{k:max(r[k] for r in g) for k in PEAKS} for arm,g in groups.items()}
    regressions = [k for k in PEAKS if peaks["relief"][k]>peaks["watch"][k]]
    under = all(p[k] < 12*(1<<30) for p in peaks.values() for k in PEAKS if k!="peak_mlx_bytes")
    # Use all rows. A gap in tokenizer internal delta is defined independently of the intervention.
    series = sorted((r["heap"]["tokenizer"]["internal"], i) for i,r in enumerate(rows))
    cuts = [i for i in range(1,8) if series[i][0]-series[i-1][0]>=6*M]
    detail = dict(peaks=peaks, regressions=regressions, under_limit=under,
                  eligible=False, release=False, credit_bytes=0)
    if len(cuts)!=1:
        return dict(detail,diagnosis="no_unique_gap")
    k = cuts[0]
    low,high = ([rows[i]["heap"] for _,i in s] for s in (series[:k],series[k:]))
    for side in (low,high):
        values = [h["tokenizer"]["internal"] for h in side]
        if set(h["variant"] for h in side)!=set(ARMS) or max(values)-min(values)>2*M:
            return dict(detail,diagnosis="ambiguous_groups")
    def separation(window,field):
        return min(h[window][field] for h in high)-max(h[window][field] for h in low)
    detail.update(high_indices=sorted(h["index"] for h in high),
                  used_gap=separation("tokenizer","used"),
                  allocated_gap=separation("tokenizer","allocated"))
    if detail["used_gap"] >= 6*M:
        return dict(detail,diagnosis="malloc_in_use_split")
    def effect(h):
        return (h["reported_bytes"]>0 and abs(h["change"]["used"])<=M and
                all(h["change"][x]<=-6*M for x in ("internal","footprint","rss")))
    watches = [h for h in high if h["variant"]=="watch"]
    treated = [h for h in high if h["variant"]=="relief"]
    sham = all(abs(h["change"][x])<=M for h in watches for x in ("internal","footprint","rss"))
    persists = (min(h["through_reset"]["internal"] for h in watches) -
                max(h["through_reset"]["internal"] for h in treated)) >= 6*M
    signal = sham and persists and all(effect(h) for h in treated)
    return dict(detail,diagnosis="pressure_response" if signal else "no_persistent_response")
