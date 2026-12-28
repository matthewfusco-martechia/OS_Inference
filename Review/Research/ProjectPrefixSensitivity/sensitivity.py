"""Descriptive sensitivity of the six B prefix pairs to A's first-ID time."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, isclose, log
from pathlib import Path
from statistics import correlation, mean, median

INDEX="dbf284c67fa3a62b5e9d14cb43a40db6d7db5fa0f30de178ed1cf59bfd23159f"
ARMS=("stock","resident")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path,pin):
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<1<<20,"entry")
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==pin,"changed receipt")
    return json.loads(raw)


def combine(rows):
    """Each adjusted resident B is expressed in its own pair's stock A units."""
    def saving(key):
        return 100*(1-mean(r["resident"][key] for r in rows)/mean(r["stock"][key] for r in rows))
    def scale(power):
        adjusted=sum(r["resident"]["b"]*(r["stock"]["a"]/r["resident"]["a"])**power for r in rows)
        return 100*(1-adjusted/sum(r["stock"]["b"] for r in rows))
    a,b=saving("a"),saving("b")
    norm=[scale_one(r) for r in rows]
    return dict(pairs=len(rows),a_pct=a,b_pct=b,b_wins=sum(r["resident"]["b"]<r["stock"]["b"] for r in rows),
                half_scale_pct=scale(.5),scaled_pct=scale(1),scaled_wins=sum(v>0 for v in norm),
                median_scaled_pair_pct=median(norm),pooled_ratio_pct=100*(1-(100-b)/(100-a)))


def scale_one(row):
    s,r=row["stock"],row["resident"]
    return 100*(1-(r["b"]/s["b"])/(r["a"]/s["a"]))


def covariation(rows):
    def series(k):
        values=[log(r["resident"][k]/r["stock"][k]) for r in rows]
        centered=[v-mean(x for x,q in zip(values,rows) if q["trigger"]==p["trigger"])
                  for v,p in zip(values,rows)]
        return values,centered
    x,xc=series("a")
    y,yc=series("b")
    return dict(log_ratio_r=correlation(x,y),within_trigger_r=correlation(xc,yc),
                geometric_scaled_pct=100*(1-exp(mean(y)-mean(x))))


def recover(plan,records,report):
    require(plan["n"]==32704 and plan["profile"]=="screen" and
            len(plan["arms"])==len(plan["commands"])==len(records)==len(report["runs"])==12,"screen coverage")
    rows=[]
    identities={}
    end=0
    for i,item in enumerate(records):
        meas=report["runs"][i]
        arm=plan["arms"][i]
        cmd=plan["commands"][i]
        trigger=int(cmd[3])
        ev,=item["events"]
        a,b,chat=(ev[k] for k in ("agent_a","agent_b","chat"))
        marker=item["marker"]
        require(item["pin"]==report["pin"] and item["index"]==i and
                item["started_ns"]>end and item["ended_ns"]>item["started_ns"] and
                cmd==meas["command"]==["interactive",ev["run"],"decode",str(trigger)] and
                ev["n"]==32704 and ev["route"]=="agent_a" and
                ev["trigger"]=="token" and trigger==ev["value"]==marker["value"] in (1,8) and
                arm==item["arm"]==marker["arm"]==marker["route"]==meas["arm"] in ARMS,
                "trial identity or chronology")
        require(marker["fallback"]=="none" and marker["b"]["calls"]==[0,39*(arm=="resident"),0] and
                marker["b"]["audit_words"]==[0,0,0] and a["reused"]==0 and b["reused"]==30660 and
                a["first_ns"]<=ev["signal_ns"]<=ev["submit_ns"]<a["end_ns"]<=b["begin_ns"],"route and trigger")
        for label,event in (("a",a),("b",b),("chat",chat)):
            identity=(event["prompt_sha256"],event["ids"],event["cache_sha256"])
            require(event["status"]=="served" and identities.setdefault(label,identity)==identity and
                    event["first_ns"]==event["token_times_ns"][0]>event["begin_ns"],"changed matched input or state")
        clocks=dict(a=a["first_ns"]-a["begin_ns"],b=b["first_ns"]-b["begin_ns"],
                    visible=b["visible_ns"]-b["begin_ns"],completion=b["last_ns"]-b["begin_ns"],
                    finish=max(a["last_ns"],b["last_ns"],chat["last_ns"])-ev["clock_ns"],
                    intended=chat["visible_ns"]-ev["signal_ns"])
        require(all(v==meas[k+"_ns"]>0 for k,v in clocks.items()),"clock reconstruction")
        if i%2==0:
            rows.append(dict(pair=i//2+1,first=arm,trigger=trigger))
        else:
            require(arm!=rows[-1]["first"] and rows[-1]["trigger"]==trigger,"not matched")
            rows[-1]["gap_s"]=(item["started_ns"]-end)*1e-9
        rows[-1][arm]=clocks
        end=item["ended_ns"]
    return rows


def analyze(rows,summary):
    full=combine(rows)
    orders={k:combine([r for r in rows if r["first"]==k]) for k in ARMS}
    groups={str(v):combine([r for r in rows if r["trigger"]==v]) for v in (1,8)}
    omitted={}
    points=[]
    for i,row in enumerate(rows):
        part=rows[:i]+rows[i+1:]
        omitted[str(i+1)]=dict(combine(part),**covariation(part))
        points.append(dict(pair=i+1,first=row["first"],trigger=row["trigger"],gap_s=row["gap_s"],
                      **{k+"_ms":{x:row[k][x]/1e6 for x in ("a","b")} for k in ARMS},
                      **{k:combine([row])[k] for k in ("a_pct","b_pct","scaled_pct")}))
    for key in ("a","b"):
        raw=summary[key]
        require(isclose(full[key+"_pct"],raw["saved_pct"],abs_tol=1e-9) and
                all(isclose(orders[k][key+"_pct"],raw[k+"_first"],abs_tol=1e-9)
                    for k in ARMS),"published raw means")
        values=[q[key+"_pct"] for q in omitted.values()]
        require(all(isclose(x,y,abs_tol=1e-9) for x,y in zip((min(values),max(values)),raw["omission_pct"],strict=True)),
                "published raw omissions")
    # Preserve the primary eligibility checks and independently recompute their timing conditions.
    def pct(k):
        return 100*(1-sum(r["resident"][k] for r in rows)/sum(r["stock"][k] for r in rows))
    decision=(summary["complete"] and summary["eligible"] and summary["on_time"] and
              full["b_wins"]>=5 and full["b_pct"]>=3 and full["a_pct"]>=-3 and pct("intended")>=-10 and
              all(pct(k)>0 for k in ("visible","completion","finish")) and
              all(q["b_pct"]>0 for q in (*orders.values(),*omitted.values())))
    require(decision is summary["advance"] and full["b_wins"]==summary["b"]["wins"],"registered decision")
    return dict(advance=decision,overall=dict(full,**covariation(rows)),by_first=orders,by_trigger=groups,
                omitted=omitted,pairs=points,
                interpretation="Positive percentages indicate savings. The scaling assumptions leave the registered gate unchanged.")


def review(folder):
    folder=Path(folder)
    index=read(folder/"index.json",INDEX)
    study=index["study"]
    report=read(folder/"verified.json",index["report_sha256"])
    summary=read(folder/"summary.json",index["summary_sha256"])
    files=index["files"]
    data=folder/"data"
    reg=read(data/"registry.json",study["evidence"])
    require(study["pin"]==reg["pin"]==report["pin"]==files["plan.json"] and
            reg["report_sha256"]==files["verified.json"]==index["report_sha256"] and
            summary==report["summary"],"inconsistent registration")
    plan=read(data/"plan.json",study["pin"])
    records=[read(data/f"{i:02}.json",reg["files"][f"{i:02}.json"]) for i in range(12)]
    return analyze(recover(plan,records,report),summary)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="b-screen-32704-01 archive directory")
    print(json.dumps(review(parser.parse_args().folder),indent=2,allow_nan=False))
