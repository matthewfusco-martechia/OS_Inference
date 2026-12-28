"""Audit tail latencies for complete replayed combined trials. Durations are in milliseconds."""
from math import ceil
from statistics import median


def check(flag,message):
    if not flag:
        raise ValueError(message)


def quantile(xs,p=0.95):
    return sorted(xs)[ceil(len(xs)*p)-1]


def describe(xs):
    return dict(count=len(xs),median=median(xs),p95=quantile(xs),maximum=max(xs))


def subset(pairs):
    alone,loaded = ([r[k] for r in pairs] for k in ("alone","loaded"))
    a,b = describe(alone),describe(loaded)
    effects = [y-x for x,y in zip(alone,loaded,strict=True)]
    return dict(alone=a,loaded=b,p95_ratio=b["p95"]/a["p95"],p95_difference=b["p95"]-a["p95"],
                individual_differences=describe(effects),
                within_10pct_of_own_control=sum(10*y<=11*x for x,y in zip(alone,loaded,strict=True)),
                over_300ms=sum(y>300 for y in loaded))


def arrivals(report):
    """Ten contiguous blocks retain order, repeated prompts and machine conditions.

    The gate compares two nearest-rank percentiles. It does not use the percentile
    of per-pair ratios. The delete-one-block calculation measures sensitivity
    only, with no assumption of independent users, blocks or devices.
    """
    n,p,rows = report["n"],report["profile"],report["runs"]
    check(report["complete"] and n in (8192,32704) and
          p in ("short-read","short-decode","long-read","long-decode"), "different workload")
    check(len(rows)==report["verified"]==206,"incomplete panel")
    chat = "chat_"+p.split("-")[0]
    read = p.endswith("-read")
    check([x["forced"] for x in rows[:6]]==[True]*3+[False]*3 and
          not any(x["loaded"] for x in rows[:6]),"fresh controls")
    out = []
    for i in range(100):
        left,right = rows[6+2*i:8+2*i]
        a,b = (left,right) if i%2==0 else (right,left)
        k = (37*i+11)%100
        trigger = ("read-"+str(50+14*k)) if read else ("decode-8" if (k//2)%2==0 else "decode-20")
        check(a["trigger"]=="alone" and b["trigger"]==trigger and a["loaded"] is False and
              b["loaded"] is True and b["switches"]=="11" and b["b"]=="agent_b" and
              a["count"]==1 and b["count"]==3,"changed arrival, order or job")
        for x in (a,b):
            check(x["chat"]==chat and not x["deferred"] and not x["contract"] and not x["forced"],
                  "different job or stop policy")
            check(x["ticket_ns"]==x["tasks"][chat]["visible_ns"] and
                  type(x["ticket_ns"]) is int and x["ticket_ns"]>0,"missing visible answer")
        ct = b["tasks"][chat]
        check(0<=ct["queue_ns"]<=b["ticket_ns"],"invalid queue interval")
        out.append(dict(alone=a["ticket_ns"]/1e6,loaded=b["ticket_ns"]/1e6,
                        queued=ct["queue_ns"]/1e6,background_s=b["agents_end_ns"]/1e9,
                        subgroup=(int(k>=50) if read else int(trigger=="decode-20"))))
    primary = subset(out)
    complete = all(t["ticket_ok"] and t["sampled_below_12_gib"] and not t["missed_polls"] and
                   not t["swapouts"] and t["all_visible"] for t in rows)
    qualifies = complete and primary["p95_ratio"]<=1.1
    official = report["summary"]
    check(primary["p95_ratio"]==official["p95_ratio"] and qualifies==official["p95_pass"] and
          official["observations_complete"]==complete,"gate calculation changed")
    blocks = [subset(out[i:i+10]) for i in range(0,100,10)]
    leave_out = [subset(out[:i]+out[i+10:])["p95_ratio"] for i in range(0,100,10)]
    labels = ("read_50_to_736_ms","read_750_to_1436_ms") if read else ("during_id_8","during_id_20")
    by_trigger = {label:subset([x for x in out if x["subgroup"]==i]) for i,label in enumerate(labels)}
    check(all(x["loaded"]["count"]==50 for x in by_trigger.values()),"different stratum sizes")
    return dict(n=n,workload=p,primary=primary,registered_pass=qualifies,observations_complete=complete,
                queue_ms=describe([x["queued"] for x in out]),
                both_agents_returned_s=describe([x["background_s"] for x in out]),
                sampled_peak_gib=max(x["sampled_peak_bytes"] for x in rows)/2**30,
                exact_loaded_out_of_300=sum(x["exact"] for x in rows[6:] if x["loaded"]),
                exact_alone_out_of_100=sum(x["exact"] for x in rows[6:] if not x["loaded"]),
                correct_loaded_chat_out_of_100=sum(x["ticket_ok"] for x in rows[6:] if x["loaded"]),
                by_trigger=by_trigger,alone_first=subset(out[::2]),loaded_first=subset(out[1::2]),
                blocks_of_ten=blocks,leave_block_out_ratio=leave_out,
                leave_block_out_range=[min(leave_out),max(leave_out)],
                all_leave_block_out_pass=complete and max(leave_out)<=1.10,
                scope="Bench sensitivity on repeated synthetic tasks. Block p95 for N=10 is the maximum. "
                      "The block ranges are sensitivity checks and carry no population coverage guarantee.")
