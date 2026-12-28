"""Counterfactual time until the next recorded poll. No new chat timing is inferred."""
from bisect import bisect_left
from math import ceil
from statistics import median


def check(ok,why):
    if not ok:
        raise ValueError(why)


def waiting(polls,arrivals):
    """Wait in ns, assuming a new arrival does not alter work before pickup."""
    check(polls and all(type(p) is int and p>q for p,q in zip(polls,[0]+polls[:-1])),"poll order")
    check(arrivals and all(type(t) is int and 0<=t<=polls[-1] for t in arrivals),"arrival outside range")
    return [polls[bisect_left(polls,t)]-t for t in arrivals]


def uniform(gaps):
    """A random instant during the measured prompt is more likely to hit a long interval."""
    check(gaps and all(type(x) is int and x>0 for x in gaps),"invalid opportunities")
    duration = sum(gaps)
    # The fraction waiting longer than d is sum(max(0,gap-d))/duration.
    # Invert the piecewise linear survival curve to one nanosecond.
    lo,hi = 0,max(gaps)
    while lo<hi:
        d = (lo+hi)//2
        if 20*sum(max(0,t-d) for t in gaps)>duration:
            lo=d+1
        else:
            hi=d
    return dict(mean_ns=sum(t*t for t in gaps)/(2*duration),p95_ns=lo,worst_ns=max(gaps))


def examine(event):
    n=event["n"]
    check(n in (8192,32704) and event["mode"]=="decode" and event["value"] in (8,16)
          and event["route"]=="agent_a" and event["trigger"]=="token" and event["disposition"]=="served",
          "need an ordinary independent arrival during generation")
    width = 2048 if n==8192 else 2044
    start = n-width
    a=event["agent_a"]
    check(event["submit_ns"]>=a["first_ns"],"arrival during timed prompt")
    report = {}
    for job,offset in (("agent_a",0),("agent_b",start)):
        record=event[job]
        check(record["reused"]==offset,"unexpected hit")
        sequence = [(min(n-1,index+width),layer) for index in range(offset,n-1,width)
                    for layer in range(1,40)]+[(n,40),(n,0)]
        check([(q["rows"],q["layer"]) for q in record["polls"]]==sequence,"missing poll or early prompt claim")
        opened=record["opened_ns"]
        polls=[q["at_ns"]-opened for q in record["polls"][:-1]]
        check(0<polls[-1]<=record["first_ns"]-opened,"final prompt opportunity missing")
        gaps=[t-s for t,s in zip(polls,[0]+polls[:-1])]
        arrivals = [(50+14*((37*i+11)%100))*10**6 for i in range(100)]
        delays=waiting(polls,arrivals)
        report[job]=dict(first_ns=polls[0],polls=len(polls),last_ns=polls[-1],
                         median_gap_ns=median(gaps),uniform=uniform(gaps),
                         registered_p95_ns=sorted(delays)[ceil(.95*len(delays))-1],
                         registered_worst_ns=max(delays))
    return report
