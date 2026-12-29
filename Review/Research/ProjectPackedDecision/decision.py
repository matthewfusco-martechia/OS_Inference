"""Reconstruct the packed project-reader screen and split its observed wall intervals."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

EV = Path(__file__).resolve().parents[2]/"docs/prefill/project-cycle2/evidence"
SHORT = EV/"p-packed-8192-01"
LONG = EV/"p-packed-32704-02"
STAMPS = {8192:"bbb52178156718c33a8e12eac3153de2c0f2cf27a174014c247e360e6bb0608c",
          32704:"f89f579104ed3af2ba53eac2f1aeecc6b58e0cfff3866d705e358ece274d3d72"}
# The stopped attempt and repeat have the same long plan. Bind the actual
# direct and clean rows too, before examining either interrupt pair.
PLANS = {8192:"43391624c8a7100b0cc746f8c92dd0c22d6f1417700f1718152c5171df34c348",
         32704:"1226d2bae4e77c8059b96d1009f0dca007f50200dc8f18ce046cab9974d551da"}
FIRST14 = {8192:"a251ef9c39f4e248018e255c09c9b3c87a044ba50a507530a5a36f139a86cbce",
           32704:"cc7a1a8247f8cc8502b0d4e597fafaa02f20aac8ec64bfde8217c7faf7429104"}
ARMS = ("stock","packed")
SEGMENTS = ("start_to_poll1","within_chunks","between_chunks","last_poll_to_prediction","handoff")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(file,pin):
    require(file.is_file() and not file.is_symlink() and 0<file.stat().st_size<1<<20,"file")
    raw = file.read_bytes()
    require(pin and sha256(raw).hexdigest()==pin,"changed evidence")
    return json.loads(raw)


def load(path,n,stamp):
    path = Path(path)
    require(path.is_dir() and not path.is_symlink(),"archive")
    if (path/"data").is_dir():
        path = path/"data"
    require(not path.is_symlink(),"link")
    registry = read(path/"registry.json",stamp)
    names = [f"{i:02}.json" for i in range(18)]
    hashes = registry["files"]
    require(registry["schema"]==1 and registry["pin"]==PLANS[n] and set(hashes)==set(names)
            and {x.name for x in path.iterdir()}==set(names+["plan.json","verified.json","registry.json"]),
            "sealed 18-process study required")
    require(sha256(b"".join(bytes.fromhex(hashes[k]) for k in names[:14])).hexdigest()==FIRST14[n],
            "wrong attempt")
    report = read(path/"verified.json",registry["report_sha256"])
    plan = read(path/"plan.json",PLANS[n])
    require(report["pin"]==PLANS[n] and plan["n"]==n and report["scores"]==plan["scores"],"parent")
    return plan,[read(path/k,hashes[k]) for k in names],report


def spans(job,marker,n):
    """Use only the uninterrupted A path. Poll 1 forces two cache layers."""
    width = 2048 if n==8192 else 2044
    polls = [q for q in job["polls"] if q["layer"] not in (40,0)]
    schedule = [(min(stop,n-1),j) for stop in range(width,n+1,width) for j in range(1,40)]
    require([(q["rows"],q["layer"]) for q in polls]==schedule,"poll cadence")
    t = [q["at_ns"] for q in polls]
    begin,typed,first = job["begin_ns"],marker["prediction_ns"],job["first_ns"]
    require(begin<t[0] and all(b>a for a,b in zip(t,t[1:])) and t[-1]<=typed<=first,"poll times")
    inside = sum(t[i]-t[i-1] for i in range(1,len(t)) if i%39)
    seams = sum(t[i]-t[i-1] for i in range(39,len(t),39))
    parts = [t[0]-begin,inside,seams,typed-t[-1],first-typed]
    require(sum(parts)==first-begin,"interval accounting")
    return dict(zip(SEGMENTS,parts))


def row(p,item,verified,i):
    n = p["n"]
    arm = p["arms"][i]
    e, = item["events"]
    m,t = item["marker"],item["trace"]
    command = ["interactive",e["run"],e["mode"],str(e["value"])]
    require(item["pin"]==PLANS[n] and item["index"]==i and item["arm"]==m["route"]==verified["arm"]==arm
            and m["fallback"]=="none" and m["requested"] is (arm=="packed") and m["run"]==e["run"]
            and n==e["n"]==m["n"] and p["commands"][i]==verified["command"]==command
            and p["binary"]==t["binary_sha256"],"arm or input")
    require(t["power_start"]==t["power_end"]=="AC Power" and not t["missed"]
            and item["swap_before"]==item["swap_after"] and t["swapouts"]==0
            and 0<t["sampled_peak_bytes"]==verified["sampled_peak_bytes"]<12<<30
            and 0<e["audited_ns"]<=item["ack_ns"]<item["elapsed_ns"]
            and abs(item["ended_ns"]-item["started_ns"]-item["elapsed_ns"])<100000000,
            "resource or clock")
    a,b,c = e["agent_a"],e["agent_b"],e["chat"]
    slots = [2] if i<2 else [0,1,2]
    require([r["slot"] for r in m["jobs"]]==slots,"jobs")
    chunks = 4 if n==8192 else 16
    for slot,marker in zip(slots,m["jobs"]):
        job = (a,b,c)[slot]
        count = (chunks,1,0)[slot] if arm=="packed" else 0
        require(marker["calls"]==273*count and marker["tail_calls"]==273*bool(count)
                and job["reused"]==(0,n-e["width"],0)[slot] and job["status"]=="served"
                and all(job[k]==v for k,v in p["controls"][slot].items())
                and job["first_ns"]==job["token_times_ns"][0]==marker["first_ns"]
                and job["last_ns"]==job["token_times_ns"][-1]
                and job["begin_ns"]<marker["prediction_ns"]<=job["first_ns"]<=job["visible_ns"],
                "prediction, reuse, active KV or clocks")
    service = c["visible_ns"]-c["begin_ns"]
    if i<2:
        require(e["mode"]=="alone" and a is None and b is None,"direct")
        return dict(chat_service=service)
    clean = i<14
    due = e["signal_ns"] if clean else e["due_ns"]
    require(e["mode"]==("decode" if clean else "deadline") and e["route"]=="agent_a"
            and e["disposition"]=="served" and verified["on_time_service"]
            and due<=e["submit_ns"]<=c["begin_ns"]<c["return_ns"]<=b["begin_ns"]
            and b["native_resume_ns"] is None and b["last_ns"]>b["first_ns"]
            and (a["first_ns"]<=due if clean else c["begin_ns"]<a["first_ns"]),"interruption")
    result = dict(hit=b["first_ns"]-b["begin_ns"],b_decode=b["last_ns"]-b["first_ns"],
                  chat_service=service,chat_sender=e["submit_ns"]-due,chat_queue=c["begin_ns"]-e["submit_ns"],
                  intended=c["visible_ns"]-due,finish=max(q["last_ns"] for q in (a,b,c))-e["clock_ns"])
    require(result["intended"]==verified["intended_ns"] and result["finish"]==verified["finish_ns"],
            "registered waits")
    if clean:
        result.update(spans(a,m["jobs"][0],n),first=a["first_ns"]-a["begin_ns"],
                      visible=a["visible_ns"]-a["begin_ns"],process_to_first=a["first_ns"],
                      process_to_clock=e["clock_ns"])
    return result


def totals(pairs,key):
    return tuple(sum(q[arm][key] for q in pairs) for arm in ARMS)


def pct(pairs,key):
    a,b = totals(pairs,key)
    return 100*(a-b)/a


def parts(pairs,keys):
    return {k:dict(zip(("stock","packed","saved"),(x/len(pairs)/1e6 for x in (a,b,a-b))))
            for k in keys for a,b in [totals(pairs,k)]}


def normalize(pairs,proxy):
    # A deliberately strong, uncalibrated sensitivity. Never a voting rule.
    adjusted = sum(q["packed"]["first"]*q["stock"][proxy]/q["packed"][proxy] for q in pairs)
    return 100*(1-adjusted/totals(pairs,"first")[0])


def fresh(pairs):
    a,b = totals(pairs,"first")
    return dict(pairs=len(pairs),wins=sum(q["packed"]["first"]<q["stock"]["first"] for q in pairs),
                first_saved_pct=pct(pairs,"first"),process_to_first_saved_pct=pct(pairs,"process_to_first"),
                margin_over_3pct_ms=(97*a-100*b)/(100*len(pairs)*1e6),
                mean_ms=parts(pairs,("first",*SEGMENTS,"process_to_clock","process_to_first","hit","b_decode",
                                      "chat_sender","chat_queue","chat_service","intended")),
                first_saved_if_proportional_pct={k:normalize(pairs,k) for k in ("b_decode","chat_service")})


def decide(pairs,summary):
    direct,clean,interrupted = pairs[:1],pairs[1:7],pairs[7:]
    loaded = clean+interrupted
    orders = {a:fresh([q for q in clean if q["first_arm"]==a]) for a in ARMS}
    overall = fresh(clean)
    omit = [pct(clean[:i]+clean[i+1:],"first") for i in range(6)]
    raw = summary["fresh"]
    require(summary["complete"] and summary["eligible"] and summary["timely"]==summary["loaded"]==16
            and not summary["release_qualified"] and overall["wins"]==raw["wins"]
            and all(isclose(orders[k]["first_saved_pct"],raw[k+"_first_pct"],abs_tol=1e-9) for k in ARMS)
            and all(isclose(a,b,abs_tol=1e-9) for a,b in zip((min(omit),max(omit)),raw["omit_pair_range"]))
            and all(isclose(pct(sub,key),summary[label]["saved_pct"],abs_tol=1e-9)
                    for sub,key,label in ((clean,"first","fresh"),(clean,"visible","visible"),
                                          (loaded,"hit","reused"),(loaded,"finish","finish_s"),
                                          (loaded,"intended","chat_ms"))),"registered summary")
    a,b = totals(clean,"first")
    gaps = sorted(q["packed"]["first"]-q["stock"]["first"] for q in clean)
    # Uniform hypothetical cut needed for the first-wait tests only, integer ns.
    needed = max(0,(100*b-97*a+599)//600,gaps[4]+1)
    for group in [[q for q in clean if q["first_arm"]==k] for k in ARMS]+[
            clean[:i]+clean[i+1:] for i in range(6)]:
        old,new = totals(group,"first")
        needed = max(needed,(new-old)//len(group)+1)
    gates = dict(mean_3pct=100*b<=97*a,five_wins=overall["wins"]>=5,
                 both_orders=min(r["first_saved_pct"] for r in orders.values())>0,
                 each_omission=min(omit)>0,visible=pct(clean,"visible")>0,
                 finish=pct(loaded,"finish")>0,hit=pct(loaded,"hit")>=-3,
                 intended_chat=pct(loaded,"intended")>=-10)
    require(all(gates.values()) is summary["advance"],"decision disagrees")
    def point(q):
        keys = ("first","within_chunks","b_decode","chat_service","intended") if "first" in q["stock"] else (
            "hit","chat_service","intended")
        return dict(index=q["index"],first=q["first_arm"],trigger=q["trigger"],gap_s=q["gap_ns"]/1e9,
                    gap_swap_pages=q["gap_swap_pages"],
                    saved_pct={k:pct([q],k) for k in keys})
    return dict(advance=summary["advance"],release_qualified=False,gates=gates,all_clean=overall,
                per_packed_cut_ms_for_first_tests_only=needed/1e6,orders=orders,
                wins_even_if_start_to_poll1_free=sum(q["packed"]["first"]-q["packed"]["start_to_poll1"]
                                                     <q["stock"]["first"] for q in clean),
                clean_pairs=[point(q) for q in clean],interrupt_pairs=[point(q) for q in interrupted],
                omit_pair_min_max_pct=[min(omit),max(omit)],
                direct_chat_ms=parts(direct,["chat_service"]),
                first_clean_to_poll1_ms=parts(clean[:1],["start_to_poll1"]),
                interrupt_mean_ms=parts(interrupted,["hit","finish","chat_sender","chat_queue","chat_service","intended"]),
                all_loaded_mean_ms=parts(loaded,["finish","hit","intended"]),
                sampled_peak_gib=summary["sampled_peak_by_arm_gib"])


def analyze(plan,records,report):
    n = plan["n"]
    require(len(report["runs"])==len(records)==18 and plan["profile"]=="projection"
            and report["pin"]==PLANS[n] and report["scores"]==plan["scores"],"complete study")
    pairs = []
    previous = prior_swaps = 0
    for i,item in enumerate(records):
        arm = item["arm"]
        values = row(plan,item,report["runs"][i],i)
        require(previous<item["started_ns"]<item["ended_ns"],"process overlap")
        trigger = item["events"][0]["value"]
        if not i%2:
            pairs.append(dict(index=i//2,first_arm=arm,trigger=trigger))
        else:
            require(pairs[-1]["first_arm"]!=arm and trigger==pairs[-1]["trigger"],"unmatched pair")
            pairs[-1]["gap_ns"] = item["started_ns"]-previous
            pairs[-1]["gap_swap_pages"] = item["swap_before"]-prior_swaps
        pairs[-1][arm] = values
        previous,prior_swaps = item["ended_ns"],item["swap_after"]
    return dict(decide(pairs,report["summary"]),n=n,pin=PLANS[n],
                task_exact={k:v["exact"] for k,v in plan["scores"].items()})


def review(path,n,stamp):
    require(stamp and (not STAMPS[n] or stamp==STAMPS[n]),"wrong external receipt")
    return dict(analyze(*load(path,n,stamp)),registry_sha256=stamp)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--short",type=Path,default=SHORT)
    parser.add_argument("--long",type=Path)
    parser.add_argument("--stamp",help="External sealed registry digest for the 32K repeat")
    a = parser.parse_args()
    results = {"8192":review(a.short,8192,STAMPS[8192])}
    if a.long or a.stamp or (STAMPS[32704] and LONG.exists()):
        results["32704"] = review(a.long or LONG,32704,a.stamp or STAMPS[32704])
    print(json.dumps(dict(lengths=results,both_seals=len(results)==2,release_qualified=False,
                          excluded="p-packed-32704-01 stopped after ten complete processes. Never pooled.",
                          scope="Repeated project. Control scaling is an assumption. No isolated setup clock."),
                     allow_nan=False,indent=2))
