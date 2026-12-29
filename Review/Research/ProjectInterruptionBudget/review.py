"""Host-clock decomposition of published sender screens. No model dependencies."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
BANK=HERE.parents[1]/"docs/prefill/project-cycle2/evidence"
PINS={
    "y-screen-8192-01":"590303288adc0a4b5f57191b371ace4099010e3be6977848f28f56b5fab74b97",
    "v-screen-8192-02":"8c00a0307ed389021506e0634cae27700a14b2d2f106515a4ef1ef6423cce238",
    "v-screen-32704-01":"e994c5ac7135f739c59463bb302321bfff2159a9cd17d9a9d05c6c3c0a2d1dad",
    "w-screen-8192-02":"fc92438d120e6f797efa71448b9c757e73a1937ac2cc136d56b2ace3e9f21ff4",
    "w-screen-32704-01":"1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba",
}


def require(condition,message="sender clock drift"):
    if not condition:
        raise ValueError(message)


def checked(file,pin):
    raw=file.read_bytes()
    require(file.resolve()==file and sha256(raw).hexdigest()==pin,"wrong sealed input")
    return json.loads(raw)


def published(name):
    p=BANK/name
    idx=checked(p/"index.json",PINS[name])
    meta=idx["study"]
    require(not meta["stopped"] and idx["files"]["registry.json"]==meta["evidence"] and
            idx["files"]["plan.json"]==meta["pin"])
    records={k:checked(p/"data"/k,h) for k,h in idx["files"].items()}
    files={f"{i:02}.json":idx["files"][f"{i:02}.json"] for i in range(16)}
    require(records["registry.json"]==dict(schema=1,pin=meta["pin"],files=files,report_sha256=idx["report_sha256"]))
    report=checked(p/"verified.json",idx["report_sha256"])
    plan=records["plan.json"]
    require(records["verified.json"]==report and report["summary"]==checked(p/"summary.json",idx["summary_sha256"])
            and report["summary"]["complete"] and report["pin"]==meta["pin"]
            and plan["profile"]=="screen" and plan["study"]==meta["kind"] and len(report["runs"])==16)
    rows=[]
    for i,v in enumerate(report["runs"]):
        r=records[f"{i:02}.json"]
        e,=r["events"]
        require(r["pin"]==meta["pin"] and r["index"]==i and
                r["arm"]==v["arm"]==plan["arms"][i] and
                r["trace"]["command"]==plan["commands"][i]==v["command"] and
                e["chat"]["visible_ns"]-e["submit_ns"]==v["submit_ns"] and
                e["chat"]["begin_ns"]-e["submit_ns"]==v["queue_ns"])
        if v["mode"]=="decode":
            rows.append((r,v))
    require(len(rows)==8)
    return rows,report["summary"]


def clocks(e,wait):
    """All durations in ns, using the producer's actual signal as the anchor."""
    chat=e["chat"]
    sent=e["submit_ns"]
    claim=chat["begin_ns"]
    t=sent if e["mode"]=="alone" else e["signal_ns"]
    due=t+wait
    out=dict(due_to_submit_ns=sent-due,submit_to_receipt_ns=e["received_ns"]-sent,
             claim_to_callback_ns=chat["first_callback_ns"]-claim,
             claim_to_visible_ns=chat["visible_ns"]-claim,
             submit_to_claim_ns=claim-sent,due_to_claim_ns=claim-due,
             due_to_visible_ns=chat["visible_ns"]-due)
    if e["route"]=="agent_a" and e["agent_a"]["requested_ns"] is not None:
        a=e["agent_a"]
        drained=a["drained_ns"]
        out.update(receipt_to_hint_ns=a["requested_ns"]-e["received_ns"],
                   hint_to_drain_ns=drained-a["requested_ns"],drain_to_claim_ns=claim-drained,
                   submit_to_drain_ns=drained-sent,due_to_drain_ns=drained-due,
                   receipt_after_signal_ns=e["received_ns"]-t)
        require(out["submit_to_drain_ns"]==sum(out[k] for k in
                 ("submit_to_receipt_ns","receipt_to_hint_ns","hint_to_drain_ns")))
    require(all(type(t) is int and t>=0 for t in out.values()))
    return out


def yield_job(row,proof):
    e,=row["events"]
    a=e["agent_a"]
    k=e["value"]
    signal=e["signal_ns"]
    d=clocks(e,{8:8000000,16:22000000}[k])
    receipt=d["receipt_after_signal_ns"]
    require(e["trigger"]=="token" and a["requested_ordinal"]==proof["detected_ordinal"]
            and d["due_to_visible_ns"]==proof["arrival_ns"]
            and d["due_to_submit_ns"]==proof["late_ns"] and d["claim_to_visible_ns"]==proof["private_ns"])
    partial=[sum(len(s["completed_blocks"]) for s in b["veto"]["steps"])
             for b in row["marker"]["decoders"]]
    require(sum(partial)==proof["completed_blocks"])
    job=next(b for b in row["marker"]["decoders"] if b["slot"]==0)
    step,=[s for s in job["veto"]["steps"] if s["ordinal"]==k and not s["resumed"]]
    blocks=step["completed_blocks"]
    yields="discarded_ns" in step
    require(yields==(k==proof["detected_ordinal"]) and step["rechecked"])
    d.update(encoded_after_signal_ns=step["encoded_ns"]-signal,
             next_id_after_signal_ns=a["token_times_ns"][k]-signal,
             committed_after_signal_ns=None if yields else step["committed_ns"]-signal)
    if blocks and not yields:
        require(len(blocks)==3)
        # Sensitivity only. Reuse observed ten-layer host spans from that
        # same prediction with no between-command gaps. The fourth span
        # and duration of the vocabulary head were NOT measured separately.
        durations=[b["completed_ns"]-b["commit_ns"] for b in blocks]
        d["possible_layer40_slack_ns"]=[sum(durations)+v-receipt for v in (min(durations),max(durations))]
        d["observed_remaining_to_id_ns"]=d["next_id_after_signal_ns"]-receipt
        d["receipt_after_final_check_ns"]=receipt-d["encoded_after_signal_ns"]
    return dict(index=row["index"],signal=k,observed_ordinal=a["requested_ordinal"],
                prediction_commits=proof["committed"],partial_commands=partial,
                replayed_layers=10*proof["abandoned_blocks"],clocks=d)


def report():
    prior={}
    for name in PINS:
        rows,s=published(name)
        if name[0]=="y":
            split,summary=rows,s
        else:
            prior[name]=dict(generation_mean_queue_ms={arm:mean(x["queue_ns"] for r,x in rows
                                    if x["arm"]==arm)*1e-6 for arm in sorted({p[1]["arm"] for p in rows})},
                             advanced=s.get("advance",s.get("advance_generation")),
                             early_rechecks=sum(bool(x.get("arrival_in_encoding")) for r,x in rows),
                             peak_holds=s.get("memory_regressions",[]))
    groups={a:[yield_job(r,x) for r,x in split if x["arm"]==a] for a in ("full","quarters")}
    pairs=[]
    for j,(a,b) in enumerate(zip(*groups.values(),strict=True)):
        require(a["signal"]==b["signal"]==(8,16,16,8)[j])
        saved={k:a["clocks"][k]-b["clocks"][k] for k in
               ("due_to_submit_ns","submit_to_claim_ns","claim_to_visible_ns","due_to_visible_ns")}
        require(saved["due_to_visible_ns"]==sum(saved[k] for k in list(saved)[:3]) and
                saved["due_to_visible_ns"]==round(1e6*summary["arrival_saved_ms"][j]))
        pairs.append(dict(full=a,quarters=b,saved=saved))
    work={}
    for arm,jobs in groups.items():
        commits=sum(job["prediction_commits"] for job in jobs)
        chunks=[sum(job["partial_commands"][i] for job in jobs) for i in (0,1)]
        replay=sum(job["replayed_layers"] for job in jobs)
        require(replay==summary["by_arm"][arm]["decode"]["recomputed_layers"])
        work[arm]=dict(prediction_commits=commits,partial_commands_A_B=chunks,
                       commands=commits+sum(chunks),replayed_layers=replay,layer_evaluations=40*commits+replay)
    return dict(earlier=prior,pairs=pairs,work=work,winning_ordinals=summary["winning_ordinals"],
                advance=summary["advance"],mean_scheduled_saved_ms=summary["mean_arrival_saved_ms"],
                measured_layer40=False,paired_p95_established=False)


if __name__=="__main__":
    print(json.dumps(report(),indent=2,sort_keys=True))
