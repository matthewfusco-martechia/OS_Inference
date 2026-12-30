"""Build the local engineering report from a digest-checked, fully replayed catalog."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from statistics import median
import runpy

HERE = Path(__file__).resolve().parent
B = runpy.run_path(str(HERE/"catalog.py"))
ROOT = B["EVIDENCE"].parent
RECOVERY = runpy.run_path(str(HERE.parent/"ProjectRecoveryReview/review.py"))
HISTORY = runpy.run_path(str(HERE.parent/"ProjectAnswerHistory/history.py"))
LABEL = {"00":"Serial","10":"Share history","01":"Prioritize chat","11":"Both enabled"}
LENGTH = {8192:"8K",32704:"32K"}
PREFIX = runpy.run_path(str(HERE.parent/"ProjectPrefixSensitivity/sensitivity.py"))
ACCOUNT = runpy.run_path(str(HERE/"occupancy.py"))
PEAKS = runpy.run_path(str(HERE/"peak_pairs.py"))
HANDOFF = {"live":"After generation","dynamic":"During generation"}


def checked(path,pin):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError("Changed measurement "+str(path))
    return json.loads(data)


def panel_contrasts(diagnostic, record, checker):
    """Attach only views backed by a complete, uniquely matched control."""
    controls = {}
    for key, (_, full) in diagnostic.items():
        if not full["qualification"] and full["complete"] and not full["failures"]:
            identity = full["plan_sha256"], full["evidence_sha256"]
            controls.setdefault(identity, []).append(key)
    for key, (summary, full) in diagnostic.items():
        if any(f.get("quality_loss") is not True for f in full["failures"]):
            summary["contrast_note"] = "A memory or privacy check failed. Comparisons withheld."
            continue
        paired = bool(full["qualification"])
        ref = full["qualification"].get("diagnostic") if paired else None
        if paired and not ref:
            raise ValueError("Missing registered diagnostic control")
        identity = (ref["plan"],ref["evidence"]) if paired else (full["plan_sha256"],full["evidence_sha256"])
        matches = controls.get(identity, [])
        if len(matches)!=1 or (not paired and matches[0]!=key):
            summary["contrast_note"] = "No unique complete control. Comparisons withheld."
            continue
        summary["by_name"] = checker(record(matches[0]), record(key) if paired else None,
                                     not full["complete"])


def load(pin,base=ROOT):
    catalog = checked(base/"catalog.json",pin)["studies"]
    bank = {}
    for name,registration in catalog.items():
        if not B["NAME"].fullmatch(name):
            raise ValueError("Unsafe study name")
        path = base/"evidence"/name
        meta = checked(path/"index.json",registration["stamp"])
        kind = meta["study"]["kind"]
        if kind!=registration["kind"] or registration["stopped"]!=meta["study"]["stopped"]:
            raise ValueError("Trial type changed")
        summary = checked(path/"summary.json",meta["summary_sha256"])
        full = checked(path/"verified.json",meta["report_sha256"])
        if kind=="paired-pilot":
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            readback=runpy.run_path(str(B["SRC"]/"ProjectPairedPilot/panel.py"))
            verified=readback["close"](path/"data",m["pin"],m["evidence"],m["stopped"])
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or any(k not in catalog for k in ("c-smoke-8192-01","fit-8192-01"))
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                or B["encode"](verified)!=B["encode"](full)
                or B["encode"](readback["summarize"](verified))!=B["encode"](summary)):
                raise ValueError("Changed tentative writer comparison")
        if kind in ("restore-probe","restore-keys"):
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            extra=runpy.run_path(str((B["SRC"]/B["KINDS"][kind]).with_name("panel.py")))
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                or B["encode"](extra["display_replay"](path/"data",m,base/"evidence"))!=B["encode"](full)
                or B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("different restore probe evidence")
        if kind in ("history-split","earlier-value","k32-completion"):
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            api,_=B["quality_sources"](path/"data",m,base/"evidence",catalog)
            check_fn=api["validate" if kind!="k32-completion" else "verified_view"]
            counts=check_fn(full,m["pin"],m["evidence"],m["stopped"])
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                or B["encode"](counts)!=B["encode"](summary)):
                raise ValueError("different quality observations")
        if kind in ("turn-window","matrix-plan","pointwise","matrix-parity"):
            m=meta["study"]
            items=B["entries"](path/"data",kind)
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"] or
                B["encode"](B["performance_replay"](path/"data",m))!=B["encode"](full) or
                B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("changed physical performance receipts")
        if kind in B["SESSIONS"]:
            m=meta["study"]
            B["validate_meta"](m)
            api,_=B["session_parents"](path/"data",m,base/"evidence",catalog)
            records=B["entries"](path/"data",kind)
            counts=api["validate"](kind,full,m["pin"],m["evidence"],m["stopped"])
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(records)
                or meta["files"]!=full["session"]["files"] or
                {k:B["receipt"](v) for k,v in records.items()}!=meta["files"]
                or B["encode"](counts)!=B["encode"](summary)):
                raise ValueError("different live decision or sustained handoff")
        if kind in ("digit-choice","current-row","fit-trial","order-robustness"):
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"] or
                B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("changed recovery evidence")
            if kind=="fit-trial":
                parent=full["operand"]
                location,_,_=B["prior"](base/"evidence",parent["pin"],parent["evidence"],("fit-operand",))
                title=Path(location).parent.name
                if (catalog.get(title,{}).get("kind")!="fit-operand" or
                    checked(Path(location).parent/"index.json",catalog[title]["stamp"])["study"]["stopped"]):
                    raise ValueError("missing arithmetic proof")
            audit=B["recovery_check"](path/"data",kind,full,m["pin"],m["evidence"],m["stopped"])
            summary=dict(summary,recovery_audit=audit)
        if kind=="fit-operand":
            items=B["entries"](path/"data",kind)
            encode=B["encode"]
            if (registration["registration"]!=meta["study"]["pin"] or registration["stopped"] is not False
                    or registration["measurements"]!=3 or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                    or encode(B["fit_operand_replay"](path/"data",meta["study"]))!=encode(full)
                    or encode(B["derived"](kind,full))!=encode(summary)):
                raise ValueError("changed synthetic operand study")
        if kind=="unrelated-repeat":
            m=meta["study"]
            B["validate_meta"](m)
            p,s=m["pin"],m["evidence"]
            parent=catalog.get("c-screen-32704-01",{})
            replay=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))["replay"]
            records=B["entries"](path/"data",kind)
            if (registration["registration"]!=p or registration["measurements"]!=len(records)
                or parent.get("kind")!="combined" or parent.get("stopped") is not False
                or parent.get("stamp")!=full["parent"]["index"] or parent.get("registration")!=full["parent"]["pin"]
                or {k:B["receipt"](v) for k,v in records.items()}!=meta["files"]
                or B["encode"](replay(path/"data",p,s))!=B["encode"](full)
                or B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("unrelated repeat or original screen changed")
            B["unrelated_check"](full,p,s,m["stopped"])
        if kind=="receiver-drain":
            replayed=B["receiver_replay"](path/"data",meta["study"],base/"evidence",catalog)
            items=B["entries"](path/"data",kind)
            encode=B["encode"]
            if (registration["registration"]!=meta["study"]["pin"] or registration["stopped"] is not False
                    or registration["measurements"]!=len(items) or
                    {k:B["receipt"](v) for k,v in items.items()}!=meta["files"] or
                    encode(replayed)!=encode(full) or encode(B["derived"](kind,full))!=encode(summary)):
                raise ValueError("changed receiver evidence")
        if kind in ("staggered-attention","slab-schedule"):
            m=meta["study"]
            B["validate_meta"](m)
            p,s=m["pin"],m["evidence"]
            B["stagger_check"](full,p,s,m["stopped"],kind)
            records=B["entries"](path/"data",kind)
            replay=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))["replay"]
            if (registration["registration"]!=p or registration["measurements"]!=len(records)
                or {k:B["receipt"](v) for k,v in records.items()}!=meta["files"]
                or B["encode"](replay(path/"data",p,s,partial=m["stopped"]))!=B["encode"](full)
                or B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("changed staggered evidence")
        if kind=="warm-keys":
            if B["derived"](kind,full)!=summary or full["pin"]!=meta["study"]["pin"]:
                raise ValueError("warm K32 result drift")
            B["warm_key_check"](full,summary.get("contract_verified") is True)
        if kind=="late-warm":
            if B["derived"](kind,full)!=summary or full["pin"]!=meta["study"]["pin"]:
                raise ValueError("changed late resume")
            B["late_warm_check"](full)
        if kind=="backend-clocks":
            replayed={k:v for k,v in full.items() if k!="scorecard"}
            secondary=B["backend_check"](replayed,meta["study"]["pin"],meta["study"]["evidence"],
                                         registration["stopped"])
            if B["encode"](secondary)!=B["encode"](full["scorecard"]) or B["derived"](kind,full)!=summary:
                raise ValueError("backend score drift")
            full=dict(full,scorecard=B["supervised_clocks"](replayed,meta["study"]["pin"],
                                                          meta["study"]["evidence"],registration["stopped"]))
        if kind in ("private-service","prompt-polling"):
            B["private_check"](kind,full)
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed private service summary")
        if kind in ("restore-service","restore-cap"):
            B["service_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"],
                               kind=="restore-cap")
            if B["derived"](kind,full)!=summary:
                raise ValueError("service result changed")
        if kind in ("launch-footprint","tight-cache"):
            B["fresh_memory_check"](kind,full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("fresh memory summary changed")
        if kind=="natural-state":
            B["natural_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("natural state summary changed")
        if kind=="follow-compile":
            B["follow_compile_check"](full,meta["study"]["pin"],meta["study"]["evidence"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed setup clocks")
        if kind=="private-drain":
            m=meta["study"]
            files=B["entries"](path/"data",kind)
            proof=B["private_replay"](path/"data",m,base/"evidence",catalog)
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=3 or
                {k:B["receipt"](v) for k,v in files.items()}!=meta["files"] or
                B["encode"](proof)!=B["encode"](full) or
                B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("private witness changed")
        if kind=="prefix-joint":
            p,s=meta["study"]["pin"],meta["study"]["evidence"]
            parent=checked(path/"data"/"plan.json",p)["parent"]
            source,pp,pe=B["prefix_parent"](base/"evidence",parent,catalog)
            B["prefix_joint_check"](full,p,s,pp,pe)
            replay=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))["replay"]
            if (registration["registration"]!=p or registration["stopped"] or
                    B["encode"](replay(path/"data",p,s,Path(source),pp,pe))!=B["encode"](full) or
                    B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("joint prefix witness changed")
        if kind=="prefix-device":
            B["prefix_device_check"](full,meta["study"]["pin"],meta["study"]["evidence"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed mapping proof")
        if kind=="older-keys":
            p,s=meta["study"]["pin"],meta["study"]["evidence"]
            plan=checked(path/"data"/"plan.json",p)
            args=B["older_parents"](base/"evidence",plan)
            parents=["choice-01","order-01",Path(args[1]).parent.name,Path(args[5]).parent.name]
            if (registration["registration"]!=p or any(k not in catalog for k in parents) or
                    any(plan[k]!=full[k] for k in ("order_pin","order_evidence","parent_pin","parent_evidence",
                                                    "keys","choice_index","stage")) or B["derived"](kind,full)!=summary):
                raise ValueError("Changed older key registration")
            B["older_check"](full,p,s,registration["stopped"])
        if kind=="recall-groups":
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            plan=checked(path/"data"/"plan.json",m["pin"])
            if (registration["registration"]!=m["pin"] or registration["measurements"]!=len(items)
                or any(k not in catalog for k in ("order-01","k32-02","choice-01"))
                or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                or B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("Changed K16 comparison")
            B["recall_check"](path/"data",plan,full,m["pin"],m["evidence"],m["stopped"])
        if kind=="older-values":
            m=meta["study"]
            B["validate_meta"](m)
            items=B["entries"](path/"data",kind)
            plan=checked(path/"data"/"plan.json",m["pin"])
            flags=B["older_values"](base/"evidence",plan,full,m)
            parents=["choice-01","order-01",*[Path(flags[i]).parent.name for i in (1,5,9)]]
            if (registration["registration"]!=m["pin"] or any(k not in catalog for k in parents) or
                registration["measurements"]!=len(items) or {k:B["receipt"](v) for k,v in items.items()}!=meta["files"]
                or B["encode"](B["derived"](kind,full))!=B["encode"](summary)):
                raise ValueError("Changed older value registration")
        if kind=="layer-history":
            B["layer_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed layer history")
        if kind=="chunk-drain":
            B["chunk_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed late wait summary")
        if kind=="half-exact":
            B["half_check"](full,meta["study"]["pin"],meta["study"]["evidence"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed half result")
        if kind=="timed-state":
            B["state_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("timed state summary changed")
        if kind=="activation-counts":
            B["activation_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if B["derived"](kind,full)!=summary:
                raise ValueError("activation summary changed")
        if kind=="restore-fit":
            budget=B["fit_check"](full,meta["study"]["pin"],meta["study"]["evidence"],registration["stopped"])
            if full["budget_check"]!=budget or B["derived"](kind,full)!=summary:
                raise ValueError("changed restore summary")
        if kind=="combined" and full["profile"]=="safety":
            if (registration["stopped"] or registration["registration"]!=full["pin"]
                    or registration["measurements"]!=len(meta["files"]) or B["derived"](kind,full)!=summary):
                raise ValueError("changed safety registration")
            summary=dict(summary,positions=safety_replay(path/"data",meta,full))
        if (kind=="combined" and full["profile"] in ("smoke","screen") and
                full["complete"] and not registration["stopped"]):
            if B["derived"](kind,full)!=summary:
                raise ValueError("changed queue summary")
            throughput=runpy.run_path(str(HERE.parent/"ProjectCorrectThroughput/review.py"))["review"]
            work=throughput(path/"data",meta["study"]["pin"],meta["study"]["evidence"])
            if work["n"]!=full["n"] or work["profile"]!=full["profile"] or work["pin"]!=full["pin"]:
                raise ValueError("wrong queue completion evidence")
            summary=dict(summary,correct_work=work)
        if kind=="ac" and name=="ac-02":
            latency=runpy.run_path(str(HERE.parent/"ProjectCorrectLatency/latency.py"))["review"]()
            if latency["index_sha256"]!=registration["stamp"] or latency["plan"]!=full["plan"]:
                raise ValueError("wrong AC completion evidence")
            summary=dict(summary,correct_latency=latency)
        if kind=="selective" and full["plan_sha256"]==RECOVERY["PLAN"]:
            def raw(key):
                return checked(path/"data"/key,meta["files"][key])
            plan=raw("plan.json")
            traces=[raw(f"{i:02}.trace.json") for i in range(len(plan["jobs"]))]
            summary=dict(summary,recovery_intervals=RECOVERY["intervals"](plan,traces),
                         answer_history=HISTORY["review"](path))
        if kind=="interactive" and summary["profile"]=="pilot":
            compute = runpy.run_path(str(HERE/"opportunities.py"))["examine"]
            replay = []
            for i in (2,4):
                f = f"{i:02}.json"
                trial = checked(path/"data"/f,meta["files"][f])
                row, = trial["events"]
                replay.append(compute(row))
            summary = dict(summary,opportunities=replay)
        if kind=="prefix" and registration["stamp"]==PREFIX["INDEX"]:
            analysis=PREFIX["review"](path)
            if analysis["advance"]!=summary["advance"]:
                raise ValueError("Independent prefix timing check disagrees")
            summary=dict(summary,host_control=analysis)
        if kind=="projections":
            screens=runpy.run_path(str(HERE.parent/"ProjectPackedDecision/decision.py"))
            decision=screens["review"](path,summary["n"],meta["study"]["evidence"])
            if decision["advance"] is not summary["advance"] or decision["release_qualified"] is not False:
                raise ValueError("changed projection decision")
            summary=dict(summary,interval_review=decision)
            clean = []
            for i in range(2,14):
                f=f"{i:02}.json"
                trial=checked(path/"data"/f,meta["files"][f])
                clean.append((trial["started_ns"],trial["ended_ns"]))
            gaps=[(t2-t1)*1e-9 for (_,t1),(t2,_) in zip(clean[::2],clean[1::2],strict=True)]
            if min(gaps)<0:
                raise ValueError("overlap between paired readers")
            summary=dict(summary,pair_gaps_s=gaps)
        if kind in ("warm","boundaries","handoff","transition","prefix","service","veto","generation-interrupt",
                    "yield","postnorm","prefix-check") and summary["profile"]!="audit":
            parts = []
            markers = []
            arrivals = []
            for i in range(6 if kind=="prefix-check" else 0,len(full["runs"])):
                f=f"{i:02}.json"
                item=checked(path/"data"/f,meta["files"][f])
                parts.append((item["started_ns"],item["ended_ns"]))
                if kind=="warm":
                    arrivals.append(item)
                if kind in PEAKS["ARMS"]:
                    markers.append(item["marker"])
            if kind=="warm":
                plan=checked(path/"data"/"plan.json",meta["files"]["plan.json"])
                visible=runpy.run_path(str(HERE.parent/"ProjectVisibleCallback/review.py"))["review"]
                summary["callback_guard"]=visible(plan,full,arrivals)
                if summary["callback_guard"]["visibility_valid"]:
                    complete=runpy.run_path(str(HERE.parent/"ProjectWarmCompletion/review.py"))["review"]
                    summary["correct_stop"]=complete(plan,full,arrivals)
                    if summary["profile"]!="screen":
                        joint=runpy.run_path(str(HERE.parent/"ProjectWarmContinuity/review.py"))["review"]
                        summary["continuity"]=joint(plan,full,arrivals,full["screen_link"])
            if kind in PEAKS["ARMS"]:
                summary=dict(summary,peak_pairs=PEAKS["compare"](kind,full["runs"],markers))
            if len(parts)%2:
                raise ValueError("sender trial has an unpaired process")
            gaps=[(c-b)/1e9 for (a,b),(c,d) in zip(parts[::2],parts[1::2],strict=True)]
            if not gaps or min(gaps)<0:
                raise ValueError("overlap or missing paired sender processes")
            summary=dict(summary,pair_gaps_s=gaps)
        def read_clock(key):
            if kind in ("follow-up","follow-compile","shuffle-run") and key=="rows.jsonl":
                raw=(path/"data"/key).read_bytes()
                if sha256(raw).hexdigest()!=meta["files"][key]:
                    raise ValueError("Changed follow-up clocks")
                return list(map(json.loads,raw.splitlines()))
            return checked(path/"data"/key,meta["files"][key])
        if kind=="receiver-drain":
            records=[read_clock(f"0{i}.json") for i in range(4)]
            starts=[r["events"][0]["receiver_drain"]["before"]["active_bytes"] for r in records]
            summary=dict(summary,initial_active=starts,counters=receiver_counters(full,records))
        account=ACCOUNT["summarize"](kind,meta["files"],read_clock)
        if kind=="sustained-long":
            root=path/"data"
            m=meta["study"]
            B["validate_meta"](m)
            B["sustained_long_check"](full)
            ref=read_clock("plan.json")["short"]
            parent=B["prior"](base/"evidence",ref["pin"],ref["stamp"],("sustained-chat",))
            title=Path(parent[0]).parent.name
            if (catalog.get(title,{}).get("kind")!="sustained-chat" or
                checked(Path(parent[0]).parent/"index.json",catalog[title]["stamp"])["study"]["stopped"] or
                m["pin"]!=registration["registration"] or full["pin"]!=m["pin"] or
                B["receipt"](B["read"](root/"registry.json"))!=m["evidence"] or
                B["encode"](summary)!=B["encode"](full["summary"]) or
                {k:B["receipt"](v) for k,v in B["entries"](root,kind).items()}!=meta["files"]):
                raise ValueError("changed sustained controls")
        if kind=="sustained-chat":
            visible=runpy.run_path(str(HERE.parent/"ProjectVisibleCallback/review.py"))["review"]
            records=[read_clock(f"{i:02}.json") for i in range(len(full["runs"]))]
            summary=dict(summary,callback_guard=visible(read_clock("plan.json"),full,records))
        bank[name]=(kind,dict(summary,occupancy=account),full)
    splits={}
    for name,(kind,s,r) in bank.items():
        if kind!="history-split":
            continue
        group=splits.setdefault(tuple(sorted(r["pair_pins"].items())),{})
        if r["side"] in group:
            raise ValueError("repeated precision contrast")
        group[r["side"]]=(name,r)
    for group in splits.values():
        api=runpy.run_path(str(B["SRC"]/B["KINDS"]["history-split"]))
        joined=api["join"](**group)
        key=group.get("value") or group["key"]
        bank[key[0]][1]["joined"]=joined
    diagnostic={name:(s,r) for name,(kind,s,r) in bank.items() if kind=="panel" and r["phase"]=="diagnostic"}
    if diagnostic:
        checker=runpy.run_path(str(HERE.parent/"ProjectPanelReview/review.py"))["analyze"]
        def record(key):
            p=base/"evidence"/key
            idx=checked(p/"index.json",catalog[key]["stamp"])
            return (p/"data",idx["study"]["pin"],idx["study"]["evidence"],p/"verified.json",idx["report_sha256"])
        panel_contrasts(diagnostic, record, checker)
    matched=[(name,s,r) for name,(kind,s,r) in bank.items()
             if kind=="matched-history" and r["complete"] and not r["failures"]]
    structured=[(name,r) for name,(kind,s,r) in bank.items()
                if kind=="schema" and r["complete"] and not r["failures"]]
    if matched:
        review=runpy.run_path(str(HERE.parent/"ProjectConditionalReview/review.py"))["review"]
        extra={}
        if structured:
            (key,info),=structured
            path=base/"evidence"/key
            index=checked(path/"index.json",catalog[key]["stamp"])
            trial="05.result.json"
            ids=checked(path/"data"/trial,index["files"][trial])["token_ids"]
            extra=dict(schema=info,schema_on_ids=ids)
        for key,summary,full in matched:
            summary["history_check"]=review(base/"evidence/k32-02",matched=full,**extra)
    for kind,summary,full in bank.values():
        if kind=="cross-history" and full["complete"]:
            if len(matched)!=1:
                raise ValueError("missing matched control for crossed histories")
            compare=runpy.run_path(str(HERE.parent/"ProjectCrossHistory/study.py"))["agreement"]
            summary["matched_agreement"]=compare(full,matched[0][2])
    if "k32-02" in bank and "ac-02" in bank:
        # Join by the original registered questions, never by a model name or a row number alone.
        split=runpy.run_path(str(HERE.parent/"ProjectQualitySplit/split.py"))
        if not all(catalog[name]["stamp"]==stamp for name,stamp in split["PINS"].items()):
            raise ValueError("matched questions need their two pinned packages")
        bank["k32-02"][1]["matched_questions"]=split["review"](base/"evidence")
    if "k32-02" in bank:
        inputs={}
        labels={"repeat":"repeat","fast-k32":"fast","native-width":"native","active-kv":"active"}
        for key,(kind,_,full) in bank.items():
            if kind not in labels or catalog[key]["stopped"] or full.get("failures"):
                continue
            if kind=="active-kv" and not full.get("same_profile_repeatable"):
                continue
            label=labels[kind]
            if label in inputs:
                raise ValueError("more than one completed width study")
            inputs[label]=(base/"evidence"/key,catalog[key]["stamp"])
        verifier=runpy.run_path(str(HERE.parent/"ProjectWidthReview/review.py"))["review"]
        bank["k32-02"][1]["width_check"]=verifier(base/"evidence/k32-02",**inputs)
    if {"k32-02","c-smoke-32704-01","sharedk32-32704-01"} <= bank.keys():
        crossover=runpy.run_path(str(HERE.parent/"ProjectPrecisionCrossover/review.py"))["review"]
        bank["k32-02"][1]["crossover"]=crossover(base.parent)
    if {"order-01","k32-02","schema-01"} <= bank.keys():
        order_review=runpy.run_path(str(HERE.parent/"ProjectOrderAttribution/review.py"))
        if any(catalog[key]["stamp"]!=pin for key,(pin,_,_) in order_review["PINS"].items()):
            raise ValueError("order attribution needs all three registered packages")
        bank["order-01"][1]["order_attribution"]=order_review["review"](base/"evidence")
        isolate=runpy.run_path(str(HERE.parent/"ProjectLossIsolation/review.py"))
        bank["order-01"][1]["loss_check"]=isolate["review"](base/"evidence")
        if "panel-01" in catalog:
            guard=runpy.run_path(str(HERE.parent/"ProjectOrderGuard/guard.py"))
            bank["order-01"][1]["ordered_guard"]=guard["review"](base/"evidence")
    if {"w-screen-32704-01","sharedk32-32704-01"}<=set(bank):
        answer=runpy.run_path(str(HERE.parent/"ProjectWarmAnswers/review.py"))["review"]
        parity=runpy.run_path(str(HERE.parent/"ProjectWarmParity/review.py"))["review"]
        seals={}
        destination=bank["w-screen-32704-01"][1]
        for name,(kind,s,r) in bank.items():
            if kind=="warm-keys":
                path=base/"evidence"/name
                meta=checked(path/"index.json",catalog[name]["stamp"])["study"]
                label="control" if s.get("contract_verified") else "screen"
                if label in seals:
                    raise ValueError("ambiguous 32K private-feedback evidence")
                seals[label]=(path/"data",meta["pin"],meta["evidence"])
                if label=="screen":
                    destination=s
        destination["warm_answers"]=answer(root=base.parent,screen=seals.get("screen"))
        destination["private_feedback"]=parity(root=base.parent,**seals)
    def order(named):
        name,(_,s,r) = named
        return (s.get("n",r.get("n",0)),name)
    return dict(sorted(bank.items(),key=order))


def table(head,rows,caption="",chosen=None):
    top = "".join('<th scope="col">'+x+'</th>' for x in head)
    body = []
    for idx,row in enumerate(rows):
        if len(row)!=len(head):
            raise ValueError("Column mismatch")
        style = ' class="chosen"' if chosen is not None and idx==chosen else ""
        body.append('<tr'+style+'><th scope="row">'+row[0]+'</th>'+
                    "".join("<td>"+s+"</td>" for s in row[1:])+"</tr>")
    cap = "<caption>"+caption+"</caption>" if caption else ""
    return '<div class="scroll"><table>'+cap+'<thead><tr>'+top+'</tr></thead><tbody>'+"".join(body)+'</tbody></table></div>'


def bars(title,values,display,best=None):
    top = max(t for _,t in values)
    if not top>0 or any(t<0 for _,t in values):
        raise ValueError("Bad domain")
    out = ["<div><h3>"+title+"</h3>"]
    for k,(key,x) in enumerate(values):
        style = "group highlight" if k==best else "group"
        out.append(f'<div class="{style}"><div class="line"><span>{key}</span><span>{display(x)}</span></div>'
                   f'<div class="track" aria-hidden="true"><span style="width:{100*x/top:.5f}%"></span></div></div>')
    return "".join(out)+"</div>"


def wait(t):
    return f"{t:,.1f} ms" if t<1000 else f"{t/1000:.2f} s"


def delta(saved):
    tone = "positive" if saved>=0 else "negative"
    return f'<span class="{tone}">{-saved:+.2f}%</span>'.replace(">-",">−")


def link(name,title="View measurements"):
    return f'<a href="evidence/{name}/verified.json">{escape(title)}</a>'


def section(key,index,title,content):
    return f'<section id="{key}"><div class="tag">{index}</div><h2>{title}</h2>'+content+'</section>'


def explain_mode(cell,details=False):
    rows = cell["mode"]
    ordered = [(LABEL[k],rows[k]) for k in LABEL]
    out = []
    if not details:
        out.append('<div class="flex">'+bars("Arrival to visible chat",[(k,t["visible_chat_ms"]) for k,t in ordered],
                                             wait,3)+bars("Time until the last output",[(k,t["last_output_s"])
                                             for k,t in ordered],lambda x:f"{x:.2f} s",3)+'</div>')
    cols = ["Setting","Chat","Last output","Retained KV","Peak sample","Deferred"]
    values = [[k,wait(t["visible_chat_ms"]),f'{t["last_output_s"]:.2f} s',f'{t["retained_cache_mib"]:,.1f} MiB',
               f'{t["peak_sampled_gib"]:.3f} GiB',"Yes" if t["deferred"] else "No"] for k,t in ordered]
    if details:
        out.append(table(cols,values))
    else:
        out.append('<details><summary>Memory, deferrals and exact times</summary>'+table(cols,values,chosen=3)+'</details>')
    saving = cell["retained_cache_saving_mib"]
    if saving is None:
        held = ("The unshared queue retired A before retrying B. The two modes keep different histories, "
                "so the retained bytes cannot establish a memory saving.")
    elif saving:
        held = f'Both histories survived. Sharing saved <strong>{saving:,.1f} MiB</strong> of retained cache.'
    else:
        held = "These queues retained the same cache allocation."
    out.append(f'<p class="kicker">Compared with serial service, the change in time to the last output was '
               f'{delta(cell["joint_completion_saved_pct"])}. {held} '
               f'{cell["exact_out_of_three"]} of 3 responses were correct in each setting.</p>')
    return "".join(out)


def correct_work(work):
    rows=[]
    if (work["p95_established"] or work["limit_bytes"]!=2560<<20 or
            work["reserve_bytes"]!=2560*46080 or
            work["phase_order_confounded"]!=(work["profile"]=="screen") or
            len(work["panels"])!={"smoke":1,"screen":8}[work["profile"]]):
        raise ValueError("queue evidence scope")
    settings={"00":"Serial","10":"Share","01":"Priority","11":"Both"}
    for arm,label in settings.items():
        a=work["arms"][arm]
        j,t=a["jobs"],a["all_three"]
        queues=len(work["panels"])
        if (a["indices"]!=[panel[arm] for panel in work["panels"].values()] or
                j["attempted"]!=3*queues or t["attempted"]!=queues or
                not 0<a["last_callback_ns"]<=a["service_ns"]<=a["process_ns"] or
                any(v["correct"]+v["wrong"]+v["truncated"]!=v["attempted"] or
                    v["primary_exact"]!=v["correct"]+v["capped_exact"] or
                    v["correct_per_service_min"]!=60_000_000_000*v["correct"]/a["service_ns"] or
                    v["correct_per_process_min"]!=60_000_000_000*v["correct"]/a["process_ns"]
                    for v in (j,t))):
            raise ValueError("incomplete queue outcomes or clock mismatch")
        rows.append([label,f'{j["correct"]} / {j["attempted"]}',str(j["wrong"]),str(j["truncated"]),
                     f'{t["correct"]} / {queues}',f'{j["correct_per_service_min"]:.2f}',
                     f'{j["correct_per_process_min"]:.2f}',f'{j["failed_service_ns"]/1e9:.2f} s',
                     str(a["deferrals"]),f'{a["sampled_peak_bytes"]/2**30:.2f} GiB'])
    note=('The screen reverses execution order between reading and generation. '
          'That prevents us from isolating the effect of the arrival phase. '
          if work["phase_order_confounded"] else
          'One queue per setting. The rates describe these trials only. ')
    if any(d["arrival_boundary"]=="terminal_boundary" for d in work["workload_design"].values()):
        note+='After ID 20 at 32K, only the first agent’s stop remained. '
    if work["n"]==32704:
        note+='For deferred second agents, the first history was released before retry. '
    return ('<h3>'+LENGTH[work["n"]]+' · Correct answers per minute</h3>'+
            table(["Mode","Correct","Wrong","Capped","All three","Service / min","Process / min",
                   "Failed calls","Deferrals","Sampled peak"],rows,
                  "Same 2,560 MiB KV cap and 112.5 MiB chat reserve. A success requires an exact reply "
                  "and an observed stop. All three means that every job in a queue succeeded.")+
            '<p>Service runs through the last return. Process time also includes setup and exit. '
            'Both rates charge time spent on misses. Failed call times exclude nested chat. '
            'A deferred call counts once when delivered. '+note+'These trials cannot establish p95.</p>')


def queue_screen(name,s,r):
    """Show time to last output for each reuse class. Keep the guard's own comparator."""
    if (r["profile"]!="screen" or not r["complete"] or
            B["derived"]("combined",r)!={k:v for k,v in s.items() if k not in ("correct_work","occupancy")}):
        raise ValueError("inconsistent queue screen")
    groups = []
    reasons = []
    for agent,label in (("agent_b","Compatible"),("unrelated","Unrelated")):
        cells = [c for k,c in s["cells"].items() if k.split(".")[0]==agent]
        if len(cells)!=4 or len({c["authorized_reuse"] for c in cells})!=1:
            raise ValueError("wrong queue screen groups")
        def mean(mode,k):
            return sum(c["mode"][mode][k] for c in cells)/len(cells)
        a,b = [mean(m,"last_output_s") for m in ("00","11")]
        groups.append([label,f'{cells[0]["authorized_reuse"]:,}',f'{a:.2f} s',f'{b:.2f} s',
                       delta(100*(1-b/a)),wait(mean("00","visible_chat_ms")),wait(mean("11","visible_chat_ms"))])
    for key,c in sorted(s["cells"].items()):
        if not c["completion_guard"]:
            a,b = [c["mode"][m]["last_output_s"] for m in ("10","11")]
            reasons.append(f'{queue_title(key)} took {b:.3f} s with both features and {a:.3f} s '
                           f'with sharing alone. The {100*(b/a-1):.2f}% increase exceeded the 10% limit.')
        if not c["priority_reduces_wait"]:
            reasons.append(queue_title(key)+' failed to reduce chat wait in both comparisons.')
    if not s["observations_complete"]:
        reasons.append("The memory and observation checks did not all pass.")
    if bool(reasons)==s["eligibility_for_matched_arrivals"] or s["p95_established"]:
        raise ValueError("queue verdict disagrees with evidence")
    decision = "Hold the matched-arrival test." if reasons else "Eligible to test matched arrivals."
    peak=r["summary"]["peak_gib"]
    return ('<div class="panel"><h3>'+LENGTH[r["n"]]+' · Two agents and private chat</h3>'
            '<p><strong>'+decision+'</strong> '+" ".join(reasons)+'</p>'+
            table(["History","Reused IDs","Serial finish","Both finish","Change","Serial chat","Both chat"],
                  groups,"Mean of four scenarios per row. Finish measures time to the last output. "
                  "Change compares group means. Chat measures the wait until the first visible reply.")+
            f'<p>Peak sampled memory was {peak:.5f} GiB. '
            f'The highest sample was {abs(12-peak)*1024:.2f} MiB {"below" if peak<12 else "at or above"} 12 GiB. '
            'Samples can miss shorter peaks. Each setting ran once per scenario. '
            'Run order varied with arrival phase. These data cannot establish a p95 wait or a fresh-read gain. '
            +link(name)+'</p></div>')


def unrelated_repeat(name,r):
    gap_pages,total_pages=B["unrelated_check"](r,r["pin"],r["stamp"],r["failure"] is not None)
    c=r["original"]["comparison"]
    out=['<div class="panel"><h3>32K · Unrelated agent, short chat at 250 ms</h3>',
         f'<p><strong>The original {100*(c["finish_ratio"]-1):.2f}% increase still fails the 10% limit.</strong> '
         f'The original pair ran {c["between_ns"]/1e9:,.1f} s apart. System swap-outs increased by '
         f'{gap_pages:,} pages in that gap and {total_pages:,} pages across all gaps in the 42-process screen. '
         'These counters cover the whole host.</p>']
    rows=[]
    for x in r["runs"]:
        t=x["tasks_ns"]
        a,b,h=[t[k] for k in ("agent_a","unrelated","chat_short")]
        gap=x["pressure"]["gap_ns"]
        rows.append([f'{x["index"]:02d} · '+("Priority" if x["arm"]=="11" else "FIFO"),
                     "—" if gap is None else f'{gap/1e9:.1f} s',
                     wait(h["response_text"]/1e6),f'{a["response_id"]/1e9:.2f} / {a["stop"]/1e9:.2f}',
                     f'{b["response_id"]/1e9:.2f} / {b["stop"]/1e9:.2f}',f'{b["service_to_first"]/1e9:.2f} s',
                     f'{x["finish_ns"]/1e9:.3f} s',f'{x["sampled_peak_bytes"]/2**30:.3f} GiB',
                     f'{x["peak_swapped_or_compressed_bytes"]/2**20:.2f} MiB'])
    if rows:
        out.append(table(["Run","Gap","Chat text","A first / stop","Other first / stop","Other to first",
                          "Last ID","Peak sample","Compressed or swapped"],rows,
                         "Agent times in seconds from common arrival. Other to first starts at the admitted retry. "
                         "Chat wait starts at its scripted arrival. The last column is the highest process sample."))
    if r["failure"]:
        f=r["failure"]
        out.append(f'<p>Stopped at slot {f["index"]:02d} ({escape(f["reason"])}). No paired result.</p>')
    elif r["comparison"] is not None:
        comparisons=[]
        for q in r["comparison"]["pairs"]:
            order="FIFO first" if q["order"][0]=="10" else "Priority first"
            decision="Within 10%" if q["within_10pct"] else "Over 10%"
            comparisons.append([order,f'{q["between_ns"]/1e9:.1f} s',f'{q["chat_text_delta_ns"]/1e9:+.3f} s',
                f'{q["delta_components_ns"]["u_start_to_first"]/1e9:+.3f} s',f'{q["delta_ns"]/1e9:+.3f} s',
                f'{100*(q["finish_ratio"]-1):+.2f}%',decision])
        out.append(table(["Order","Gap","Chat wait","Other to first","Last ID","Change","Check"],comparisons,
                         "Priority minus FIFO. These differences do not identify the cause of variation."))
    if r["interprocess_swapouts_pages"]:
        out.append(f'<p>Comparison withheld. System swap-outs increased by '
                   f'{r["interprocess_swapouts_pages"]:,} pages between repeat launches.</p>')
    scores=(f'{r["correct_stops"]}/{r["tasks"]} correct stops. Every verified process had zero swap-outs. '
            if rows else "No verified responses or process durations. ")
    out.append(f'<p>{len(rows)}/4 processes verified. '+scores+
               'The workload repeats three questions. A’s known wrong answer remains the reference. '
               'The second agent cannot share across projects and must defer until the owner releases A. '
               'No p95 or release credit. '+link(name)+'</p></div>')
    return "".join(out)


def receiver_counters(doc,records):
    """Account for each sampled maximum without changing the sealed decision."""
    windows=("private_chunk","b_window","process")
    points=[]
    for run,record in zip(doc["runs"],records,strict=True):
        a,b,_=record["events"]
        mark=a["receiver_drain"]
        windows_ns=((a["clock_ns"]+mark["after"]["end_ns"],a["clock_ns"]+mark["evaluated"]["begin_ns"]),
                    (b["start_ns"],b["end_ns"]),(0,record["ack_ns"]+1000))
        samples=[(round(x["seconds"]*1e9),x["rows"]["TOTAL"],x["rows"]["mapped file"])
                 for x in record["trace"]["samples"]]
        point={}
        for key,(start,end) in zip(windows,windows_ns,strict=True):
            section=[p for p in samples if start<=p[0]<=end]
            def components(sample):
                t,total,mapped=sample
                resident=total["resident_bytes"]
                excess=max(0,mapped["wired_bytes"]-mapped["resident_bytes"])
                extra=max(0,total["wired_bytes"]-resident-excess)
                return dict(peak=resident+excess+extra,resident=resident,dirty=total["dirty_bytes"],
                            mapped_wired=mapped["wired_bytes"],excess=excess,extra=extra,at=t)
            high=max(map(components,section),key=lambda p:(p["peak"],p["at"]))
            if run[key]!=dict(samples=len(section),peak_bytes=high["peak"],peak_ns=high["at"]):
                raise ValueError("receiver sample window drift")
            point[key]=dict(high,max_resident=max(p[1]["resident_bytes"] for p in section),
                            max_dirty=max(p[1]["dirty_bytes"] for p in section))
        points.append(point)
    out=[]
    for pair in doc["pairs"]:
        i,j=pair["base"],pair["clear"]
        for key in windows:
            x,y=points[i][key],points[j][key]
            d={k:x[k]-y[k] for k in x if k!="at"}
            if d["peak"]!=pair["saved_bytes"][key] or d["peak"]!=d["resident"]+d["excess"]+d["extra"]:
                raise ValueError("receiver peak decomposition")
            out.append(dict(base=i,clear=j,window=key,change=d,
                            mapped_only=d["peak"]==d["excess"]>0 and d["extra"]==d["resident"]==
                                        d["dirty"]==d["max_resident"]==d["max_dirty"]==0))
    return out


def receiver_explanation(comparisons):
    labels={"private_chunk":"B private chunk","b_window":"B call","process":"Whole process"}
    rows=[]
    warnings=[]
    for p in comparisons:
        label=f'{p["base"]} vs {p["clear"]} · '+labels[p["window"]]
        rows.append([label]+[f'{p["change"][k]/2**20:+,.2f}' for k in
                    ("peak","resident","excess","extra","mapped_wired","dirty","max_resident","max_dirty")])
        if p["mapped_only"]:
            warnings.append(label)
    warn=('<p><strong>Only the mapped excess changed the estimate</strong> for '+
          ", ".join(warnings)+'. Sampled resident and dirty maxima were unchanged.</p>') if warnings else ""
    return (table(["Pair and window","Peak","Resident","Mapped excess","Wired floor","Mapped wired",
                   "Dirty","Max resident","Max dirty"],rows,
                  "Control minus clear in MiB. Positive values indicate lower samples with clearing.")+
            '<p>At each estimated peak, count resident bytes plus any mapped wired bytes above mapped '
            'resident bytes. The wired floor adds only enough to reach total wired bytes. These three '
            'changes sum to the peak change before rounding. Mapped wired and dirty are separate '
            'counters at that sample. The last two columns compare independent maxima over the window. '
            'The samples may fall at different points in the work.</p>'+warn)


def receiver_panel(name,r,bank):
    parent="c-screen-32704-01"
    if (parent not in bank or bank[parent][0]!="combined" or
            B["receipt"](B["encode"](bank[parent][2]))!="871bb19b3b3f4c5674782e830db4f48969cc2818eeb14525c9afcaaa35966c4b"):
        raise ValueError("wrong 32K receiver parent")
    summary=B["receiver_summary"](r)
    decision="Both orders met the memory and time checks" if summary["mechanism_passed"] else "Hold"
    rows=[]
    active=bank[name][1]["initial_active"]
    def mib(n):
        return f"{n/2**20:,.2f}"
    for item in r["runs"]:
        arm="Clear" if item["arm"]=="clear" else "Control"
        rows.append([str(item["index"])+" · "+arm,mib(active[item["index"]]),mib(item["before_cached_bytes"]),
                     mib(item["freed_bytes"]),
                     *[mib(item[w]["peak_bytes"]) for w in ("private_chunk","b_window","process")],
                     f'{item["b_ttft_ns"]/1e9:.3f}',f'{item["b_call_ns"]/1e9:.3f}',f'{item["elapsed_ns"]/1e9:.3f}'])
    verdicts=[]
    for pair in r["pairs"]:
        bad=[k for k,v in pair["gates"].items() if not v]
        verdicts.append(f'Control {pair["base"]} vs clear {pair["clear"]} · '+
                        (("missed "+", ".join(bad)) if bad else "passed"))
    def gap(values):
        return max(abs(values[a]-values[b]) for a,b in ((0,1),(3,2)))
    pool_gap=gap([row["before_cached_bytes"] for row in r["runs"]])
    return ('<details><summary>32K · Clear cached buffers before agent B · '+decision+'</summary>'
            '<p>Four new processes repeated case 24 with a shared prefix and long private chat during A. '
            'B began after chat. The trial cleared the MLX buffer pool before allocating B’s private tail.</p>'+
            table(["Run","Active before","Pool before","Pool drop","Private chunk","B peak","Process peak",
                   "B first ID","B call","Process time"],
                  rows,"MLX sizes and sampled peaks in MiB. B times start at its call. Process seconds include load, "
                  "audits and exit.")+
            '<p>'+' · '.join(verdicts)+'. Each order needs at least 512 MiB less cached memory and '
            '512 MiB lower B and process samples, stable active bytes, no peak counter increases '
            'and at most 3% additional time on each clock. The private chunk is descriptive. '
            f'The largest starting gaps within pairs were {mib(gap(active))} MiB active and '
            f'{mib(pool_gap)} MiB cached. Samples can miss spikes. Cache release alone cannot establish '
            'a physical saving.</p>'+receiver_explanation(bank[name][1]["counters"])+
            f'<p>System swap-outs between processes {sum(r["interprocess_swapouts"])}. '
            'All 224 predictions and 12 active states matched. A repeated the wrong answer four times. '
            'B and chat were correct. Quality still blocks release. '+link(parent,"Original screen")+
            ' · '+link(name,"Receiver receipts")+'</p></details>')


def queue_title(key):
    b,t,at = key.split(".")
    rate = "read after "+at[5:]+" ms" if at.startswith("read-") else "generation after ID "+at[7:]
    return f'{"Compatible" if b=="agent_b" else "Unrelated"} · {t.replace("chat_","")} chat · {rate}'


def safety_replay(folder,meta,r):
    """Repeat admission, cancellation, cache and strict decimal checks from the raw controls."""
    helper=runpy.run_path(str(HERE.parent/"ProjectCorrectThroughput/review.py"))
    scorer=runpy.run_path(str(HERE.parent/"ProjectSharedAnswers/review.py"))
    c,classic=helper["helpers"]()
    n=r["n"]
    manifest=scorer["pinned"](scorer["ROOT"]/"project-verification/manifest.json",scorer["MANIFEST"])
    cases={v["name"]:v for v in manifest["cases"] if v["size"]==n}
    def read(k):
        return checked(folder/k,meta["files"][k])
    p=read("plan.json")
    jobs=c["D"]["commands"](n,"safety")
    pin=r["pin"]
    keys=[f"{i:02}.json" for i in range(len(jobs))]
    reg=read("registry.json")
    if (meta["study"]["pin"]!=pin or meta["files"]["plan.json"]!=pin or p["n"]!=n
            or p["profile"]!="safety" or p["commands"]!=jobs or r["complete"] is not True
            or c["digest"](c["encode"](p))!=pin or set(meta["files"])!=set(keys+["plan.json","registry.json","verified.json"])
            or reg!=dict(schema=1,pin=pin,files={k:meta["files"][k] for k in keys},
                         report_sha256=meta["files"]["verified.json"])
            or meta["study"]["evidence"]!=meta["files"]["registry.json"]
            or c["encode"](read("verified.json"))!=c["encode"](r)):
        raise ValueError("wrong safety panel")
    cases["chat_long"]=dict(cases["chat_short"],name="chat_long",length=1024,sha256=p["long_private"])
    controls={cmd[6]:v["tasks"][cmd[6]]["score"] for cmd,v in zip(jobs,r["runs"],strict=True)
              if cmd[5]=="alone" and cmd[2]=="forced"}
    positions={}
    def answer(ctx,case,ids,forced):
        k=case["name"]
        q=scorer["score"](ids,case,forced)
        s=controls[k]
        lengths=[len(x) for x in q["emitted"]]
        if (s["exact"] is not q["exact"] or s["correct"]!=q["fields"] or s["visible"] is not bool(lengths)
                or s["malformed_runs"]!=sum(x!=6 for x in lengths) or s["stopped"] is not (q["stop_id"] is not None)
                or s["foreign_anywhere"] or s["foreign_visible"]):
            raise ValueError("changed safety score")
        shape=(q["correct_positions"],sum(q["raw_positions"].values()),q["count"],lengths)
        if positions.setdefault(k,shape)!=shape:
            raise ValueError("different literal positions")
        return s
    rows=[read(k) for k in keys]
    if any(e["visible_ns"] is not None and e["visible_ns"]>e["last_ns"] for x in rows for e in x["events"]):
        raise ValueError("late visibility requires primary replay")
    c["D"]["inputs"]=lambda ctx,length:cases
    c["S"]["answer"]=answer
    replay=c["analyze"](({"classic":classic},None),p,pin,rows)
    if c["encode"](replay)!=c["encode"](r):
        raise ValueError("changed safety replay")
    return positions


def queue_safety(name,s,r):
    d=runpy.run_path(str(HERE.parent/"ProjectCombinedCheck/design.py"))
    n,rows=r["n"],r["runs"]
    jobs=d["commands"](n,"safety")
    if (r["profile"]!="safety" or r["complete"] is not True or len(rows)!=len(jobs)
            or r["verified"]!=len(jobs) or s["summary"]!=d["summarize"](rows,"safety")
            or {k:v for k,v in s.items() if k not in ("positions","occupancy")}!=B["derived"]("combined",r)):
        raise ValueError("changed safety summary")
    reason,exact=Counter(),Counter()
    cap=d["CAP"][n]
    reuses=matches=caches=0
    for row,cmd in zip(rows,jobs):
        mode=d["mode"](cmd)
        names=cmd[6:]
        if (row["trigger"]!=mode["trigger"] or row["switches"]!="".join(cmd[3:5])
                or row["loaded"] is not (len(names)==3) or set(row["tasks"])!=set(names)):
            raise ValueError("changed safety order")
        reason[mode["sharing"]]+=1
        for j,k in enumerate(names):
            a=row["tasks"][k]
            expected=cap if j==1 and mode["sharing"]=="shared" else 0
            if a["reused"]!=expected:
                raise ValueError("unauthorized reuse")
            if row["loaded"]:
                reuses+=int(expected>0)
                matches+=a["emitted"]
                caches+=1
                exact[j]+=int(a["score"]["exact"])
    if s["matches"]!=matches or s["caches"]!=caches:
        raise ValueError("changed safety counts")
    original,literal,total,widths=s["positions"]["edit_before"]
    shape=", ".join(map(str,widths))
    b=s["summary"]
    count=b["request_sets"]
    obs="All observation checks passed." if b["observations_complete"] else "Observation checks failed."
    return (f'<div class="panel"><div class="line"><strong class="value">{LENGTH[r["n"]]} history isolation</strong>'
            f'<span class="meta">{r["verified"]-count} controls · {count} loaded groups · {link(name)}</span></div>'
            f'<p>Agent B reused {cap:,} authorized rows in {reuses} groups. Reuse was zero for a different project '
            f'({reason["project"]}), changed width ({reason["width"]}) and an edit inside the prefix ({reason["edited"]}). '
            f'Sharing was disabled in {reason["disabled"]} more. Every private chat started fresh.</p>'
            f'<p>{b["cancelled_retried"]} cancellations after four tokens preserved the original histories. '
            f'Each retry repeated those tokens and passed the revocation checks. {b["deferrals"]} groups deferred '
            f'the second reader until memory was available. Peak sampled usage was {b["peak_gib"]:.3f} GiB, '
            f'with {b["missed_polls"]} missed polls and {b["swapouts"]} swapouts. {obs}</p>'
            f'<p class="caption">{s["matches"]:,} loaded predictions and {s["caches"]} active states matched their '
            f'controls. Exact answers were A {exact[0]}/{count}, B {exact[1]}/{count} and chat {exact[2]}/{count}. '
            f'The edited document returned fields of {shape} digits, just as it did alone. The original score '
            f'was {original}/{total}. Counting each field in its literal position yields {literal}/{total}, a diagnostic only. '
            'These repeated controls include forced continuations. Cancellation fragments carry no extra credit. '
            'This checks isolation and recovery. There is no p95 or fresh-document speed claim.</p></div>')


def queues(bank):
    out = ['<p>Two agents start together. A short private request arrives 250 ms later. Sharing lets the second '
           'agent skip an authorized public prefix. Priority lets the reader pause and serve chat. '
           'The clock starts after model loading. The pilot uses one scenario per document length. '
           'The larger screen varies chat length, arrival time and permission to share.</p>']
    for name,(kind,s,r) in bank.items():
        if kind=="combined" and r["profile"]=="screen" and r["complete"] and "correct_work" in s:
            out.append(queue_screen(name,s,r))
        if kind=="combined" and r["profile"]=="safety":
            out.append(queue_safety(name,s,r))
        if kind=="unrelated-repeat":
            out.append(unrelated_repeat(name,r))
    for name,(kind,s,r) in bank.items():
        if kind!="combined" or r["profile"]!="smoke":
            continue
        m = s["matches"]
        cell, = s["cells"].values()
        n = r["n"]
        out.append(f'<div class="panel"><div class="line"><strong class="value">{LENGTH[n]} project</strong>'
                   f'<span class="meta">{n:,} input tokens · {link(name)}</span></div>')
        out.append(explain_mode(cell))
        out.append(f'<p class="caption">Across the full pilot, {m["predictions"]:,} loaded predictions and '
                   f'{m["active_caches"]:,} active cache states matched independent controls. '
                   'The pilot includes forced continuations, cancellation and natural stopping.</p></div>')
    for name,(kind,s,r) in bank.items():
        if kind!="combined" or r["profile"]!="screen" or "correct_work" not in s:
            continue
        n = LENGTH[r["n"]]
        for key,cell in s["cells"].items():
            title = n+' · '+queue_title(key)
            if not cell["completion_guard"]:
                title += " · Completion limit exceeded"
            if not cell["priority_reduces_wait"]:
                title += " · Chat wait check failed"
            out.append('<details><summary>'+title+'</summary>'+explain_mode(cell,True)+link(name)+'</details>')
    for name,(kind,s,r) in bank.items():
        if kind=="combined" and "correct_work" in s:
            out.append(correct_work(s["correct_work"])+link(name,"Inspect the complete queue records"))
    for name,(kind,_,r) in bank.items():
        if kind=="receiver-drain":
            out.append(receiver_panel(name,r,bank))
        if kind=="paired-pilot":
            readback=runpy.run_path(str(B["SRC"]/"ProjectPairedPilot/panel.py"))
            out.append(readback["render"](name,r,link,table))
    return section("queue","01  /  Busy project","How long does chat wait?","".join(out))


def private_view(name,kind,s):
    labels=["Sample","MLX","RSS","Footprint"]
    metrics=("sampled_peak_bytes","peak_mlx_bytes","lifetime_rss_bytes","lifetime_footprint_bytes")
    outcome="Review" if s["advance"] else "Hold"
    if kind=="prompt-polling":
        rows=[]
        for pair in s["pairs"]:
            saved=pair["saved"]
            rows.append([str(pair["deadline_ms"]),"Yes" if pair["new_claim"] else "No",
                         *[f'{saved[k]/1e6:+.2f}' for k in ("queue_ns","submit_ns","intended_ns","private_ns")]])
        summary=table(["Target ms","Earlier pickup","Queue","Since submit","Since target","Service"],
                      rows,"Milliseconds saved with four checks per layer. A negative value is a slower response.")
        progress=s["progress_totals_ns_fine_four"]
        detail=", ".join(label+f' {100*(progress[k][1]/progress[k][0]-1):+.2f}%'
                        for label,k in (("A","first_ns"),("B","hit_ns"),("finish","finish_ns")))
        deltas=[["Busy",*[f'{s["change_bytes"][k]:+,}' for k in metrics]]]
        summary+=f'<p>{s["scheduled_wins"]} of 8 arrivals improved from the deadline. '
        summary+=f'{s["new_opportunity_wins"]} used an extra check and won on both clocks. Background times changed by '
        summary+=detail+'. The limit was 3% longer for each.</p>'
        title="More chances to interrupt a prompt"
    else:
        rows=[]
        deltas=[]
        for mode,label in (("alone","Idle"),("deadline","Busy")):
            x,y=[s["by_arm"][a][mode] for a in ("full","tail32")]
            for arm,g in (("Full",x),("Last 32",y)):
                v=g["means_ms"]
                rows.append([label,arm,str(g["projected_rows"]),f'{g["nominal_logits_bytes"]/2**20:.2f}',
                             wait(v["private"]),wait(v["submit"]),wait(v["intended"]),wait(g["mean_check_ms"])])
            deltas.append([label,*[f'{y["max_bytes"][k]-x["max_bytes"][k]:+,}' for k in metrics]])
        summary=table(["Load","Projection","Rows","Output MiB","Service","Since submit","Since target","Verification"],
                      rows,"Four matched blocks. Output size is arithmetic. Service includes the final vector check.")
        summary+='<p>All 151,936 BF16 words in the selected row were checked against a full projection before delivery. '
        summary+=('Agent A still missed its 32K question. ' if s["known_agent_a_miss"] else '')
        summary+='The two agents kept the full projection.</p>'
        title="Project only the last 32 rows for private chat"
    return ('<details><summary>'+LENGTH[s["n"]]+' · '+title+' · '+outcome+'</summary>'+summary+
            table(["Load",*labels],deltas,
                  "Change in observed maxima in bytes. One byte more holds the candidate. Counters overlap.")+
            f'<p>{s["all_correct"]} of {s["matched_active_states"]} answers correct. '
            f'{s["matched_active_states"]} states matched. {s["peak_gib"]:.2f} GiB peak sample. '
            'These screens cannot qualify p95 latency or a release. '+link(name)+'</p></details>')


def launch_budget():
    checks=runpy.run_path(str(HERE.parent/"ProjectColdAdmission/replay.py"))["review"]()
    profiles=checks["profiles"]
    if (checks["authorized"] or checks["live_qualified"] or checks["disposition"]!="NotBounded"
        or checks["selected"] is not None or len(profiles)!=4 or sum(r["timed_jobs"] for r in profiles)!=16
        or sum(r["samples"] for r in profiles)!=401):
        raise ValueError("cold admission scope")
    rows=[]
    for r in profiles:
        rows.append([LENGTH[r["n"]],"Original" if r["build"]=="ref" else "Current",
                     f'{r["allocated_bytes"]/2**20:,.1f}',f'{r["kv_required_bytes"]/2**20:,.1f}',
                     f'{r["process_comparison_floor"]/2**30:.3f}',
                     f'{r["process_margin_at_most"]/2**20:+,.1f}',
                     f'{r["example_host_margin_12gib_with_1gib_other"]/2**20:+,.1f}',
                     str(r["correct_answers"])+" / "+str(r["timed_jobs"])])
    return ('<details><summary>How much room is left for a new chat?</summary>'+
            table(["Length","Path","Cache MiB","With chat MiB","Observed GiB","Process room ≤ MiB",
                   "Example room MiB","Correct"],rows,
                  "16 fresh processes, 401 samples. Process room uses the strict 12 GiB cutoff. The example "
                  "shares 12 GiB across a whole host and includes 1 GiB of other use plus 112.5 MiB for chat.")+
            '<p>The current 32K path fits the cache budget. In the example, its observed memory alone leaves '
            'too little room for both commitments. Positive margins can shrink because opening the model and '
            'temporary buffers may peak between samples. No route earns automatic admission from this check. '
            'The example is a planning scenario. '+link("ac-02")+'</p></details>')


def chunk_memory(name,r):
    B["chunk_check"](r,r["pin"],r["evidence"],bool(r["failure"]))
    rows=[]
    for p in r["pairs"]:
        d=p["variant_minus_control"]
        change=lambda k:f'{d[k]/2**20:+.2f}'
        reason=", ".join(escape(s.replace("_"," ")) for s in p["holds"]) or "Pass"
        rows.append([escape(p["archive"].split("-")[0].title()),str((0,9,161)[p["cadence"]]),
                     change("sampled_peak_bytes"),change("lifetime_rss"),change("reported_footprint_peak"),
                     f'{p["ttft_tax_percent"]:+.2f}%',reason])
    arm=r["first_passing_cadence"]
    if r["failure"]:
        label="Stopped at the first failed check"
        failure=escape(str(r["failure"].get("phase",r["failure"].get("issues"))).replace("_"," "))
        label+=" · "+failure
    elif arm:
        label=f'{(0,9,161)[arm]} waits pass both controls'
    else:
        label="Neither schedule passed both controls"
    return ('<details><summary>32K · waiting for GPU work before freeing memory · '+label+'</summary>'+
            f'<p>{r["verified"]} of eight processes verified. The first-token clock includes all waits. '
            'The original questions scored 0/8 and 4/8. Matching those scores does not repair the errors.</p>'+
            (table(["Question","Waits","Peak MiB","RSS MiB","Footprint MiB","First token","Check"],rows,
                   "Each change is relative to the matched tight-cache control. Negative means lower. "
                   "Both questions must save at least 64 MiB in peak samples with no increase in any of "
                   "four process and task watermarks. First-token latency may increase by at most 3%.") if rows else "")+
            '<p>The change applies only to a single request. Each pair must match all 64 predictions, '
            'prompt bytes and final active state. This observation grants no memory. '+link(name)+'</p></details>')


def fresh_memory(name,kind,r):
    total=B["fresh_memory_check"](kind,r,r["pin"],r["evidence"],not r["complete"])
    cause=r["failure"]
    status=("Stopped at request "+str(total["verified"]+1)+". "+
            escape(cause.get("phase") or ", ".join(cause["issues"])).replace("_"," ")+". " if cause else "")
    note=(status+f'{total["verified"]} of 8 verified streams, {total["predictions"]} matching predictions and '
          f'{total["pairs"]} checked pairs. Original answer errors remain in the field counts. '
          'These checks grant no timing or dispatch credit. '+link(name))
    rows=[]
    if kind=="tight-cache":
        for i,p in enumerate(r["pairs"]):
            doc,_,n,_=p["archive"].split("-")
            delta=p["tight_minus_stock_observed"]
            rows.append([LENGTH[int(n)],doc.title(),"Tight" if p["first_tight"] else "Stock",
                         f'{p["stock_with_chat"]/2**20:,.1f}',f'{p["tight_with_chat"]/2**20:,.1f}',
                         *[f'{delta[k]/2**20:+,.2f}' for k in ("sampled_peak_bytes","lifetime_rss",
                                                           "reported_footprint_peak")],
                         str(r["rows"][2*i]["correct_positions"])+" / 8"])
        measured=(table(["Length","Document","First","Stock MiB","Tight MiB","Sample Δ","RSS Δ",
                         "Footprint Δ","Fields"],rows,
                        "Capacity includes the chat reserve. Deltas are tight minus stock in MiB. Negative is lower.")
                  if rows else "")
        return ('<details><summary>Can a single request reserve 45 MiB less?</summary>'+measured+
                '<p>Dropping 1,024 unused rows saves 45 MiB of logical capacity for a single 64-ID response. '
                'Actual process usage is measured separately. A follow-up with 512 more prompt IDs could trigger '
                'a copy and leave 22.5 MiB more capacity allocated than stock.</p><p>'+note+'</p></details>')
    for row in r["rows"]:
        doc,arm,n,_=row["job"].split("-")
        m=row["memory"]
        rows.append([LENGTH[int(n)],doc.title(),arm.title(),
                     f'{m["peak_process_observation_bytes"]/2**30:.3f}',
                     f'{m["sampled_peak"]/2**30:.3f}',f'{m["wait4_peak_rss"]/2**30:.3f}',
                     f'{m["max_mlx_high_or_active_bytes"]/2**30:.3f}',f'{m["max_metal_counter_bytes"]/2**30:.3f}',
                     str(row["correct_positions"])+" / 8"])
    measured=(table(["Length","Document","Path","Process","Sample","Peak RSS","MLX","Metal","Fields"],
                   rows,"Memory in GiB. Process is the maximum of its observations. The counters overlap.")
              if rows else "")
    if r["complete"]:
        costs=[]
        for i,p in enumerate(r["matched_pairs"]):
            delta=p["current_minus_original_bytes"]
            a,b=[x["memory"]["phase_counters"]["prepared"] for x in r["rows"][i*2:i*2+2]]
            if p["first"]=="current":
                a,b=b,a
            costs.append([LENGTH[p["n"]],p["document"].title(),p["first"].title(),
                          f'{delta["peak_process_observation_bytes"]/2**20:+.2f}',
                          f'{delta["max_mlx_high_or_active_bytes"]/2**20:+.2f}',
                          f'{(b["cached"]-a["cached"])/2**20:+.2f}',
                          f'{p["allocated_bytes"]/2**20:,.1f}'])
        measured+=table(["Length","Document","First run","Δ process","Δ MLX high or active",
                         "Δ MLX cache after preparation","KV per reader"],costs,
                        "MiB. Each difference is current minus original. The cache reading is a snapshot. "
                        "The peaks can occur at different times. Do not add these columns.")
    return ('<details><summary>Which memory peaks can we observe during a fresh launch?</summary>'+measured+
            '<p>Fourteen checkpoints span model opening, prompt processing, generation and cleanup. '
            'Overlapping counters and mapped files prevent a guaranteed bound on temporary memory. '
            'Adding their maxima would count some memory more than once.</p><p>'+note+'</p></details>')


def allocations():
    inspect=runpy.run_path(str(HERE.parent/"ProjectAdmissionReview/review.py"))["review"]
    rows=[]
    for n in (8192,32704):
        reviewed=inspect(n)
        for entry in reviewed["loaded"]:
            if entry["forced"] or entry["trigger"]!="read-250":
                continue
            refused=entry["refusal"]
            label=LABEL[str(int(entry["sharing"]))+str(int(entry["priority"]))]
            rows.append([LENGTH[n],label,"B + chat" if refused else "A + B + chat",
                         f'{entry["active_unique_mib"]:,.1f}',f'{entry["capacity_at_audit_mib"]:,.1f}',
                         f'{entry["max_admitted_with_reserve_mib"]:,.1f}',
                         f'{refused["required_mib"]:,.1f}' if refused else "—",
                         str(entry["chat_samples"])])
    third=reviewed["third_agent_plan_only"]
    return (launch_budget()+'<details><summary>Which agents kept their histories?</summary>'+
            table(["Length","Policy","Retained","Active MiB","Capacity MiB","Reserved peak MiB",
                   "Refused MiB","Chat samples"],rows,
                  "Pilot with private chat at 250 ms. Active counts shared rows once. Capacity includes "
                  "padding. Reserved peak adds space for a new chat when admitting background work. "
                  "Refused is the requirement of a deferred request. Samples count observations inside chat.")+
            '<p>At 8K both policies retained the same sessions. Sharing saved 270 MiB. At 32K the '
            'independent reader had to release A before admitting B under the 2,560 MiB cache budget. '
            'The rejected attempt produced no output. Only sharing kept both histories. Neither release '
            'window contained a memory sample.</p>'
            f'<p>A third matching 32K agent would require {third["matching_add_mib"]:,.1f} MiB for the '
            f'combined reservation. An unrelated agent would require {third["unmatched_add_mib"]:,.1f} MiB '
            'and must wait. These are estimates for a future host. The reader has two background slots. '
            '<a href="README.md">Review memory accounting</a>.</p></details>')


def ordering():
    folder=HERE.parent/"ProjectCompatibleOrder"
    plan=checked(folder/"order.json","09e25403a81b2d01c409f865c4934120f57cdc3993269a853332923586edeceb")
    native=checked(folder/"verify.json","01939c708abd346c218f67457309f98a44e18febfc75acbe1119af8d03afc8e5")
    if (plan["corpus"]!=native["corpus"] or native["policy"]!="blocked" or
            native["release_qualified"] or plan["release_qualified"]):
        raise ValueError("Inconsistent scheduling study")
    rows=[]
    for layout,observed in zip(plan["layouts"],native["layouts"],strict=True):
        if any(layout[key]!=observed[key] for key in ("base","layout")):
            raise ValueError("Mismatched request groups")
        before=layout["original"]["fifo"]
        after=layout["original"]["blocked"]
        label="notes" if layout["layout"]=="with_notes" else "ticket"
        deferred=lambda r:r["denied_then_private"]
        if [deferred(before),deferred(after)]!=[len(observed["recorded_"+k+"_retry_ids"]) for k in ("fifo","blocked")]:
            raise ValueError("Different private retries")
        rows.append([LENGTH[layout["base"]]+" "+label,
                     f'{before["hits"]} → {after["hits"]}',
                     f'{deferred(before)} → {deferred(after)}',
                     f'{after["saved_ids"]:,}',
                     f'{after["admitted_peak_with_reserve_bytes"]/2**20:,.1f}',
                     f'{observed["orders_with_new_retry"]}/32'])
    return ('<details><summary>Would changing the request order let more agents share?</summary>'+
            table(["Layout","Hits","Deferrals","Input IDs avoided","Reserved MiB","Orders shifting a retry"],rows,
                  "Offline projection. Eight pairs of independent tasks per layout, in arrival order and "
                  "then with reordering only on a denied second request. Every private retry is charged.")+
            f'<p>The C++ budget checks matched all {native["matched_pairs"]:,} pairs in '
            f'{native["matched_orders"]} simulated orders. The last column counts rotations and reversals '
            'where at least one request would now have to wait for a release. For example, ticket 14 '
            'became a new retry in the recorded 32K ticket order despite three fewer deferrals overall. '
            'The calculation assumes an explicit release while keeping chat. It measures neither elapsed '
            'time nor process memory. <a href="README.md">Review the constraints</a>.</p></details>')


def mixed_issue(name,r):
    if r["promotion"] or r["eligible_for_release"] or not r["synthetic_only"]:
        raise ValueError("Invalid matrix scope")
    title='<h3>Using two Metal matrix APIs together</h3>'
    counts=sum(x["words"] for x in r["checks"])
    detail=f'Checked {counts:,} positions in FP32 and again after BF16 conversion. '
    bad=[x for x in r["checks"] if x["first_bad_k"]]
    if bad:
        a,=bad
        if r["timing_commands_including_warmups"]:
            raise ValueError("Timing after a mismatch")
        detail+=(f'The first different accumulation ended at K={a["first_bad_k"]:,}. '
                 f'That panel differed in {a["bad32"]:,} FP32 and {a["bad16"]:,} BF16 words. '
                 'No speed measurements were started. ')
    elif r["complete"]:
        detail+='All six comparisons agreed. The timings cover repeated inputs in a synthetic loop. '
    else:
        detail+='Stopped during '+escape(r["failure"].replace("_"," "))+'. '
    body=title+'<p>'+detail+'No model, cache or release result. '+link(name)+'</p>'
    if r["complete"]:
        rows=[]
        for x in r["timing_results"]:
            rates=x["methods"]
            rows.append([f'K={x["k"]:,}']+[f'{rates[a]["median_gpu_ns"]/1e6:.3f} ms'
                         for a in ("nax_nax","nax_classic","classic_classic")])
        body+=table(["Input width","NAX only","Mixed","SIMD only"],rows,
                    "GPU medians over six orders. Concurrent encoding does not prove independent execution.")
    return body


def fragment_result(name,r):
    if r["eligible_for_release"] or not r["synthetic"]:
        raise ValueError("Invalid history fragment scope")
    title='<h3>Reading previous attention blocks in a different order in memory</h3>'
    if not r["exact"]:
        return title+'<p>Output check failed. No speed credit. '+link(name)+'</p>'
    def timing(label,row):
        return [label, f'{row["resident_x2_ns"]/2e6:.2f} ms', f'{row["fragments_x2_ns"]/2e6:.2f} ms',
                delta(row["saved_pct"])]
    rows=[timing("All pairs",r["long_totals"])]
    for key,label in (("resident_first","Standard first"),("fragments_first","Reordered first")):
        rows.append(timing(label,r["long_by_order"][key]))
    verdict="Eligible for a separate first-read test" if r["advance_to_first_reads"] else "Hold"
    return (title+f'<p><strong>{verdict}.</strong> All 18 shapes matched. The inverse layout check '
            f'covered {r["inverse_words"]:,} BF16 key and value words. '+link(name)+'</p>'+
            table(["Dispatch order","Standard","Reordered","Time change"],rows,
                  "Sum of medians for 15 long shapes, including conversion and synchronization. "
                  "The three shorter shapes also check fallback. Only 10% less time overall and "
                  "a win in both orders qualify for a separate trial. These synthetic measurements "
                  "do not estimate time to a first answer."))


def contiguous_backend(name,r):
    stages=[("repack_verified","Reorder verified"),("layout_bound","Buffers bound"),
            ("encoded","Encoded"),("submitted","Submitted"),("command_completed","Output checked")]
    counts=[[label,str(sum(row[key] for row in r["rows"]))] for key,label in stages]
    exact=sum(row["status"]=="exact" for row in r["rows"])
    untouched=sum(row["status"]=="not_run" for row in r["rows"])
    counts+=[["Exact FP32 and BF16",str(exact)],["Never started",str(untouched)]]
    detail=""
    for row in r["rows"]:
        if row["status"]=="numerical_failure":
            detail=(f' The first failed shape disagreed on {row["bad32"]:,} FP32 and {row["bad16"]:,} BF16 '
                    f'words out of {row["words"]:,} in each format.')
    reason="All original numerical checks passed" if r["complete"] else escape(r["failure"].replace("_"," ").capitalize())
    return ('<h3>Contiguous affine matrix diagnostic</h3><p>'+reason+'.'+detail+
            ' Packing the same codes and parameters into a second arrangement costs 47.8125 MiB per matrix. '
            'Duplicating all 39 layers of feed-forward weights would add 5.46 GiB. '+link(name)+'</p>'+
            table(["Step","Shapes"],counts,
                  "Eight synthetic shapes were planned. The attempt stops on its first failure. "
                  "No inference timing or task result is inferred from the layout check."))


def half_result(name,r):
    B["half_check"](r,r["pin"],r["evidence_sha256"])
    heading='<h3>Can half precision keep every matrix update exact?</h3>'
    count=f'{len(r["audits"])} of 30 checks ran across {r["checked_trace_words"]:,} positions per format. '
    if not r["complete"]:
        data=escape(r["failure"].replace("_"," "))
        if r["failure"] in ("arithmetic_rejected","route_rejected"):
            a=r["audits"][-1]
            pos=f' at K={a["first_bad_k"]:,}' if a["first_bad_k"] else ""
            data=(f'{escape(a["shape"])} on {escape(a["fixture"])}{pos} had {a["bad32"]:,} FP32 and '
                  f'{a["bad16"]:,} BF16 differences and {a["bad_route"]:,} routing errors')
        return (heading+'<p>'+count+'The trial stopped. '+data+'. '
                f'It issued {r["timing_commands_including_warmups"]} timing commands including warm-ups. '
                'No rate qualifies. '+link(name)+'</p>')
    scenarios=r["sensitivity"]
    rows=[]
    for n,label in (("8192","8K"),("32704","32K")):
        z=scenarios[n]
        for mode,title in (("hot","Preconverted"),("charged","Including conversion")):
            a,b=z[mode]["weighted_tops"]
            verdict="Pass" if z[mode]["threshold_pass"] else "Hold"
            rows.append([label,title,f"{a:.2f}",f"{b:.2f}",verdict])
    eligible=all(s["eligible_for_weight_test"] for s in scenarios.values())
    verdict="A separate test with real weights is warranted." if eligible else "Keep the original matrix path."
    return (heading+'<p>'+count+verdict+' '+link(name)+'</p>'+
            table(["Work mix","Operand cost","BF16 TOP/s","Candidate TOP/s","Gate"],rows,
                  "These are synthetic GPU rates weighted by useful arithmetic. Each class needs six of eight wins "
                  "and positive medians in both orders. Both scenarios must reach 40 TOP/s. "
                  "No model quality or first-token speed is measured here."))


def affine_backend(bank):
    out=[]
    for name,(kind,s,r) in bank.items():
        if kind=="mixed-issue":
            out.append(mixed_issue(name,r))
        if kind=="half-exact":
            out.append(half_result(name,r))
        if kind=="history-fragments":
            out.append(fragment_result(name,r))
        if kind=="contiguous":
            out.append(contiguous_backend(name,r))
        if kind!="affine":
            continue
        tested=[x for x in r["rows"] if x["status"]!="not_run"]
        exact=sum(x["status"]=="exact" for x in tested)
        out.append('<h3>Apple affine matrix backend</h3>')
        if r["failure"]=="stopped_at_mps_layout":
            x=tested[-1]
            out.append(f'<p>Stopped before the candidate multiplication at {x["m"]:,} × {x["k"]:,} × {x["n"]:,}. '
                       'The Metal control completed five numerical checks. The requested transposed views '
                       'did not pass setup. No candidate output or speed was measured for this shape.</p>')
        elif r["failure"]:
            out.append('<p>Stopped at '+escape(r["failure"].replace("_"," "))+'.</p>')
        out.append(f'<p>{exact} of {len(r["rows"])} shapes completed exactly. '
                   f'{len(r["rows"])-len(tested)} shapes were never reached. '
                   'This synthetic screen gives no model latency or quality result. '+link(name)+'</p>')
    return "".join(out)


def probes(bank):
    labels = {"device":"Whole-K device tensors","lookup":"Packed coefficient lookup","overlap":"Two GPU streams",
              "producers":"Dedicated weight unpacking","word-decode":"Packed word masks"}
    vals = []
    for name,(kind,s,r) in bank.items():
        if kind not in labels:
            continue
        values = []
        for n in ("8192","32704"):
            entry = s["lengths"][n]
            arm = "block" if kind=="device" else "all"
            gain = entry["saved_pct"] if kind=="overlap" else entry["stats"][arm].get("saved_pct")
            values.append(delta(gain) if gain is not None else "Ineligible")
        advance = s["advance"] if kind=="overlap" else s["advance_primary"]
        exact = s["exact"] if kind=="overlap" else s["primary_exact"]
        verdict = "Next test" if advance else "Reject"
        if kind in ("producers","word-decode"):
            exact=s["all_exact"]
            if advance:
                verdict="Test "+", ".join(LENGTH[n] for n in s["advance_lengths"])
        vals.append([link(name,labels[kind]),*values,"Yes" if exact else "No",verdict])
    return table(["Registered experiment","8K time","32K time","Exact","Decision"],vals,
                 "Change versus the packed control. Negative values mean less time. The stream test times "
                 "adjacent attention and feed-forward work. The remaining tests time feed-forward blocks.")


def launch_rehearsal():
    x=checked(HERE.parent/"ProjectAdaptiveLaunch/results.json",
              "73c979606b612419a41f6a79c3f25d66c841fc83360461cc60a3aaa5223e5c03")
    if x["launch_live"] is not False or sum(x["counts"].values())!=x["stub_launches"] or x["stub_launches"]!=x["timed_slots"]:
        raise ValueError("unexpected launch authority")
    a=x["counts"]
    return ('<details><summary>Which reader would the M5 choose?</summary>'
            f'<p>In a CPU rehearsal, {x["stub_launches"]} stand-in commands exercised the real selection check. '
            f'The original reader accounted for {a["ref"]} controls, the 8K path for {a["m5extended"]} and '
            f'the 32K path for {a["m5attnl"]}. The review matched {x["archived_prediction_ids"]:,} archived '
            f'predictions and kept {x["separate_archived_dictionary_audits"]} separate dictionary state checks.</p>'
            '<p>Keep the ordinary reader. The command loads the model after launch. It cannot yet establish '
            'the required resident session, separate memory reservations or a state check on the same timed '
            'request. No measured gain or permission to switch readers follows from these fixtures.</p></details>')


def census(name,r):
    B["activation_check"](r,r["pin"],r["evidence"],not r["complete"])
    rows=[]
    for item in r["rows"]:
        b=item["upper_pct"]
        rows.append([LENGTH[item["n"]],str(item["rows"]),f'{item["correct_positions"]} / 8',
                     f'{b["64"]:.3f}%',f'{b["256"]:.3f}%',
                     "Below 3%" if item["below_three_pct"] else "Needs full row check"])
    decision=('The probe stopped during '+escape(r["failure"]["phase"])+'. No paired conclusion.'
              if r["failure"] else 'Both lengths fall below the 3% screen. Retire this shortcut.'
              if r["retire_both"] else 'A larger bound still requires exact comparison of every word.')
    return ('<h3>Can repeated rows remove whole matrix tiles?</h3>'+
            (table(["Input","Sites","Fields","64 rows","256 rows","Screen"],rows,
                   "Best modeled savings at two packing widths. Checking and copying are assumed free.")
             if rows else "")+
            '<p>'+decision+' Eight sampled words can rule out identical rows. Matching samples cannot '
            'authorize reuse. The probe synchronizes each site, so it earns no speed credit. '
            +link(name,"Review counts and controls")+'</p>')


def matrix_parity(name,r):
    answers={"interrupted":"Process stopped","oracle_failure":"Exact control failed",
             "arithmetic_mismatch":"Accumulator mismatch","identical_fixture_words":"All fixture words matched"}
    if (r["disposition"] not in answers or r["release"] or r["reader_eligible"] or
        r["dispatch"] or r["timing_eligible"] or r["model_loaded"]):
        raise ValueError("parity scope")
    verdict=answers[r["disposition"]]
    rows=r["checked"]
    detail=[]
    out=[f'<details><summary>M5 Pro · CPU SME and Metal · {verdict}</summary>',
         f'<p>Compared {r["compared"]} of 10 synthetic cases. Checked {r["words_per_arm"]:,} FP32 words per arm after successive 16-term updates. The case order is fixed. Each case stops the series at the first failed check.</p>']
    for row in rows:
        note="Exact reference" if row["exact_control"] else "CPU against Metal"
        failure=row["first"]
        reason="Matched"
        if failure is not None:
            reason=(f'First differing K={failure["k"]} at row {failure["row"]}, column {failure["column"]}. '
                    f'{failure["words_different"]} of 512 words differed at this update. '+
                    ", ".join(f'{escape(t)} {escape(b)}' for t,b in failure["bits"].items()))
        detail.append([escape(row["name"]),note,str(row["panels"]),str(row["failed_panels"]),reason])
    if detail:
        out.append(table(["Case","Check","Updates","Failed","FP32 words · zero-based coordinates"],detail))
    problem=r["failure"]
    if problem:
        out.append(f'<p>The {escape(problem["arm"])} process stopped during {escape(problem["name"])} ({escape(problem["problem"])}, code {problem["code"]}). No arithmetic conclusion for that case.</p>')
    if not r["observed_on_ac"]:
        out.append("<p>Power or swap requirements failed.</p>")
    out.append("<p>Keep the standard path. No checkpoint, throughput, first-token, accuracy or release result. "+link(name)+"</p></details>")
    return "".join(out)


def pointwise(name,r):
    if r["eligible_for_release"] or r["eligible_for_dispatch"] or not r["synthetic"]:
        raise ValueError("pointwise scope")
    head='<h3>Can a 1×1 convolution replace a projection?</h3>'
    if not r["complete"]:
        reason=escape(r["terminal"].replace("_"," "))
        return (head+f'<p>Stopped after {r["dispatches"]} of 50 calls. Reason · {reason}. '
                'No speed comparison. '+link(name)+'</p>')
    rows=[]
    for key,label in (("pooled","Combined"),("AB","Matrix first"),("BA","Convolution first")):
        trial=r["orders"][key]
        a,b=trial["weighted_tops"]
        rows.append([label,f'{a:.3f}',f'{b:.3f}',delta(trial["weighted_gpu_cut_pct"])])
    verdict=("Eligible for a separate real-weight test." if r["consider_real_packed_screen"] else
             "Hold. The operator missed the speed or consistency threshold.")
    return (head+table(["Order","Matrix TOP/s","Convolution TOP/s","GPU time"],rows,
                "Synthetic repeated BF16 operands with 5,120 and 17,408 inner terms.")+
            f'<p>{verdict} The check covered {r["checked_words"]:,} FP32 words. '
            'No document, model or first-token time was measured. '+link(name)+'</p>')


def matrix_plan(name,r):
    if r["ttft_measured"] or r["eligible_for_release"] or r["reader_test_authorized"]:
        raise ValueError("K64 test cannot promote a reader")
    title='<h3>K64 matrix tile compared with four K16 steps</h3>'
    if not r["complete"]:
        return (title+'<p>Stopped before a full operator result. Arithmetic prefix check · '+
                escape(r["prefix"])+'. No timings or projected savings. '+link(name)+'</p>')
    rows=[]
    for n in ("8192","32704"):
        d=r["lengths"][n]
        m=d["measured_bundles"]
        cost=d["conditional_sensitivity"]["exclusive"]
        rows.append([LENGTH[int(n)],wait(m["control_ns"]/1e6),wait(m["candidate_ns"]/1e6),
                     delta(m["saved_pct"]),f'{m["wins"]} / 6',
                     delta(m["ab_saved_pct"]),delta(m["ba_saved_pct"]),
                     f'{cost["delta_saved_s"]:+.3f} s','Review' if d["screen_pass"] else 'Hold'])
    return (title+table(["Size","K16","K64","Time change","Wins","K16 first","K64 first","Modeled saving","Screen"],rows,
                  "Weighted time for seven projections on real weights with synthetic inputs. A positive time change "
                  "means a longer wait. Modeled savings assume the same ratio "
                  "on the exclusive projection share of the earlier AC control.")+
            '<p>The prefix comparisons checked 24,576 words at each precision. Neither the inferred seconds '
            'nor a successful operator check establish a new first-token result. '+link(name)+'</p>')


def turn_window(name,r):
    if r["release_eligible"] or r["original_gate_pass"]:
        raise ValueError("cannot change the original follow-up result")
    title='<h3>16K follow-up with one initial prediction in flight</h3>'
    if not r["complete"]:
        failure = r["failure"]
        if (failure["index"]!=r["verified"] or len(r["attempts"])!=r["verified"] or
            r["expected"]!=15 or not 0<=r["verified"]<15 or
            set(r).intersection(("service_signal","timed_mean_ms","api_wins","pairs"))):
            raise ValueError("inconsistent follow-up stop")
        detail = ""
        if "sample_count" in failure:
            status = "unavailable" if failure["exit"] is None else str(failure["exit"])
            detail = (f'{failure["sample_count"]} samples, observed peak {failure["peak"]/2**30:.3f} GiB, '
                      f'exit status {status}. ')
        return (title+f'<p>Stopped after {r["verified"]} of 15 verified processes. '
                f'Process {failure["index"]+1} · {escape(failure["phase"])}. '+detail+
                'No timing credit. Keep the original first-text miss. '+link(name)+'</p>')
    rows=[]
    for key,label,misses in zip(("stock","one_initial"),("Stock","One initial"),
                              r["visible_misses_by_arm"],strict=True):
        q=r["timed_mean_ms"][key]
        rows.append([label,*[wait(q[k]) for k in ("visible","stop","post_stop","api","child")],str(misses)])
    return (title+table(["Window","Visible","Stop","After stop","API return","Whole child","Late text"],rows,
                  "Mean clocks over six timed pairs. The child also pays for the first turn and post-return checks. "
                  "The other clocks begin on the follow-up or at its stop. Late text exceeds 300 ms.")+
            f'<p>The API returned sooner in {r["api_wins"]} of 6 pairs. '
            f'The service check {"passed" if r["service_signal"] else "failed"}. '
            'All 30 stops and post-return state checks passed. Keep the original visibility failure. '
            'Post-stop savings cannot establish faster generation. '+link(name)+'</p>')


def mixed_operands(name,r):
    B["operands_check"](r,r["registration"],r["evidence_sha256"])
    rows=[]
    for n in ("8192","32704"):
        x=r["lengths"][n]
        m=x["all_roles"]
        rows.append([LENGTH[int(n)],wait(m["control_ns"]/1e6),wait(m["candidate_ns"]/1e6),
                     delta(m["saved_pct"]),f'{m["wins"]} / 6',
                     delta(m["ab_saved_pct"]),delta(m["ba_saved_pct"]),
                     "Review" if x["screen_pass"] else "Hold"])
    return ('<details><summary>Can one larger matrix call replace two smaller calls?</summary>'+
            table(["Length","Original","Larger call","Time change","Wins","Original first","Larger first","Result"],
                  rows,"Seven projections with real weights and synthetic activations. Each order is scored separately.")+
            '<p>The new path presents the weight tile directly from threadgroup memory. The ordered partial sums '
            'matched on 16,384 synthetic FP32 words, then on 84 FP32 and 1,200 BF16 output checks. '
            'Fewer calls in source need not imply fewer GPU instructions. A full request is required to measure '
            'the first token. '+link(name)+'</p></details>')


def staggered_attention(name,r,kind="staggered-attention"):
    B["stagger_check"](r,r["pin"],r["evidence_sha256"],not r["complete"],kind)
    scheduled=kind=="slab-schedule"
    method="scheduled" if scheduled else "staggered"
    head='<details><summary>Can alternating the softmax work shorten 32K attention?</summary>'
    if scheduled:
        head='<details><summary>Can direct reads of visible history shorten 32K attention?</summary>'
    if not r["complete"]:
        g=r["progress"]
        return (head+f'<p>Stopped after {g["shapes"]} of 18 shapes and '
                f'{g["completed_timed_samples"]} of 288 timed calls. No timing comparison. '
                +link(name,"Inspect the failed checks")+'</p></details>')
    rows=[]
    for title,q in (("All pairs",r["long_totals"]),("Original first",r["long_by_order"]["resident_first"]),
                    (method.capitalize()+" first",r["long_by_order"][method+"_first"])):
        rows.append([title,wait(q["resident_x2_ns"]/2e6),wait(q[method+"_x2_ns"]/2e6),delta(q["saved_pct"])])
    decision=("Eligible only for a whole-request trial." if r["advance_to_first_reads"] else
              "Hold. Peak allocation growth increased on at least one shape." if r["extra_growth_shapes"] else
              "Hold. The timing gate failed.")
    return (head+table(["32K shapes","Original",method.capitalize(),"Time change"],rows,
                       "Sum of 15 medians including conversion. The three 8K shapes check fallback.")+
            '<p>'+decision+' The test requires at least 10% less time overall, a win in both orders and '
            f'no extra observed MLX allocation growth. The synthetic audit compared {r["progress"]["fp32_words"]:,} FP32 words '
            'in sampled blocks and 188,426,240 BF16 attention outputs per pass. It measures neither '
            'hardware overlap nor time to first token. '+link(name)+'</p></details>')


def paired_panels(name,r):
    B["panel_attention_check"](r,r["registration"],r["evidence_sha256"])
    head='<details><summary>Can two query panels share attention reads?</summary>'
    if not r["exact"] or not r["mlx_active_below_cap"]:
        return (head+'<p>Hold. A numerical or allocation check failed. Timing credit is withheld. '+
                link(name)+'</p></details>')
    rows=[]
    for label,x in (("All pairs",r["long_totals"]),("Original first",r["long_by_order"]["resident_first"]),
                    ("Paired first",r["long_by_order"]["paired_first"])):
        rows.append([label,wait(x["resident_x2_ns"]/2e6),wait(x["paired_x2_ns"]/2e6),delta(x["saved_pct"])])
    next_step=("Eligible for a fresh-read test." if r["advance_to_first_reads"] else "Hold the paired schedule.")
    return (head+table(["32K shapes","Original","Paired","Time change"],rows,
                       "Sum of medians across 15 shapes including conversion. The three 8K shapes check fallback.")+
            '<p>'+next_step+' The candidate uses one key or value fragment for two panels of queries. It reduces '
            'logical reads but keeps more values in registers. The test compared 188,426,240 attention words per pass. '
            'It measures synthetic operations. Physical memory traffic, register occupancy and time to first token '
            'remain unmeasured. '+link(name)+'</p></details>')


def rolling(name,r):
    B["rolling_check"](r,r["registration"],r["evidence_sha256"])
    rows=[]
    for count in ("8192","32704"):
        item=r["lengths"][count]
        m=item["all_roles"]
        rows.append([LENGTH[int(count)],wait(m["control_ns"]/1e6),wait(m["candidate_ns"]/1e6),
                     delta(m["saved_pct"]),f'{m["wins"]} / 6',delta(m["ab_saved_pct"]),delta(m["ba_saved_pct"]),
                     "Review" if item["screen_pass"] else "Hold"])
    return ('<details><summary>When should the kernel fetch the next block of activations?</summary>'+
            table(["Length","Original","Rolling","Time change","Wins","Original first","Rolling first","Result"],
                  rows,"Seven projections with real weights and synthetic activations at three layers. "
                  "The times weight each measured shape by its chunk count.")+
            '<p>Each new load follows the last use of the previous 16-channel section. '
            'All 84 FP32 and 1,200 BF16 checks matched. The gate requires a decrease of at least 3.72% '
            'at 8K and 4.99% at 32K with wins in both orders, consistent shapes and no extra allocation growth. '
            'Only a later comparison on full requests can measure first-token latency. '+
            link(name,"Inspect each order and its memory checks")+'</p></details>')


def tiles(name,r):
    B["tile_check"](r,r["registration"],r["evidence_sha256"])
    rows=[]
    for length in ("8192","32704"):
        data=r["lengths"][length]
        primary=data["all_roles"]
        audit=r["allocation_review"][length]
        if audit["observations"]!=120 or audit["needs_review"]!=bool(audit["below_nominal"]):
            raise ValueError("incomplete tile memory review")
        verdict="Storage review" if data["resident_screen_pass"] else "Hold"
        if audit["needs_review"]:
            verdict="Review memory"
        rows.append([LENGTH[int(length)],delta(primary["saved_pct"]),
                     f'{primary["wins"]} / 6',delta(primary["ab_saved_pct"]),
                     delta(primary["ba_saved_pct"]),wait(data["one_pass_ns"]/1e6),
                     wait(data["cpu_inverse_ns"]/1e6),
                     str(len(audit["below_nominal"]))+" / 120",verdict])
    return ('<h3>Do adjacent compressed weights and scales help?</h3>'+
            table(["Length","All projections","Wins","Original first","Tile first","Reorder","CPU verify","Small deltas","Next"],rows,
                  "Seven synchronized projections at three layers, each with full and tail rows. "
                  "Negative times mean less wait. The two conversion columns cover 39 layers and are outside the paired times.")+
            '<p>All 84 FP32 products and 1,200 BF16 outputs passed. A second resident layout costs 6.75 GiB. '
            'Small deltas count MLX growth readings below the size of the returned BF16 buffers. '
            'A net allocation change can include releases, so review these readings separately. '
            'These isolated operations cannot qualify a reader or establish a first-token gain. '+
            link(name,"Inspect identity, conversion costs and memory checks")+'</p>')


def resident_cost(times):
    study=checked(HERE.parent/"ProjectAttentionBudget/report.json",
                  "4fc8fa1ac651faafb2c5abbcde1ee3626e71e80530241186263f2a80a2401b27")
    if abs(times["mean_current_s"]-study["ac_current_s"])>1e-8:
        raise ValueError("different AC control for attention estimate")
    cases=study["transferred_scenarios"]
    rows=[]
    for key in ("inclusive","exclusive"):
        cost=cases[key]
        rows.append([key.title(),f'{cost["resident_s"]:.2f} s',
                     f'{cost["goals"]["30"]["required_multiplier"]:.2f}×',
                     f'{cost["at_hot_helper_rate_s"]:.2f} s',
                     f'{cost["deleting_resident_floor_s"]:.2f} s'])
    return ('<details><summary>Could faster attention alone reach the goal?</summary>'+
            table(["32K estimate","Resident attention","Rate needed for 30%","At measured helper rates",
                   "If this step took zero time"],rows,
                  "Only later chunks that attend to earlier tokens are varied. Inclusive counts all their "
                  "command time. Exclusive removes overlap with other commands.")+
            f'<p>An earlier trace recorded {study["resident_calls"]} resident calls, including softmax. '
            'The helper estimate assumes the matrix work runs as fast as isolated operations and '
            'charges nothing for softmax. Even deleting this attention step leaves more than the '
            f'{times["targets"]["60"]["target_s"]:.2f} s goal. These are scenarios based on prior traces.</p></details>')


def arithmetic_cost(times):
    study=checked(HERE.parent/"ProjectArithmeticRates/report.json",
                  "5ed046ab119e0e156fa9cb7f508f1a8eaa93a96c5b47bad2a828762d2eb8f146")
    rows=[]
    for n in ("8192","32704"):
        x=study["lengths"][n]
        if any(abs(x["ac_means_s"][arm]-times[n][f"mean_{arm}_s"])>1e-8 for arm in ("original","current")):
            raise ValueError("different AC controls for arithmetic estimate")
        goal=x["targets"]["30"]
        rows.append([LENGTH[int(n)],f'{goal["target_s"]:.3f} s',f'{x["single_fastest_s"]:.3f} s',
                     f'{x["cumulative_s"]:.3f} s',f'{goal["excess_s"]*1000:,.2f} ms',
                     f'{x["targets"]["60"]["excess_s"]:.3f} s'])
    return ('<details><summary>Would the best measured matrix rates be enough?</summary>'+
            table(["Length","30% goal","One rate","Four rates","Over 30% goal","Over 60% goal"],rows,
                  "Estimated arithmetic time with every other cost set to zero. One rate uses the fastest "
                  "median for every operation. Four rates use the best median measured for each class.")+
            '<p>At 8K, a single rate would make the 30% goal look attainable by just '
            f'{-1000*study["lengths"]["8192"]["targets"]["30"]["single_fastest_excess_s"]:.2f} ms. '
            'Pricing each projection type and each attention product separately reverses that result. '
            'The calculation assumes serial work and uses small repeated input panels from different runs. '
            'It gives no end-to-end timing or hardware limit. The next backend must show its own rate on '
            'each real operation, then preserve the answers and active history in the full reader.</p></details>')


def correct_latency(detail):
    if detail["natural_stop_clocks"] or detail["full_visible_answer_clocks"]:
        raise ValueError("AC-02 lacks individual completion timestamps")
    rows=[]
    for size in ("8192","32704"):
        for arm in ("original","current"):
            entry=detail["lengths"][size][arm]
            counts=[entry[k] for k in ("correct","wrong","truncated")]
            if sum(counts)!=entry["requests"] or entry["requests"]!=len(entry["records"]):
                raise ValueError("not all fresh requests are scored")
            bounds=entry["mean_correct_stop_bounds_s"]
            interval=f'{bounds[0]:.3f}–{bounds[1]:.3f} s' if bounds else "No success"
            rate=median(r["forced_decode_tps"] for r in entry["records"])
            rows.append([LENGTH[int(size)]+" "+arm,*(str(n) for n in counts),
                         f'{entry["mean_first_text_s"]:.3f} s',f'{entry["mean_forced64_s"]:.3f} s',
                         f'{rate:.2f}',interval])
    return ('<h3>How long did a correct answer take?</h3>'+
            table(["Route","Correct","Wrong at stop","Truncated","First text","Forced ID 64",
                   "Forced tok/s","Correct stop bounds"],rows,
                  "Four requests per row. Each document ran twice. Times are means. "
                  "Generation speed is the median over 63 forced intervals per request.")+
            '<p>Only the 8K dictionary was answered correctly. These runs recorded first text '
            'and forced output but missed the clock at the natural stop. The ranges bound the '
            'mean stop time for the two successful replies per 8K arm. They overlap. No correct '
            '32K answer was available to time. An earlier first token alone cannot establish '
            'a faster correct answer.</p>')


def device_selection():
    """Historical route checks. Trials with different precision have different controls."""
    path=HERE.parent/"ProjectDeviceDecision/report.json"
    report=checked(path,"9d6774a0a7890eeb0fc263b68a2d208f1b554d848f12fd8684533817d0c53b96")
    lines=[]
    for row,limit in zip(report["profiles"],report["resources_example"],strict=True):
        profile=row["ticket"]
        if (limit["action"]!="existing_policy" or limit["grant"] or limit["launch"] or
            limit["live_winner"] is not None or row["timed_active_proof_pairs"] or
            row["strict"]+row["wrong"]+row["truncated"]!=row["paired_requests"] or
            limit["protected_kv_bytes"]!=row["minimum"]["kv_with_chat_bytes"]):
            raise ValueError("route quality or admission scope changed")
        lines.append([f'{LENGTH[profile["n"]]} · K{profile["k_group"]}',f'{row["original_s"]:.3f}',
                      f'{row["current_s"]:.3f}',str(row["strict"]),str(row["wrong"]),str(row["truncated"]),
                      f'{limit["protected_kv_bytes"]/2**20:,.2f}',f'{limit["observed_host_gap_bytes"]/2**20:,.2f}'])
    return ('<details><summary>Can the engine select these faster paths automatically?</summary>'
            '<p>Keep the current policy. All three alternatives were faster on four measured requests each. '
            'Every comparison reproduced at least one wrong or incomplete answer. Cache checks ran separately '
            'from the timed requests.</p>'+
            table(["Reader","Control s","Trial s","Correct","Wrong","Capped","KV MiB","Shortfall MiB"],lines,
                  "Read across each row. G64 uses two documents twice. K32 uses four seen questions. "
                  "Each comparison uses its own control. The scores apply to both paths in that row.")+
            '<p>The memory example protects a 2,560-row private chat and assumes 960 MiB of other commitments '
            'and 64 MiB of chat scratch on a 12 GiB budget. A zero shortfall cannot guarantee fit. '
            'Using project cache dimensions for the K32 command would omit 47.5 MiB. '
            'Review the '+link("ac-02","original measurements")+' and the '
            +link("fast-k32-02","separate K32 observations")+'.</p></details>')


def fresh(bank):
    out = ['<p>These comparisons start from prepared token IDs and an empty history. The first generated ID ends '
           'the timer. The goal is 60% less time than the original route at each length.</p>']
    found = False
    for name,(kind,s,r) in bank.items():
        if kind!="ac":
            continue
        found = True
        speeds=[]
        for n,v in sorted(s["timings"].items(),key=lambda entry:int(entry[0])):
            case=s["scenario"]["lengths"][n]
            order=case["observed_saving_by_order_pct"]
            for pct in ("30","60"):
                goal=case["estimates"][pct]
                def band(key):
                    lo,hi=sorted(goal[key]["required_multiplier"])
                    return f'{lo:.3f}–{hi:.3f}×'
                speeds.append([LENGTH[int(n)],pct+"%",f'{goal["goal_s"]:.3f} s',f'{goal["gap_s"]:.3f} s',
                               f'{goal["further_current_cut_pct"]:.1f}%',band("projections"),band("combined")])
            original,current = v["mean_original_s"],v["mean_current_s"]
            required = v["targets"]["60"]["target_s"]
            lo,hi = v["leave_one_pair_out_range_pct"]
            out.append(bars(LENGTH[int(n)]+" first token", [("Original",original),("Current",current),
                     ("60% goal",required)],lambda t:f"{t:.3f} s",1))
            out.append(f'<p>Mean wait changed by {delta(v["ratio_of_means_saved_pct"])}. '
                       f'Omitting one pair at a time gives {lo:.1f}% to {hi:.1f}% less wait. '
                       f'The current reader won {case["paired_wins"]} of 4 pairs. Wait fell by '
                       f'{order["original_first"]:.1f}% with the original first and '
                       f'{order["current_first"]:.1f}% in reverse order. Peak samples were '
                       f'{v["peak_gib"]["original"]:.2f} GiB and {v["peak_gib"]["current"]:.2f} GiB respectively. '
                       f'The two documents scored {v["correct_fields"]} of {v["total_fields_per_panel"]} '
                       f'fields. {link(name)}</p>')
        if "correct_latency" in s:
            out.append(correct_latency(s["correct_latency"]))
        out.append('<details><summary>Which work has to get faster?</summary>'+
                   table(["Length","Goal","Target","Still to save","Cut remaining wait","Projections only",
                          "Projections + attention"],speeds,
                         "Required speed multipliers hold every other stage constant. They use the range "
                         "of measured command shares from a separate instrumented run. These estimates "
                         "do not measure a new kernel or forecast a hardware limit.")+
                   f'<p>All {r["timed_predictions"]:,} timed predictions and {r["cache_audits"]} '
                   'separate active-history audits matched. The same incorrect answers still count '
                   'as errors. Two of the eight long prompts in the key precision study match these questions.</p></details>')
        out.append(resident_cost(s["timings"]["32704"]))
        out.append(arithmetic_cost(s["timings"]))
        out.append(launch_rehearsal())
        if {"ac-02","fast-k32-01","fast-k32-02"}<=bank.keys():
            out.append(device_selection())
        out.append('<p class="caption">Each mean covers four observations from two documents, tested in both orders. '
                   'The omission range shows sensitivity to one pair. It is not a confidence interval.</p>')
    if not found:
        out.append('<p>Matched first-read controls are still pending. No speedup is assigned to an incomplete panel.</p>')
    out.append('<h3>Which kernel changes helped?</h3><p>These isolated tests use checkpoint weights or synthetic inputs. '
               'Only complete, fresh prompts can establish an end-to-end speed gain.</p>'+probes(bank))
    out.append(affine_backend(bank))
    for name,(kind,_,r) in bank.items():
        if kind=="locality":
            out.append(tiles(name,r))
        if kind=="rolling":
            out.append(rolling(name,r))
        if kind=="mixed-operands":
            out.append(mixed_operands(name,r))
        if kind=="matrix-plan":
            out.append(matrix_plan(name,r))
        if kind=="matrix-parity":
            out.append(matrix_parity(name,r))
        if kind=="pointwise":
            out.append(pointwise(name,r))
        if kind=="turn-window":
            out.append(turn_window(name,r))
        if kind in ("staggered-attention","slab-schedule"):
            out.append(staggered_attention(name,r,kind))
        if kind=="paired-panels":
            out.append(paired_panels(name,r))
        if kind=="activation-counts":
            out.append(census(name,r))
        if kind=="natural-state":
            out.append(natural_state(name,r))
        if kind=="k32-completion":
            api=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))
            out.append(api["render"](name,r,table,link))
        if kind=="timed-state":
            out.append(timed_state(name,r))
    out.append('<details><summary>Why reject a shortcut that uses seven products instead of eight?</summary>'
               '<p>Two legal BF16 inputs gave the same seven rounded intermediate products, even though '
               'the original matrix multiplication returned zero for one input and 2⁻²⁵ for the other. '
               'Recombining only those seven values cannot recover both answers. The arithmetic check '
               'stopped this design before device testing. It earns no speed credit. See the '
               'ProjectNextProjection proof in the research checkout for the exact inputs.</p></details>')
    out.append(packed(bank))
    return section("fresh","02  /  New documents","How close are we to 60% less wait?","".join(out))


def shared_keys_check(name,r):
    if r["timing_eligible"] or r["release_qualified"] or r["complete"]!=r["contract_verified"]:
        raise ValueError("invalid shared K32 claim")
    title='<h3>Can K32 preserve accuracy while agents share the 32K project?</h3>'
    if not r["complete"]:
        stop=r["failures"][0]
        return (title+f'<p>Hold at process {stop["index"]+1}. '+escape(stop["reason"])+'. '
                'No qualifying timing or shared-state result. '+link(name)+'</p>')
    peak=max(x["sampled_peak_bytes"] for x in r["runs"])/2**30
    return (title+'<p>Six independent controls and eight loaded processes passed. All 24 loaded replies '
            'and active histories matched their K32 controls. Four cancelled callbacks passed a separate check. '
            'Both agent questions were correct. The 160-token private prompt used live BF16 attention.</p>'
            +table(["Measured check","Result"],[
                ["Completed predictions",f'{r["predictions"]:,} IDs across 30 turns'],
                ["Loaded predictions",f'{r["matched_predictions"]:,} matched'],
                ["Shared cache with both agents and chat","1,686.25 MiB"],
                ["Maximum admission with reserve","1,805 MiB"],
                ["Peak process sample",f'{peak:.2f} GiB']])
            +'<p>Two known questions on one project. A never received a prefix produced by B here. '
             'This check cannot establish speed or release readiness. '+link(name)+'</p>')


def transfer_check(name,r):
    B["transfer_check"](r,r["pin"],r["stamp"],not r["complete"],r["parent"])
    title='<h3>Cancelling private chat between 32K agents</h3>'
    if not r["complete"]:
        f=r["failures"][0]
        return (title+f'<p>Hold at process {f["index"]+1}. '+escape(f["reason"])+'. '
                'The three cases must pass together. '+link(name)+'</p>')
    rows=[]
    for label,run in zip(("No cancellation","Before B","After four IDs"),r["runs"],strict=True):
        rows.append([label,"Yes" if run["transferred"] else "No",str(run["chat_ids"]),
                     "Yes" if run["committed"] else "No",f'{run["retained"]/2**20:,.1f} MiB',
                     f'{run["sampled_peak_bytes"]/2**30:.2f} GiB'])
    return (title+table(["Cancel","Transferred","Chat IDs","Published","Retained","Peak sample"],
                        rows,"Three independent processes. Retained counts the logical cache allocation "
                        "at the end of B. The final column samples the process.")+
            '<p>All 147 agent IDs and seven committed cache states matched. Chat delivered seven '
            'IDs on success and four before cancellation. Both cancellations left the chat slot empty. '
            'A still failed its original question in every process. The synchronized arrivals test '
            'logical isolation only. Speed and physical erasure remain unverified. '+link(name)+'</p>')


def packed_project(name,r):
    c=r["comparison"]
    if (r["timing_eligible"] or r["release_qualified"] or r["complete"]!=c["evaluated"] or
        r["complete"]!=r["contract_verified"] or r["complete"]==bool(r["failures"])):
        raise ValueError("invalid packed project scope")
    title='<h3>Can packed projections help both agents at 32K?</h3>'
    if not r["complete"]:
        f=r["failures"][0]
        return title+f'<p>Hold at process {f["index"]+1}. '+escape(f["reason"])+'. '+link(name)+'</p>'
    if (r["total_delivered_ids"],r["matched_predictions"],r["matched_active_caches"])!=(394,252,12):
        raise ValueError("missing shared packed controls")
    rows=[]
    for k,label in (("fresh_ttft_ns","Fresh agents · first ID"),
                    ("fresh_correct_stop_ns","Fresh agents · correct stop"),
                    ("loaded_service_ns","Both directions · last response"),
                    ("loaded_correct_stop_ns","Both directions · last correct stop")):
        x=c["totals"][k]
        rows.append([label,f'{x["stock"]/1e9:.3f}',f'{x["packed"]/1e9:.3f}',f'{x["delta"]/1e9:+.3f}'])
    verdict="Eligible for a larger comparison" if c["followup_warranted"] else "Hold"
    reasons=" · ".join(escape(x) for x in c["misses"])
    return (title+table(["Paired sum","Stock s","Packed s","Added s"],rows,
                        "One seen project. The last response includes cancellation and retry. "
                        "The fresh pair has zero reuse. The two service directions share public history.")+
            '<p>'+verdict+'. '+reasons+' Both paths use K32. All 252 loaded predictions and 12 active states '
            'matched. Sixteen cancelled IDs get no answer credit. No formal speed or release credit. '+link(name)+'</p>')


def receiver_check(name,r,late=False):
    if (r["timing_eligible"] or r["release_qualified"] or
        not r["complete"]==r["contract_verified"]==r["receiver_a_verified"]):
        raise ValueError("invalid receiver claim")
    title=('<h3>Does cancellation preserve private state after the answers diverge?</h3>'
           if late else '<h3>What if agent B reads the project first?</h3>')
    if not r["complete"]:
        stop=r["failures"][0]
        return (title+f'<p>Hold at process {stop["index"]+1}. '+escape(stop["reason"])+'. '
                'Both directions must pass. '+link(name)+'</p>')
    if (r["matched_predictions"],r["matched_active_caches"],r["total_delivered_ids"])!=(126,6,235 if late else 197):
        raise ValueError("incomplete receiver controls")
    if late:
        B["receiver_check"](r,r["pin"],r["stamp"],False,{**r["parent"],"proof":r["ordinal_proof"]},late=True)
    rows=[]
    for run in r["runs"][3:]:
        rows.append([escape(run["producer"][-1].upper()),escape(run["receiver"][-1].upper()),
                     f'{run["prefix_rows"]:,}',str(run["completed_ids"]),str(run["cancelled_prefix_ids"]),
                     f'{run["sampled_peak_bytes"]/2**30:.2f} GiB'])
    detail=("Callback 22 was the first private digit that differed. The next callback depended on that digit. "
            "The receiver then cancelled and retried. This demonstrates logical separation. Neither the "
            "cancelled cache contents nor physical erasure were observed." if late else
            "The second agent cancelled after four callbacks and retried. Chat stayed private.")
    return (title+table(["Read first","Reused","Public rows","Completed IDs","Cancelled IDs","Peak sample"],
                        rows,detail)
            +'<p>All six loaded answers and caches matched three independent K32 controls on this seen '
             '32K project. The test covers logical isolation and both read orders. '+link(name)+'</p>')


def distinct_check(name,r):
    if r["timing_eligible"] or r["release_qualified"]:
        raise ValueError("Unsupported private-chat claim")
    title='<h3>Two different private tickets with the same cache length</h3>'
    if not r["complete"]:
        f=r["failures"][0]
        return title+'<p>Hold after '+escape(f["profile"])+'. '+escape(", ".join(f["reasons"]))+'. '+link(name)+'</p>'
    labels={"fresh-t0":"First ticket alone","fresh-t1":"Second ticket alone","layer":"Reading",
            "decode":"Generating","cancel-chat":"Cancelled chat","cancel-agent":"Cancelled agent"}
    if ([a["profile"] for a in r["cases"]]!=list(labels) or
        sum(a["matched_ids"] for a in r["cases"])!=r["matched_ids"] or r["failures"]):
        raise ValueError("Incomplete private-chat controls")
    rows=[]
    for a in r["cases"]:
        peak,mlx,n=a["process"]["sampled_peak_bytes"],a["peak_mlx_bytes"],a["process"]["samples"]
        if any(type(number) is not int or number<=0 for number in (peak,mlx,n)):
            raise ValueError("Missing private-chat peak data")
        rows.append([labels[a["profile"]],str(a["matched_ids"]),str(a["cancelled"]),
                     {"chat_t0":"First","chat_t1":"Second"}[a["final_private"]],
                     str(n),f'{peak/2**30:.3f} GiB',f'{mlx/2**30:.3f} GiB'])
    return (title+f'<p>{r["matched_ids"]} predictions matched, including the two cancelled prefixes. '
            'Both prompts have 128 tokens. Six different digits precede 119 identical tokens. '
            'The private cache holds 134 active rows after either completed answer. '+link(name)+'</p>'+
            table(["Case","Matched IDs","Cancellations","Final ticket","Samples","Process sample","MLX peak"],rows,
                  "Fresh controls had to pass before any interruption. Paused work and both private slots "
                  "reserve 427.5 MiB during the interruption. Process samples can miss short allocations. "
                  "MLX tracks its own allocator. Neither measure bounds total physical memory. "
                  "Matching active digests cannot demonstrate erasure. These six checks do not qualify "
                  "latency or deployment."))


def background_check(name,s):
    m=s["process"]
    title="Verified for one session" if s["contract_verified"] else "Hold for incomplete sampling or memory"
    rows=[]
    for label,amount in zip(("Agent A","Agent B","Private chat","Replace chat","Read A again"),
                             s["allocation_by_turn"],strict=True):
        rows.append([label,f'{amount/2**20:.1f} MiB'])
    rows.insert(4,["Release both agents",f'{s["retained_chat_bytes"]/2**20:.1f} MiB'])
    return ('<h3>Private chat after release · 8K</h3><p><strong>'+title+'.</strong> '
            f'All {s["matched_ids"]} predictions across {s["exact_turns"]} turns matched. '
            f'{s["slot_checks"]} slot checks included expected absences. '
            'The owner refused one request. A stale ticket and a replay were also denied. '
            'The private chat survived. Its presence blocked the empty-reader path. '
            f'A rebuilt the shared history from {s["fresh_seed_reused"]} reused rows. {link(name)}</p>'+
            table(["Action","Reserved history after action"],rows,
                  "An identical chat replacement still invalidates a prior ticket. These are reservations. "
                  "A reduction in the reservation does not measure pages returned to macOS.")+
            f'<p>Peak process sample {m["sampled_peak_bytes"]/2**30:.2f} GiB across {m["samples"]} polls '
            f'with {m["missed_polls"]} missed. Longest gap {s["max_poll_gap_s"]:.3f} s. '
            'The controlled denials and cache audits preclude timing or release credit.</p>')


def retained_checks(bank):
    labels={"layer":"First layer","decode":"After ID 8","cancel-chat":"Cancel chat after ID 4",
            "cancel-agent":"Cancel agent after chat"}
    rows=[]
    observed=set()
    for name,(kind,s,r) in bank.items():
        if kind!="retained":
            continue
        m=s["process"]
        observed.add(s["profile"])
        rows.append([link(name,labels[s["profile"]]),str(s["matched_ids"]),
                     "New" if s["child_commit"] else "Previous",
                     "Both" if s["parent_commit"] else "Neither",
                     f'{s["held"]["final"]/2**20:.1f} MiB',f'{m["sampled_peak_bytes"]/2**30:.2f} GiB',
                     "Pass" if s["contract_verified"] else "Hold"])
    if not rows:
        return ""
    return ('<h3>Interrupting a new read with chat still open · 8K</h3>'+
            table(["Interruption","IDs matched","Chat kept","Agents saved","Reserved at end","Peak sample","Check"],rows,
                  f'{len(observed)} of 4 distinct cases recorded. Each starts a separate process. '
                  'The first chat was forced to 64 IDs. Its replacement stops naturally or is cancelled. ')+
            '<p>Each case checks all three slots five times. A paused agent still holds 382.5 MiB. '
            'The previous chat and its replacement raise the temporary reservation to 427.5 MiB. '
            'Matching a cancelled prefix gives no credit for completing that job. '
            'These controlled interruptions measure correctness only.</p>')


def safety(bank):
    out = ['<p>A private sender can cancel a pending turn, revoke access or interrupt a decoder. Only completed '
           'and authorized turns may replace earlier history. The reader still uses one GPU lane.</p>']
    rows = []
    for name,(kind,s,r) in bank.items():
        if kind not in HANDOFF:
            continue
        m = r["process"]
        rows.append([link(name,HANDOFF[kind]),str(r["secondary"]["attempted_jobs"]),f'{r["matched_ids"]:,}',
                     str(r["exact_commits"]),str(r["nonpublications"]),f'{m["sampled_peak_bytes"]/2**30:.2f} GiB'])
    out.append(table(["Chat pickup","Attempts","IDs matched","Saved","Discarded","Peak sample"],rows))
    for name,(kind,s,r) in bank.items():
        if kind=="background":
            out.append(background_check(name,s))
        if kind=="dynamic":
            data = [[e["phase"].replace("_"," "),str(e["arrival"]),str(e["delivered_before_chat"]),
                     str(e["delivered_after_chat"]),"Yes" if e["native_resumed"] else "No",
                     escape(e["agent"])+" / "+escape(e["chat"])] for e in r["phases"]]
            out.append('<p><strong>Five real continuations.</strong> When a request arrived after token 4, '
                       'one outstanding prediction could still be in flight. The engine delivered token 5, '
                       'drained the GPU queue and served chat. A successful continuation began with token 6. '
                       'A stop or cancellation prevented a restart.</p>')
            out.append('<details><summary>Inspect all eleven interruption cases</summary>'+
                       table(["Case","Arrival ID","Before chat","After chat","Resumed","Agent / chat"],data,
                             "Arrival ID 0 means the prompt was ready. The host synchronizes the sender for this test. "
                             "Use these rows to verify ordering, not latency.")+'</details>')
    out.append(retained_checks(bank))
    out.extend(shared_keys_check(name,r) for name,(kind,_,r) in bank.items() if kind=="shared-k32")
    out.extend(receiver_check(name,r) for name,(kind,_,r) in bank.items() if kind=="receiver")
    out.extend(receiver_check(name,r,True) for name,(kind,_,r) in bank.items() if kind=="late-receiver")
    out.extend(packed_project(name,r) for name,(kind,_,r) in bank.items() if kind=="shared-packed")
    out.extend(transfer_check(name,r) for name,(kind,_,r) in bank.items() if kind=="transfer-cancel")
    out.extend(distinct_check(name,r) for name,(kind,_,r) in bank.items() if kind=="distinct-chat")
    faults=[]
    for name,(kind,s,r) in bank.items():
        if kind=="sender-device":
            faults.append([link(name,LENGTH[s["n"]]),"Pass" if s["contract_verified"] else "Hold",
                           str(s["matched_agent_ids"]),str(s["matched_agent_states"]),
                           str(s["served_chats"]),str(s["cancelled_chats"]),str(s["failed_chats"]),
                           f'{s["sampled_peak_bytes"]/2**30:.2f} GiB',str(s["known_32k_a_errors"])])
    if faults:
        out.append('<h3>Can both agents finish when a private chat fails?</h3>'+
                   table(["Context","Contract","Agent IDs","States","Served","Cancelled","Failed","Peak sample",
                          "Known A errors"],
                         faults,"Three independently launched processes per length. Two interrupted chats stop after four "
                         "deliveries. Neither may publish private state. A deliberate pause for the fault "
                         "disqualifies the timings.")+
                   '<p>Each process runs both agents and a private chat. The contract checks that A resumes '
                   'and B can finish. Known A errors count repeated incorrect 32K responses. '
                   'They still count as task failures, even when all reference IDs match.</p>')
    out.append(transition(bank))
    return section("safety","03  /  Cancellation and resume","Can the decoder give up its turn safely?","".join(out))


def sensitivity(record):
    if not record:
        return ""
    rows=[]
    for label,group in (("All pairs",record["overall"]),("Stock first",record["by_first"]["stock"]),
                        ("Resident first",record["by_first"]["resident"])):
        rows.append([label,str(group["pairs"]),delta(group["a_pct"]),delta(group["b_pct"]),
                     delta(group["half_scale_pct"]),delta(group["scaled_pct"])])
    return ('<h3>How much of the 32K gain came from the reader?</h3>'
            '<p>The unchanged first agent also ran faster in all six resident trials. '
            'To test sensitivity to machine speed, multiply the second agent’s resident time by the '
            'ratio of the first agent’s stock and resident times within each pair. '
            'Half adjustment uses the square root of that ratio.</p>'+
            table(["Order","Pairs","A unchanged","B observed","B half adjustment","B full adjustment"],rows,
                  "Time changes relative to stock. A minus sign means a shorter wait.")+
            f'<p>Assuming a proportional effect leaves {record["overall"]["scaled_pct"]:.3f}% less wait '
            'on average. This assumption is unverified and the adjusted result changes sign by order. '
            'The screen earned a new comparison. The speedup attributable to the kernel remains unknown.</p>')


def packed_intervals(s):
    trial=s["interval_review"]
    data=trial["all_clean"]
    means=data["mean_ms"]
    pairs=trial["clean_pairs"]
    if (len(pairs)!=data["pairs"] or len(pairs)!=6 or len(trial["interrupt_pairs"])!=2 or
        trial["n"]!=s["n"] or trial["advance"] is not s["advance"] or
        abs(data["first_saved_pct"]-s["fresh"]["saved_pct"])>1e-8 or
        any(p["gap_swap_pages"]<0 for p in pairs)):
        raise ValueError("projection pair mismatch")
    clocks=[("Start to first poll","start_to_poll1"),("Within chunks","within_chunks"),
            ("Between chunks","between_chunks"),("Final poll to prediction","last_poll_to_prediction"),
            ("Prediction to callback","handoff")]
    for arm in ("stock","packed"):
        if abs(sum(means[k][arm] for _,k in clocks)-means["first"][arm])>1e-5:
            raise ValueError("missing projection interval")
    rows=[[label,wait(means[k]["stock"]),wait(means[k]["packed"]),
           f'{means[k]["saved"]:+,.2f} ms'] for label,k in clocks]
    pages=sum(p["gap_swap_pages"] for p in pairs)
    omitted=trial["omit_pair_min_max_pct"]
    return (table(["Interval","Original","Packed","Time saved"],rows,
                  "Six uninterrupted reads per arm. Polls include synchronization and other work. "
                  "A positive saving means the packed path spent less time in that interval.")+
            '<p>Including process startup changes the measured wait by '+
            delta(data["process_to_first_saved_pct"])+'. Omitting one pair at a time leaves savings of '
            f'{omitted[0]:+.2f}% to {omitted[1]:+.2f}%. The largest gap within a pair was '
            f'{max(p["gap_s"] for p in pairs):,.1f} s. The system swap-out counter advanced by '
            f'{pages:,} pages between launches in these pairs. The change cannot be attributed to either arm. '
            'The original inequalities still use every registered pair.</p>')


def packed(bank):
    out = []
    for name,(kind,s,r) in bank.items():
        if kind=="prefix-rejection":
            score=s["scores"]["agent_b"]
            out.append('<h3>Shared attention follow-up stopped</h3>'
                       f'<p>The first unshared B control returned {sum(score["correct"].values())} of '
                       f'{len(score["correct"])} fields in the right positions. It added the word '
                       '“ACTIVE” and a blank line, failing the required output format. No timing pair '
                       'or word comparison ran. The initial shared-attention result remains uncertain. '
                       +link(name,"Inspect the rejected control")+'</p>')
            continue
        if kind=="prefix-check":
            b,adj=s["screen"]["b"],s["scaled"]
            choice="Advance to further study" if s["advance"] else "Hold"
            rows=[["Measured",delta(b["saved_pct"]),f'{b["wins"]} / 6',
                   "Passed" if s["screen"]["advance"] else "Held"],
                  ["Scaled by A",delta(adj["saved_pct"]),f'{adj["wins"]} / 6',
                   "Passed" if adj["passes"] else "Held"]]
            details=[["Private input "+str(j+1),delta(adj["raw_by_suffix"][str(j)]),
                      delta(adj["by_suffix"][str(j)])] for j in range(3)]
            out.append('<details><summary>32K · three new private prompts · '+choice+'</summary>'+
                       table(["B first token","Time change","Wins","Decision"],rows,
                             "Each prompt uses the same 30,660 authorized project rows. B’s measured wait "
                             f'changed from {wait(b["original_ms"])} to {wait(b["resident_ms"])}. '
                             "Scaling assumes A and B track host speed proportionally.")+
                       table(["Input","Measured","Scaled by A"],details,
                             "Two pairs per private input in opposite orders. Both decisions must pass.")+
                       f'<p>A retained the known retrieval error. All {s["controls"]} private controls '
                       f'answered correctly. Across {s["audits"]} audits {s["matched_words"]:,} words '
                       f'matched. The {s["timed"]} timing runs had within-pair gaps of '
                       f'{min(s["pair_gaps_s"]):.1f}–{max(s["pair_gaps_s"]):.1f} s. '
                       f'The maximum sample reached {s["peak_gib"]:.3f} GiB. {link(name)}</p></details>')
            continue
        if kind=="prefix":
            if s["profile"]=="audit":
                out.append(f'<p>With 30,660 shared rows, {s["matched_words"]:,} key, value and attention '
                           f'output words matched the stock calculation across 39 layers. '
                           'The comparison itself is excluded from timing. '+link(name)+'</p>')
            else:
                fields = [("First agent","a"),("Second agent","b"),("B visible","visible"),
                          ("B from admission","enqueued"),("Chat","intended"),("Last answer","finish")]
                rows = [[label,wait(s[k]["original_ms"]),wait(s[k]["resident_ms"]),
                         delta(s[k]["saved_pct"]),str(s[k]["wins"])+" / 6"] for label,k in fields]
                out.append('<details><summary>32K · shared attention · '+
                           ("Advance" if s["advance"] else "Hold")+'</summary>'+
                           table(["Clock","Original","Resident","Time change","Wins"],rows,
                                 "Only the second agent uses this Metal path. It starts from authorized history. "
                                 "The first agent always reads the full prompt with the stock route.")+
                           sensitivity(s.get("host_control"))+link(name)+'</details>')
        if kind!="projections":
            continue
        a = s["fresh"]
        rows = []
        for label,k in [("Agent A · empty","fresh"),("Agent A · visible","visible"),("Agent B · shared","reused"),
                        ("Chat while reading","user_during_prompt"),("Chat while generating","user_during_generation"),
                        ("Last answer","finish_s")]:
            v = s[k]
            unit = 1 if k.startswith("user_") else 1e3
            rows.append([label,wait(unit*v["stock_mean"]),wait(unit*v["packed_mean"]),delta(v["saved_pct"]),
                         f'{v["wins"]} / {v["pairs"]}'])
        outcome = "Eligible for new inputs" if s["advance"] else "Hold"
        out.append('<details><summary>'+LENGTH[s["n"]]+' · seven Metal projections · '+outcome+'</summary>'+
                   table(["Reader","Original","Metal","Time change","Wins"],rows,
                         "Two arms of one project executable. The first agent reads the full prompt. "
                         "The second uses verified public history. Only the six non-interrupted reads "
                         "count toward the first-token result.")+
                   f'<p>The first-token change was {delta(a["stock_first_pct"])} with the original first '
                   f'and {delta(a["packed_first_pct"])} in reverse order. '
                   f'Between the end of one arm and launch of the other, the queue waited '
                   f'{min(s["pair_gaps_s"]):,.1f}–{max(s["pair_gaps_s"]):,.1f} seconds. '
                   f'{s["predictions"]:,} predictions and {s["caches"]:,} active states matched. '
                   f'The maximum memory sample was {s["sampled_peak_gib"]:.3f} GiB. '
                   f'{link(name)}</p>'+packed_intervals(s)+'</details>')
    return "".join(out)


def transition(bank):
    out = []
    for name,(kind,s,r) in bank.items():
        if kind=="reliable":
            out.append(f'<h3>Fault injection</h3><p>Under a deliberately low 640 MiB history limit, '
                       f'{s["stopped_producers"]} senders stopped on denied access or admission. '
                       f'The reader settled {s["settled_faults"]} interrupted requests and recovered '
                       f'{s["matches"]} independent results with {s["matched_ids"]} matching IDs. '
                       f'{link(name,"Inspect failure cases")}</p>')
        if kind not in ("handoff","transition"):
            continue
        rows = []
        for k,label in (("old","Original"),("new","Handoff")):
            v = s["late"][k]
            rows.append([label,wait(v["mean_wait_ms"]),wait(v["elapsed_max_ms"]),
                        str(v["transferred"]),str(v["after_b"]),str(v["accepted_by_b"])])
        passed = "Screen passed" if s["advance"] else "Hold"
        version = "initial transfer" if kind=="handoff" else "single-use retry"
        out.append('<h3>'+LENGTH[s["n"]]+' · chat between agents · '+version+'</h3>'+
                   table(["Policy","Mean wait","Worst","Transferred","After B","Served by B"],rows,
                         "Four repeated late triggers per arm. A stops before token 64. "
                         "The sender then submits in the gap or while B runs.")+
                   f'<p>{passed}. {s["ordinary_on_time"]} of {s["ordinary"]} ordinary requests arrived in '
                   f'the intended stage. {s["correct_chats"]} of {s["processes"]} chats and '
                   f'{s["all_correct"]} of {3*s["processes"]} total answers were correct. '
                   f'{s["delivered_ids"]} IDs and {s["matched_active_states"]} active states matched. '
                   'The screen covers four authorized late arrivals per arm. '
                   'Cancellation during the transition requires separate checks. '+link(name)+'</p>')
    return "".join(out)


def warm_breakdown(r):
    panel=r["latency_review"]
    if panel["target_met"] is not r["summary"]["target_met"]:
        raise ValueError("disagreeing foreground clocks")
    detail=panel["paired_components_ms"]
    tail=panel["tail"]["intended"]
    rows=[]
    for key,label in (("submission","Submission"),("queue","In queue"),("service","Through first text")):
        v=detail[key]
        rows.append([label,wait(v["idle"]["mean_ms"]),wait(v["busy"]["mean_ms"]),
                     f'{v["paired_delta"]["mean_ms"]:+.2f} ms',str(tail["largest_excess"].get(key,0))])
    roles=panel["work"]["busy"]["roles"]
    counts=", ".join(label+" "+str(roles[k]["exact"])+"/"+str(roles[k]["jobs"])
                     for k,label in (("chat","Chat"),("agent_a","A"),("agent_b","B")))
    others=sum(tail["largest_excess"].get(k,0) for k in ("no_excess","tie"))
    return ('<details><summary>What delayed the slowest chats?</summary>'+
            table(["Interval","Mean idle","Mean busy","Mean change","Largest increase"],rows,
                  "The last column counts busy waits at or above p95, including ties at the cutoff. "
                  "Each is compared with its own idle partner.")+
            f'<p>{others} of {tail["at_or_above_p95"]} slow observations had no overall increase or '
            f'a tied largest increase. Correct replies under load were {counts}. '
            'A correct chat can coincide with an incorrect agent answer.</p></details>')


def peak_table(s):
    if "peak_pairs" not in s:
        return ""
    rows=[]
    for p in s["peak_pairs"]:
        deltas=(*p["resident"], *p["footprint"], p["sampled"], p["mlx"])
        rows.append([f'{p["control"]:02} → {p["candidate"]:02}',
                     "Idle" if p["mode"]=="alone" else "Busy",
                     *(f'{d/2**20:+.3f}' for d in deltas)])
    return ('<details><summary>Did the processes start at the same memory peak?</summary>'+
            table(["Control → test","Load","RSS before","RSS after","RSS growth",
                   "Footprint before","Footprint after","Footprint growth","Sampled","MLX"],rows,
                  "Candidate minus control in MiB. Process numbers identify the original records. "
                  "Before and after are lifetime peaks at warm reset and after the request. "
                  "Growth compares the increases in those peaks. Sampled and MLX are differences "
                  "in absolute maxima. Neither a retained allocation nor its cause can be inferred "
                  "from these differences. The qualification rules still use absolute peaks.")+
            '</details>')


def service_table(name,doc):
    capped=doc["profile"]=="restore-service-phase-cap-v1"
    B["service_check"](doc,doc["pin"],doc["evidence"],not doc["complete"],capped)
    jobs=doc["jobs"]
    suffix=" · MLX cache limit" if capped else ""
    head='<details><summary>'+LENGTH[doc["size"]]+' · two agents after a saved project changes'+suffix+'</summary>'
    if capped:
        head+='<p>The loaded trials request at most 192 MiB of MLX reusable cache. The independent process limit remains 12 GiB. '+link("rs-32704-01","Earlier stock failure")+'.</p>'
    if not doc["complete"]:
        if doc["terminal"]["reason"]=="peak":
            peak=doc["terminal"].get("failed_guard",{}).get("sampled_peak_bytes")
            if peak is not None and peak>=12<<30:
                head+=f'<p>Process sample {peak:,} bytes, {(peak-(12<<30))/2**20:.2f} MiB over the limit. '
                head+=('The unchanged stock configuration failed before the edited mapping ran. '
                       if len(jobs)==6 and not capped else '')
                failed=doc.get("failed_observation")
                if failed and failed["previous"]:
                    head+='Last observed boundary before that poll was '+escape(failed["previous"].replace("_"," "))+'. '
                head+='The sample cannot identify the responsible allocation.</p>'
        if doc["agent_quality_failures"]:
            head+='<p>Incorrect controls include '+escape(", ".join(doc["agent_quality_failures"]))+'.</p>'
        return head+f'<p>Stopped after {len(jobs)} of 10 processes during '+escape(doc["terminal"]["reason"])+\
               '. No admission claim. '+link(name)+'</p></details>'
    rows=[]
    for i,j in enumerate(jobs[6:]):
        rows.append(["Edited" if i>=2 else "Unchanged","Fitted" if i%2 else "Stock",
                     "Deferred" if "b" in j["deferred"] else "Served",
                     f'{j["max_accepted_bytes"]/2**20:,.1f}',
                     ", ".join(f'{v/2**20:,.1f}' for v in j["deferred_bytes"]) or "—",
                     f'{j["sampled_peak_bytes"]/2**30:.3f}'])
    caveat=('The edited stock route deferred B. The fitted route served B and then refused a replacement for A.'
            if doc["size"]==32704 else 'Both routes served every request at this length.')
    failures=", ".join(doc["agent_quality_failures"]) or "none"
    return (head+table(["Project","Mapping","B","Largest accepted MiB","Refused MiB","Sample GiB"],rows,
            "The 2,560 MiB cache ceiling includes a private chat reserve. Peak samples cover the process.")+
            '<p>'+caveat+f' The {doc["forced_ids"]:,} forced predictions include controls and a synthetic private '
            'fragment. Agent failures in fresh controls were '+escape(failures)+'. Served agents matched their '
            'own controls. The fragment tests allocation and interruption only. There is no chat score or '
            'speed claim. '+link(name)+'</p></details>')


def restore_table(name,doc):
    count=doc["verified_active_caches"]
    stopped=not doc["complete"]
    budget=B["fit_check"](doc,doc["pin"],doc["evidence"],stopped)
    if budget!=doc["budget_check"]:
        raise ValueError("changed reserve check")
    status="Stopped" if stopped else "Allocation verified"
    intro='<details><summary>'+LENGTH[doc["size"]]+' · restore a saved project · '+status+'</summary>'
    if stopped:
        terminal=doc["terminal"]
        return (intro+f'<p>{count} of six verified before the {escape(terminal["reason"])} failure. '
                'No savings claimed. '+link(name)+'</p></details>')
    rows=[]
    for label,i in zip(("Edited","Unchanged"),(2,4),strict=True):
        for j in (i,i+1):
            row,process=doc["rows"][j],doc["processes"][j]
            rows.append([label,"Fit" if i!=j else "Stock",f'{row["restored_tokens"]:,}',
                         f'{row["allocated_bytes"]/2**20:,.1f}',f'{process["sampled_peak_bytes"]/2**30:.3f}',
                         str(row.get("fit_read_bytes",0)),wait(row["restore_s"]*1000),
                         wait(row["spawn_visible_s"]*1000)])
    gain=budget["edit_at"]["charged_bytes_removed"]/2**20
    return (intro+table(["Document","Route","Reused IDs","KV MiB","Peak GiB","Probe bytes","Restore","To visible"],
           rows,"KV counts the capacity requested. Peak is the largest process sample. To visible starts at process "
           "launch. Both clocks include the extra digest scan on the fitted route.")+
           f'<p>The edit released {gain:,.0f} MiB of reserved capacity. The unchanged document released none. '
           f'{doc["verified_predictions"]} predictions and {count} active states matched the fresh controls. '
           'All six answers, including the fresh edit and the initial save, were correct. '
           'One fixed-order run per condition under a 6 GiB KV limit. A physical reduction, a faster first read '
           'and concurrent admission at 2.5 GiB remain unproven by this single-reader check. '+link(name)+'</p></details>')


def admission_table(name,doc):
    B["admission_check"](doc)
    s=doc["summary"]
    floor=doc.get("observed_charges")
    extra=""
    if floor is not None:
        if (not s["clean_observation"] or floor["pin"]!=doc["pin"] or floor["n"]!=s["n"] or
            floor["tightest_job"]!="agent_b" or floor["eligible"] is not False or
            floor["authorized"] is not False or floor["route_scratch_bound_bytes"] is not None or
            floor["charge_floor_bytes"]!=floor["mapped_model_charge_bytes"]+s["kv_required_max_bytes"]):
            raise ValueError("invalid accounting claim")
        extra=(f'Agent B needs the largest reservation. The full-mapping policy charges at least '
               f'{floor["charge_floor_bytes"]/2**30:.3f} GiB including '
               f'{s["kv_required_max_bytes"]/2**20:.1f} MiB of KV. This is an accounting minimum. '
               'The mapped weight files can be only partly resident. ')
    rows=[]
    for label,item in zip(("Idle","Prompt","Generation"),doc["runs"],strict=True):
        obs=item["observation"]
        rows.append([label,"Yes" if obs["route_observed"] else "Miss",
                     *(f'{obs[key+"_bytes"]/(1<<20):,.2f}' for key in
                       ("flight_at_chat","active_at_chat_minus_baseline","cache_at_chat",
                        "peak_rise_across_chat","final_active_delta","kv_private_final"))])
    decision="Observed" if s["clean_observation"] else "Hold"
    return ('<details><summary>'+LENGTH[s["n"]]+' · memory at chat admission · '+decision+'</summary>'+
            table(["Arrival","On route","Paused","Active change","Cached","Peak rise","Final change","Private KV"],
                  rows,"MiB. Active changes use the warm baseline. Peak rise is the increase in the MLX high-water "
                       "mark during chat. Overlapping counters cannot be added.")+
            f'<p>{s["samples"]} boundary samples. Process peak {s["peak_gib"]:.3f} GiB sampled, '
            f'lifetime RSS {s["lifetime_rss_max_bytes"]/2**30:.3f} GiB, '
            f'lifetime physical footprint {s["lifetime_footprint_max_bytes"]/2**30:.3f} GiB. '
            f'{s["all_correct"]} of seven answers were correct. A flat peak can hide transient allocations. '
            +extra+'No certified scratch bound, dispatch permission or p95 estimate. '+link(name)+'</p></details>')


def warm_resources(name,s):
    review=s["correct_stop"]
    hold=review["resource_hold"]
    if review["resources_ok"] is True and hold is None:
        return ""
    if (review["resources_ok"] is not False or not hold or
        s["eligible"] is not False or s.get("target_met",False) is not False or
        s["peak_gib"]!=hold["sampled_peak_bytes"]/2**30 or s["missed_polls"]!=hold["missed_polls"] or
        bool(hold["over_limit_indices"])!=(s["peak_gib"]>=12) or
        bool(hold["missed_poll_indices"])!=bool(s["missed_polls"]) or
        not (hold["over_limit_indices"] or hold["missed_polls"])):
        raise ValueError("inconsistent resource hold")
    attempts=sum(item["attempts"] for item in review["panels"])
    correct=sum(item["correct"] for item in review["panels"])
    if any(item[k] is not None for item in review["panels"]
           for k in ("service_per_minute","process_per_minute")):
        raise ValueError("credited held rate")
    title={"screen":"depth screen","prompt":"reading","generation":"generation"}[s["profile"]]
    return ('<p><strong>'+LENGTH[s["n"]]+' · '+title+' · resource hold.</strong> '
            f'{correct}/{attempts} individual tasks correct. '
            f'{len(hold["over_limit_indices"])} processes sampled at or above 12 GiB. '
            f'Peak sample {s["peak_gib"]:.4f} GiB. '
            f'{s["missed_polls"]} missed memory samples across {len(hold["missed_poll_indices"])} processes. '
            'The report withholds timing and rates. '+link(name)+'</p>')


def warm_arrivals(s,r):
    """Keep answer failures, routing failures and slow first digits distinct."""
    rows=[v for v in r["runs"] if v["mode"]!="alone"]
    loaded=len(rows)
    routes=Counter(v["route"] for v in rows)
    dispositions=Counter(v["disposition"] for v in rows)
    missed=sum(not v["on_time_service"] for v in rows)
    resumed=sum(v["native_resumed"] for v in rows)
    correct=sum(v["exact"]==v["jobs"]==3 for v in rows)
    if (loaded!=100 or s["loaded"]!=loaded or s["standalone"]!=loaded or
        s["paired_p95_established"] is not True or s["missed_target_arrivals"]!=missed or
        s["resumed"]!=resumed or s["routes"]!=dict(routes) or s["dispositions"]!=dict(dispositions) or
        any(v["jobs"]!=3 or v["route"] not in ("agent_a","agent_b","before_b","after_b") or
            v["disposition"]!=("served" if v["route"] in ("agent_a","agent_b") else "deferred")
            for v in rows) or s["total_loaded_all"]!=3*loaded or
        s["exact_loaded_all"]!=sum(v["exact"] for v in rows)):
        raise ValueError("changed loaded arrival counts")
    ratio=max(s[k]["ratio"] for k in ("from_intended_arrival","from_submit"))
    expected=s["observations_complete"] and missed==0 and ratio<=1.10
    if s["target_met"] is not expected:
        raise ValueError("changed first-visible decision")
    return (f'<p>{missed}/{loaded} chats missed the intended interruption point. '
            f'Agent A served {routes["agent_a"]}, B served {routes["agent_b"]} and '
            f'{dispositions["deferred"]} required a deferred retry. '
            f'Native generation resumed {resumed} times. '
            f'All three jobs were correct in {correct}/{loaded} groups.</p>')


def joint_service(data):
    if not data or not data["latency_usable"]:
        return ""
    counts=data["joint"]
    late=data["conditional_diagnostics"]
    sched=late["scheduled"]["zero_queue_only"]["above_cutoff"]
    sent=late["submitted"]["zero_queue_only"]["above_cutoff"]
    return (f'<p>Across {data["paired_count"]} pairs, background progress followed chat in '
            f'{counts["post_chat_progress"]}. Both waits stayed within 10% of the matched idle '
            f'run in {counts["both_clocks_within_own_idle"]}. All three answers were correct with timely chat '
            f'and continued progress in {counts["timely_progress_correct"]}. '
            f'With queue time removed and all other timings fixed, {sched} scheduled waits and '
            f'{sent} submitted waits would still exceed the idle p95 threshold. '
            'This estimate leaves the original p95 decision unchanged.</p>')


def warm_stops(s):
    review=s["correct_stop"]
    if review["resources_ok"] is not True or review["resource_hold"] is not None:
        raise ValueError("completion rates require resource clearance")
    if (review["n"]!=s["n"] or review["profile"]!=s["profile"] or review["release_qualified"] is not False
        or review["kv_bytes"]!=2560<<20 or review["process_limit_exclusive"]!=12<<30):
        raise ValueError("changed completion scope")
    rows=[]
    for item in review["panels"]:
        roles=item["roles"]
        status=item["correct"]+item["incorrect"]+item["truncated"]
        if status!=item["attempts"] or status!=sum(v["attempts"] for v in roles.values()):
            raise ValueError("missing completion")
        def result(slot):
            if slot not in roles:
                return "—"
            v=roles[slot]
            t=v["scheduled"]["mean_ms"]
            return f'{v["correct"]}/{v["attempts"]} · '+(wait(t) if t is not None else "no success")
        def times(key):
            v=roles["chat"][key]
            avg=wait(v["mean_ms"]) if v["mean_ms"] is not None else "—"
            return avg+(" · "+wait(v["p95_ms"]) if v["p95_ms"] is not None else "")
        label={"alone":"Idle","deadline":"Reading","decode":"Generating"}[item["mode"]]
        rows.append([label,"1" if item["depth"]=="one" else "2",times("scheduled"),times("submitted"),
                     result("agent_a"),result("agent_b"),
                     f'{item["correct"]}/{status}',str(item["truncated"]),f'{item["service_per_minute"]:.2f}',
                     f'{item["process_per_minute"]:.2f}'])
    return ('<details><summary>'+LENGTH[s["n"]]+' · correct completed answers · '+
            {"prompt":"reading","generation":"generation","screen":"depth screen"}[s["profile"]]+'</summary>'+
            table(["Chat","Depth","Scheduled","Submitted","A","B","All","Truncated","Service/min","Process/min"],
                  rows,"Mean wait through the stop callback, with p95 only for 100 correct chats. Agent counts "
                  "and times start at enqueue. All counts correct tasks over attempts.")+
            '<p>Failures consume time. Service counts overlapping work once. Process includes loading and private '
            'warmup. Both rates count only correct, naturally stopped replies under a 2,560 MiB KV allowance. '
            'The visible-text target is evaluated separately.</p></details>')


def width_inventory(name,r):
    B["inventory_check"](r,r["pin"],r["stamp"],not r["complete"],r["parent"])
    heading='<details><summary>32K · checked cache layouts at admission</summary>'
    if not r["complete"]:
        f=r["failures"][0]
        return heading+f'<p>Hold at process {f["index"]+1}. '+escape(f["reason"])+'. '+link(name)+'</p></details>'
    rows=[]
    for label,cmd in zip(("Agent A","Agent B","Private chat","Shared retry","Private retry"),r["runs"],strict=True):
        x=cmd["inventory"]
        rows.append([label,f'{x["stored_rows"]:,}',f'{x["active_rows"]:,}',
                     f'{x["retained_bytes"]/2**20:,.2f}',f'{x["max_accepted_kv_bytes"]/2**20:,.2f}',
                     "—" if x["denied_required_bytes"] is None else f'{x["denied_required_bytes"]/2**20:,.2f}'])
    return (heading+table(["Case","Stored rows","Active rows","Held MiB","Max admitted MiB","Deferred MiB"],rows,
                          "Eleven admissions, thirty observations. Deferred rows show the rejected requirement. "
                          "The private retry followed release of the first agent. Fewer sessions remained live.")+
            '<p>All 126 loaded predictions and six active states matched their private controls. Four cancelled '
            'IDs were excluded. The public allocation was reserved during interruption. Its unpublished backing '
            'was never inspected. No claim of whole-device capacity, speed or automatic selection. '+link(name)+'</p></details>')


def handoff_costs():
    gate=checked(HERE.parent/"ProjectWidthAdmission/results.json",
                 "53290fc6a530391731da738b750731474c49b7a124032cba89870aabc058b51b")
    host=runpy.run_path(str(HERE.parent/"ProjectChatHandoff/baseline.py"))
    r=gate["shared_receiver"]
    mib=lambda x:f'{x/2**20:,.2f}'
    rows=[]
    for k,label in (("naive","Stock charges"),("correct_reserve_only","Only reserve changed"),
                    ("required_k32","Both charges changed")):
        rows.append([label,mib(r[k]),mib(r["cap"]-r[k]),"Defer" if r[k]>r["cap"] else "False fit"])
    clocks=[]
    for n in (8192,32704):
        p=host["profile"](n)
        s=p["recheck_decode"]
        clocks.append([LENGTH[n],f'{s["after_discard_to_drain"]:.3f}',f'{s["private"]:.3f}',
                       f'{s["intended"]:.3f}',f'{p["recheck_alone"]["intended"]:.3f}'])
    return ('<details><summary>32K receiver · a 1,800 MiB cache budget can admit too much</summary>'+
            table(["Charges for agent B","Total MiB","Remaining MiB","Decision"],rows,
                  "Synthetic admission. Keep A, the public mapping and the previous chat charged. "
                  "Add a new private tail and reserve space for another chat.")+
            f'<p>The CPU guard checked {gate["simulated_admissions"]} admissions. Key groups of 32 instead of '
            '64 need more metadata. Both the tail and reserve must reflect this. A lower budget may allow '
            'a new independent original reader. An existing history cannot change format in place. Temporary '
            'device memory remains unknown, so no route is enabled by this check.</p></details>'
            '<details><summary>How much time is available at the chat handoff?</summary>'+
            table(["Context","Discard to drain","Chat service","Loaded","Idle"],clocks,
                  "Mean milliseconds on four precommit interruptions per length. Loaded and idle measure "
                  "signal to visible text. Service starts at chat admission.")+
            '<p>The earlier runs include a missed 32K agent response and failed memory checks. A new CPU '
            'fixture keeps read-only bindings alive across one drained boundary. The short discard interval '
            'also includes other work. No measured speedup is attributed to keeping those bindings.</p></details>')


def interruption_windows(name,s,r):
    policy=runpy.run_path(str(B["SRC"]/B["KINDS"]["postnorm"]))
    correct=all(row["exact"]==row["jobs"] for row in r["runs"])
    decision=policy["decision"](r["runs"],s["eligible"] and correct)
    if B["encode"](decision)!=B["encode"]({k:s[k] for k in decision}):
        raise ValueError("changed interruption decision")
    pairs=s["pairs"]
    wins=[p["signal"] for p in pairs if p["win"]]
    if (not s["complete"] or s["n"]!=8192 or s["release_qualified"] or s["paired_p95_established"] or
        [p["signal"] for p in pairs]!=[8,16,16,8] or wins!=s["winning_ordinals"] or
        sum(p["signal"]==16 and p["layer"]==40 for p in pairs)!=s["layer40_inflight"] or
        any(p["win"] and {8:20,16:40}[p["signal"]]!=p["layer"] for p in pairs)):
        raise ValueError("invalid delayed arrival result")
    rows=[]
    for p in pairs:
        pair=[str(p["signal"]),str(p["layer"]) if p["layer"] else "Missed"]
        for k in ("due_to_submit_ns","submit_to_drain_ns","due_to_drain_ns","claim_to_visible_ns","due_to_visible_ns"):
            saved=p["full"][k]-p["postnorm"][k]
            pair.append(f'{saved/1e6:+.2f}')
        rows.append(pair+["Yes" if p["win"] else "No"])
    loaded=s["by_arm"]["postnorm"]["decode"]
    control=s["by_arm"]["full"]["decode"]
    metrics={"sampled_peak_bytes":"sampled memory","peak_mlx_bytes":"MLX peak",
             "lifetime_rss_bytes":"lifetime RSS","lifetime_footprint_bytes":"lifetime footprint"}
    growth=[]
    for mode,key in s["memory_regressions"]:
        left,right=(s["by_arm"][arm][mode]["peaks"][key] for arm in policy["ARMS"])
        label="Standalone" if mode=="alone" else "Loaded"
        growth.append(f'{label} {metrics[key]} rose from {left/2**20:.2f} to {right/2**20:.2f} MiB '
                      f'({(right/left-1)*100:.2f}% against a 2% ceiling). ')
    return ('<details><summary>8K · check for chat after layers 20 and 40 · '+
            ("Retest" if s["advance"] else "Hold")+'</summary>'+
            table(["Signal","Layer","Send","Submit to drain","Due to drain","Chat service","Visible","Win"],rows,
                  "Milliseconds saved compared with a whole prediction. Negative values mean longer waits. "
                  "Only an interruption during the specified command can win. The clock columns overlap.")+
            f'<p>Mean scheduled wait under load went from {control["means_ms"]["arrival"]:.2f} '
            f'to {loaded["means_ms"]["arrival"]:.2f} ms. The mean saving was '
            f'{s["mean_arrival_saved_ms"]:.2f} ms against a 10 ms minimum. '+''.join(growth)+'</p>'+
            f'<p>{len(wins)} of four pairs passed. The later signal landed during the layer 40 command '
            f'{s["layer40_inflight"]} of two times. The candidate issued {loaded["agent_commands"]} agent commands '
            f'and repeated {loaded["recomputed_layers"]} layers. {s["all_correct"]} of 32 answers were correct. '
            'The test is too small for a tail percentile. '+link(name)+'</p></details>')


def repeated_long(name,r):
    B["sustained_long_check"](r)
    s=r["summary"]
    rows=[]
    for label,d in zip(("Cancellation","Idle","Loaded"),r["runs"],strict=True):
        rows.append([label,f'{d["correct"]}/{d["attempted"]}',str(len(d["wrong_agent_indices"])),
                     str(d["cancelled"]),str(d["nonterminal_resumes"]),f'{d["service_ns"]/1e9:.2f} s',
                     f'{d["sampled_peak_bytes"]/2**30:.3f}'])
    title='<h3>Private interruptions on the same 32K reader</h3>'
    detail=table(["Process","Correct","Wrong agent replies","Cancelled","Resumes before stop","Service","Peak GiB"],
                 rows,"Four windows per process. Wrong replies and cancelled work remain in the denominator.")
    if s["protocol_screen"]:
        ok=sum(w["within_ten_percent"] for w in s["descriptive_windows"])
        detail+=f'<p>Scheduling passed. Chat met the descriptive 10% limit in {ok} of four loaded windows. '
        detail+=f'The loaded reader completed {s["loaded_correct_tasks_per_minute"]:.2f} correct tasks per service minute. '
        detail+='Agent A repeated the known error twice in each busy process. Only six of eight loaded tasks were correct.</p>'
    else:
        detail+='<p>The scheduling or memory check failed. No timing credit.</p>'
    return title+detail+'<p>The quality gate remains closed. Four comparisons cannot establish p95. '+link(name)+'</p>'


def repeated_chat(name,r):
    B["sustained_check"](r)
    s=r["summary"]
    rows=[]
    for label,item in zip(("Cancellation","Idle","Busy"),r["runs"],strict=True):
        rows.append([label,str(item["completed_chats"]),str(item["completed_agents"]),str(item["resumes"]),
                     str(item["callbacks"]),f'{item["peak_required_kv_bytes"]/2**20:,.1f}',
                     f'{item["sampled_peak_bytes"]/2**30:.3f}'])
    detail=table(["Load","Chats","Agents","Resumes","Callbacks","Max KV MiB","Peak GiB"],rows,
                 "One process per row. Each process serves four windows. The cancelled chat counts no success.")
    if s["functional_screen"]:
        pairs=[[str(p["index"]+1),"AB"[p["slot"]],str(p["ordinal"]),wait(p["idle_ns"]/1e6),
                wait(p["loaded_ns"]/1e6),f'{p["completion_delta_ns"]/1e6:+.2f} ms',
                "Yes" if p["within_ten_percent"] else "No"] for p in s["matched_windows"]]
        detail+=table(["Window","Agent","Signal ID","Idle","Busy","Completion delay","Within 10%"],pairs,
                      "Visible chat waits start at the agent signal or direct idle submission. "
                      "The two agents work in sequence. Four comparisons do not establish p95.")
        detail+=f'<p>{s["loaded_correct_tasks_per_minute"]:.2f} correct tasks per loaded service minute. '
        detail+='The count includes four chats and four agent replies on the same fixtures. '
        detail+='The separate cancellation process contributes no timing credit.</p>'
    else:
        detail+='<p>Functional gate missed. No timing comparison or release credit.</p>'
    return '<h3>Four private interruptions on a loaded 8K reader</h3>'+detail+'<p>'+link(name)+'</p>'


def warm_answers(doc):
    if doc["release_qualified"] or doc["timing_eligible"]:
        raise ValueError("warm answer authority")
    rows=[]
    for key in ("g64","k32"):
        block=doc[key]
        if key=="k32" and not doc["k32_quality_verified"]:
            if block is not None or doc["warm_screen_passed"] is not None:
                raise ValueError("missing warm answer evidence")
            continue
        expected=(2,5,28,700) if key=="g64" else (3,9,40,784)
        if ((block["correct_requests"],block["correct_positions"],block["service_correct"],
             block["service_ids"])!=expected or block["service_checks"]!=40 or block["requests"]!=3
             or block["requested_positions"]!=9 or block["preload_checks"]!=16):
            raise ValueError("warm answer coverage")
        for role,caption in (("agent_a","A"),("agent_b","B"),("chat_short","Private chat")):
            task=block["tasks"][role]
            times=16 if role=="chat_short" else 12
            correct=(key=="k32" or role!="agent_a")
            if (task["correct_stop"] is not correct or task["correct_repeats"]!=int(correct)*times or
                    sum(task["repeated_by_arm"].values())!=times or
                    task["positions"]!=int(correct)*task["fields"]):
                raise ValueError("warm answer task")
            rows.append([key.upper(),caption,f'{task["positions"]} / {task["fields"]}',
                         f'{task["correct_repeats"]} / {times}',str(task["stop_index"])])
    status=('The warmed K32 comparison is pending.' if doc["k32"] is None else
            'Warmed K32 reproduced all three correct answers. The separate service check '+
            ('passed.' if doc["warm_screen_passed"] else 'missed its target.'))
    return ('<details><summary>Which 32K answers repeat under interruption?</summary>'+
            table(["Profile","Request","Positions","Correct repeats","Stop index"],rows,
                  "Three distinct requests. The 16 private preloads are excluded from the 40 service checks.")+
            '<p>G64 missed A’s early and middle codes. Its final code appeared one slot early. '
            'B and chat stayed correct. '+status+' The short chat also changes live prompt precision, '
            'so any difference there has two possible causes. No p95 or release decision.</p></details>')


def first_digit_guard(name,detail):
    if detail is None:
        return False,'<p>Timing withheld. First visible digit checks are unavailable. '+link(name)+'</p>'
    count=detail["checked_jobs"]
    expected=detail["expected_jobs"]
    usable=(detail["latency_usable"] is detail["visibility_valid"] is detail["complete"] is True
            and count==expected and expected>0 and not detail["issues"] and not detail["pending_indices"])
    note=f'First visible digit verified for {count}/{expected} jobs by the second prediction.'
    if not usable:
        outcome=detail["original_target_met"]
        if outcome is None:
            outcome=detail["original_functional_screen"]
        decision={None:"unavailable",True:"passed",False:"missed"}[outcome]
        note+=f' Original gate {decision}. Timing withheld pending a complete valid comparison. '+link(name)
    return usable,'<p>'+note+'</p>'


def private_feedback(doc):
    if (doc["release_qualified"] is not False or doc["transfer_of_g64_p95"] is not False or
        doc["matched_generated_history"] is not False or doc["physical_erasure_proven"] is not False):
        raise ValueError("transferred warm claim")
    rows=[]
    for k,limit in (("g64",16),("k32",23)):
        e=doc["bounds_from_natural_controls"][k]
        if (e["first_after_private_feedback"]!=limit or e["first_private_digit"]!=limit-1):
            raise ValueError("incorrect ordinal")
        x=doc[k]
        times="Pending"
        if x is not None:
            v=x["after_private_feedback_by_ring"]
            if (v["one"]+v["two"]!=x["after_private_feedback"] or
                not 0<=x["after_private_feedback"]<=x["actual_a_resumes"]<=8):
                raise ValueError("mismatched drain")
            times=f'{x["after_private_feedback"]} of {x["actual_a_resumes"]} ({v["one"]} / {v["two"]})'
        rows.append([k.upper(),str(e["first_role_difference"]),str(e["first_private_digit"]),
                     str(limit),str(e["stop_ordinal"]),times])
    return ('<details><summary>32K · did the agent resume after using its private answer?</summary>'+
            table(["Cache","First difference","First private digit","Feedback","Stop","Resumes after feedback (depth 1 / 2)"],
                  rows,"Count deliveries from one. The first difference compares agents A and B. "
                  "The feedback column marks the first prediction that used A’s own private digit.")+
            '<p>Both trials schedule a chat at deliveries 8 and 16. Counts depend on the actual pause and continuation. '
            'The first 21 K32 predictions are identical for the two agents. A four-token cancellation cannot '
            'distinguish their private answers. The G64 timings apply only to that configuration.</p></details>')


def late_warm(name,r):
    B["late_warm_check"](r)
    s=r["summary"]
    labels={"private_digit":"Continued private digits","stop_only":"Only the stop remained",
            "terminal":"Agent already finished","other_window":"Missed A’s window"}
    items=[[o["ring"].title(),str(o["prior_after_feedback"]),str(o["signal"]),
            str(o.get("drained","—")),str(o["private_digits_after_resume"]),labels[o["result"]]]
           for o in s["observations"]]
    return (f'<details><summary>32K · private digits after a live chat · {len(s["private_digit_depths"])}/2 depths</summary>'+
            table(["Depth","Earlier resumes after feedback","Signal","Paused after","Digits left","Result"],items,
                  "Both starts use the same K32 public project. The two runs interrupt at different queue depths. "
                  "A stop by itself does not demonstrate continued private work.")+
            '<p>Six completed answers and all six active states agreed with their fresh controls. '
            'This covers three distinct questions. The two observations test continuation. '
            'Live cancellation and p95 latency remain untested. '+link(name)+'</p></details>')


def warm_key_panel(name,r):
    s=r["summary"]
    preflight=s.get("contract_verified") is True
    B["warm_key_check"](r,preflight)
    if preflight:
        return ('<details><summary>32K K32 cancellation and retry</summary><p>'
                'B stopped after four callbacks. The retry and the two other requests matched '
                'all 63 expected IDs and three active states. Three revoked calls were refused. '
                'This controlled interruption is excluded from service timings. '+link(name)+'</p></details>')
    misses=sum(not row["on_time_service"] for row in r["runs"] if row["mode"]!="alone")
    rows=[]
    for arm,caption in (("one","One"),("two","Two")):
        for mode,stage in (("alone","Idle"),("deadline","Prompt"),("decode","Generation")):
            v=s["means"][arm][mode]
            rows.append([caption,stage,str(v["n"]),wait(v["user_ms"]),wait(v["submit_ms"]),
                         wait(v["queue_ms"]),f'{v["last_s"]:.2f} s'])
    desc=('Depth one met the generation screen.' if s["use_one_for_generation"] else
          'Keep the original generation depth.')
    return ('<details><summary>32K K32 chat during background work</summary>'+
            table(["Depth","Arrival","Runs","Scheduled wait","Submitted wait","Queue","Last finish"],rows,
                  "Means on one warmed project. The idle arm has no background work.")+
            f'<p>{misses} of 12 loaded arrivals missed their service window. {desc} All 40 answers and '
            'active states matched. The 112 private preload IDs were excluded. '
            f'Peak sample {s["peak_gib"]:.2f} GiB. Largest KV requirement including reserve '
            f'{s["peak_required_kv_bytes"]/2**20:.2f} MiB. Zero swap-outs. '
            'The schedules match the earlier G64 trial, but the runs were separate. '
            'There are too few arrivals for p95. '+link(name)+'</p></details>')


def private_witness(name,r):
    B["private_check_result"](r)
    return ('<details><summary>Private history after cancellation</summary>'
            '<p>Four synthetic detach checks passed across G64 and K32 in both release orders. '
            'Two deliberate changes to private data blocked acknowledgment. '
            'A clean detach kept 512 rows charged. A failed check kept all 33,792 rows charged. '
            'MLX and Metal each returned 1,440 callbacks. These observations establish no '
            'allocator release or new memory grant. No model was loaded. '+link(name)+'</p></details>')


def interruption_cost(runs,summary):
    """Reconcile raw clocks and show the start and end of the same loaded comparison."""
    if "peak_pairs" not in summary:
        return ""
    pairs=summary["peak_pairs"]
    def require(value):
        if not value:
            raise ValueError("inconsistent interruption clocks or peaks")
    require(len(runs)==16 and len(pairs)==8)
    groups={"old":[],"cut":[]}
    observations=[]
    for i,p in enumerate(pairs):
        a,b=p["control"],p["candidate"]
        require(type(a) is type(b) is int and {a,b}=={2*i,2*i+1})
        ref,test=runs[a],runs[b]
        require(ref["arm"]=="old" and test["arm"]=="cut" and
                all(ref[k]==test[k]==p[k] for k in ("mode","value")))
        for key,col in (("resident","lifetime_rss_bytes"),("footprint","lifetime_footprint_bytes")):
            start,end,rise=p[key]
            require(all(type(v) is int for v in p[key]) and end==test[col]-ref[col] and rise==end-start)
        require(p["resident"][0]==test["initial_rss_bytes"]-ref["initial_rss_bytes"] and
                p["mlx"]==test["peak_mlx_bytes"]-ref["peak_mlx_bytes"] and
                p["sampled"]==test["sampled_peak_bytes"]-ref["sampled_peak_bytes"])
        if p["mode"]!="decode":
            continue
        for row in (ref,test):
            # Submission precedes inbox receipt. Preserve their small offset.
            find,drain,take=(row[k+"_ns"] for k in
                             ("receipt_to_detection","detection_to_drain","drain_to_claim"))
            issued=row["intended_ns"]-row["submit_ns"]
            receive=row["queue_ns"]-find-drain-take
            clocks=[issued,receive,find,drain,take,row["private_ns"]]
            require(all(type(v) is int and v>=0 for v in clocks) and sum(clocks)==row["intended_ns"])
            groups[row["arm"]].append(clocks+[sum(clocks)])
        observations.append(p)
    require(len(observations)==4)
    times=[]
    for key,label in (("old","After each token"),("cut","Earlier check")):
        g=groups[key]
        times.append([label]+[f"{sum(v)/4e6:.3f}" for v in zip(*g,strict=True)])
    savings=[(x[-1]-y[-1])/1e6 for x,y in zip(*groups.values(),strict=True)]
    require(savings==summary["scheduled_saved_ms"])
    result=table(["Loaded mean · ms","Sender","To inbox","To detection","To drain","To pickup",
                  "Private service","Total"],times,
                 "Four loaded requests per path. The signal starts the clock. Components are rounded separately.")
    rows=[]
    for key,col,label in (("resident","lifetime_rss_bytes","Lifetime RSS"),
                          ("footprint","lifetime_footprint_bytes","Lifetime footprint")):
        high=max(observations,key=lambda p:runs[p["candidate"]][col])
        a,b=high["control"],high["candidate"]
        old=max(runs[p["control"]][col] for p in observations)
        new=runs[b][col]
        require(old==summary["by_arm"]["old"]["decode"]["peaks"][col] and
                new==summary["by_arm"]["cut"]["decode"]["peaks"][col])
        rows.append([label,f"{old/2**20:,.3f}",f"{new/2**20:,.3f}",f"{(new-old)/2**20:+.3f}",
                     f"{a:02} → {b:02}",*(f"{v/2**20:+.3f}" for v in high[key])])
    return result+table(["Loaded · MiB","Control max","Test max","Max change","Control → test",
                         "At reset","At end","Change in growth"],rows,
                        "The last three differences use the matched pair containing the test maximum. "
                        "The two maxima can come from different pairs. The original absolute peak veto "
                        "still applies. A gap present at reset cannot identify an allocation.")


def interruption_panel(name,s,r):
    policy=runpy.run_path(str(HERE.parent/"ProjectGenerationInterrupt/study.py"))["Interrupt"]
    runs=r["runs"]
    raw=policy.outcome(runs,dict(n=32704,profile="screen"))
    if (not raw["complete"] or raw["release_qualified"] or raw["paired_p95_established"] or
        raw["cancellation_exercised"] or raw["matched_active_states"]!=32 or
        B["encode"](raw)!=B["encode"](r["summary"]) or
        any(B["encode"](value)!=B["encode"](s[key]) for key,value in raw.items())):
        raise ValueError("changed interruption result")
    ordered=[row for row in runs if row["mode"]=="decode"]
    for row in runs:
        idle=row["mode"]=="alone"
        roles={"chat":True} if idle else {"agent_a":False,"agent_b":True,"chat":True}
        drop=row["discarded_after_layers"]
        if (B["encode"](row["task_exact"])!=B["encode"](roles) or
            row["jobs"]!=len(roles) or row["exact"]!=sum(roles.values()) or
            row["committed"]!=row["published_slots"] or
            row["discarded"]!=int(drop is not None) or drop not in (None,8,40) or
            ((idle or row["arm"]=="old") and (drop is not None or row["layer8_checks"]!=0)) or
            ((drop==8)!=(row["cut_encode_ns"] is not None))):
            raise ValueError("changed interruption witness")
    if not s["eligible"]:
        return '<p>32K interruption screen held on resource checks. '+link(name)+'</p>'
    rows=[]
    for key,label in (("old","After each token"),("cut","Layer 8 and before submission")):
        busy=[v for v in ordered if v["arm"]==key]
        for mode,title in (("alone","Idle"),("decode","Busy")):
            group=s["by_arm"][key][mode]
            m=group["means_ms"]
            rows.append([label,title,wait(m["queue"]),wait(m["submit"]),wait(m["intended"]),
                         wait(m["finish"]),str(group["discarded"])])
        if key=="cut":
            where=Counter(v["discarded_after_layers"] for v in busy)
    failures=", ".join(k.replace("_"," ")+" ("+mode+")" for mode,k in s["memory_regressions"]) or "none"
    return ('<details><summary>32K · interrupting unsubmitted work · '+
            ("Advance to further tests" if s["advance"] else "Hold")+'</summary>'+
            table(["Poll","Load","Queue","From submission","From signal","Last output","Discards"],rows,
                  "Four observations per setting. Means include late arrivals. Only unsubmitted commands "
                  "can be discarded. The test does not isolate layer 8 from the final check.")+
            f'<p>{where[8]} of four commands were dropped at layer 8 and {where[40]} after layer 40. '
            f'{len(s["early_win_blocks"])} pairs met the early timing rule. Mean saving from signal '
            f'{s["mean_scheduled_saved_ms"]:+.2f} ms. Worst experimental queue {s["worst_cut_queue_ms"]:.2f} ms. '
            f'Background progress check {"passed" if s["progress_guard"] else "failed"}. '
            f'Peak increases across matched settings were {escape(failures)}.</p>'
            '<p>16/16 chats and 8/8 B answers were correct. A repeated a wrong answer 8/8 times. '
            'The screen checks neither p95 nor cancellation. '+link(name)+'</p>'+
            interruption_cost(runs,s)+peak_table(s)+'</details>')


def queue_ceiling(idle,busy,queue):
    """Largest integer cap consistent with rank 95 if only the measured wait shrank."""
    if len(idle)!=100 or len(busy)!=100 or len(queue)!=100 or any(
            type(x) is not int or type(y) is not int or type(q) is not int or
            x<=0 or not y>q>=0 for x,y,q in zip(idle,busy,queue,strict=True)):
        raise ValueError("invalid warm clocks")
    limit=11*sorted(idle)[94]//10
    # Five misses remain possible. The sixth most constrained request must fit.
    room=sorted(limit-y+q for y,q in zip(busy,queue,strict=True) if y>limit)
    cap=None if len(room)<=5 else max(-1,room[5])
    def misses(bound):
        return sum(y-q+min(q,bound)>limit for y,q in zip(busy,queue,strict=True))
    floor=misses(0)
    if (cap is None and misses(max(queue))>5 or cap==-1 and floor<=5 or
            cap is not None and cap>=0 and not misses(cap)<=5<misses(cap+1)):
        raise ValueError("queue threshold disagrees with direct replay")
    return dict(limit_ns=limit,measured=len(room),residual=floor,cap_ns=cap)


def warm_matrix(bank):
    """Compare the four original, independently paired schedules without pooling their p95s."""
    entries=[(f"w-{profile}-{n}-01",profile,n) for n in (8192,32704)
             for profile in ("prompt","generation")]
    if any(name not in bank for name,_,_ in entries):
        return ""
    rows=[]
    for name,profile,n in entries:
        kind,s,r=bank[name]
        if (kind,s["profile"],s["n"])!=("warm",profile,n):
            raise ValueError("warm matrix identity")
        c=s.get("continuity",{})
        if not (s.get("paired_p95_established") is True and c.get("latency_usable") is True and
                c.get("resources_ok") is True and c.get("visibility_valid") is True and
                s.get("callback_guard",{}).get("visibility_valid") is True and
                s.get("correct_stop",{}).get("resources_ok") is True):
            return '<p>Four-way chat comparison withheld. Inspect individual replay and resource checks.</p>'
        alone=[x for x in r["runs"] if x["mode"]=="alone"]
        loaded=[x for x in r["runs"] if x["mode"]!="alone"]
        if (c["pin"]!=r["pin"] or (c["profile"],c["n"],c["paired_count"])!=(profile,n,100) or
                s["total_loaded_all"]!=300 or s["loaded"]!=100 or
                sum(x["exact"] for x in loaded)!=s["exact_loaded_all"]):
            raise ValueError("warm matrix population")
        clocks=[]
        for label,key,metric in (("scheduled","intended_ns","from_intended_arrival"),
                                 ("submitted","submit_ns","from_submit")):
            a=[x[key] for x in alone]
            b=[x[key] for x in loaded]
            trial=queue_ceiling(a,b,[x["queue_ns"] for x in loaded])
            prior=c["conditional_diagnostics"][label]
            p95=sorted(b)[94]
            if (trial["limit_ns"]!=prior["cutoff_ns"] or trial["measured"]!=prior["measured"]["above_cutoff"]
                    or trial["residual"]!=prior["zero_queue_only"]["above_cutoff"]
                    or p95/1e6!=s[metric]["agents"]["p95_ms"]
                    or sorted(a)[94]/1e6!=s[metric]["reference"]["p95_ms"]):
                raise ValueError("warm matrix comparison")
            bound=trial["cap_ns"]
            cap="Already fits" if bound is None else "Insufficient" if bound<0 else f"{bound/1e6:.3f}"
            clocks.append((f'{p95/sorted(a)[94]:.3f}×',cap))
        joint=c["joint"]
        phase="reading" if profile=="prompt" else "generating"
        rows.append([link(name,f'{LENGTH[n]} {phase}')," / ".join(x[0] for x in clocks),
                     " / ".join(x[1] for x in clocks),f'{s["exact_loaded_all"]}/300',
                     f'{joint["post_chat_progress"]}/100',f'{joint["timely_progress_correct"]}/100',
                     f'{s["correct_per_minute"]:.2f}',f'{s["peak_gib"]:.3f}'])
    return ('<div class="panel"><h3>Chat with two active agents</h3>'+
            table(["Workload","p95 vs idle","Modeled queue cap (ms)","Jobs correct","Progress after chat",
                   "Timely and correct","Correct jobs/min","Sampled GiB"],rows,
                  "100 idle and loaded pairs per row. Read both timing columns as scheduled / submitted. "
                  "A p95 ratio of 1.10× or less is required on each clock.")+
            '<p>Timely and correct counts pairs where both chat waits were within 10% of their own idle '
            'partner, background work resumed and all three answers finished correctly. '
            'This is stricter than a comparison of percentiles. Correct jobs per minute uses loaded service time. '
            'All rows repeat known questions.</p>'
            '<details><summary>How much could shorter queue waits help?</summary>'
            '<p>Hold the idle sample, sender delay and service cost fixed. Replace each measured queue wait '
            'with the smaller of that wait and a common cap. The table shows the largest cap, in milliseconds to '
            'three decimal places, that leaves at most five of 100 waits above 110% of idle p95. '
            'Each clock uses its own threshold. A scheduler would need to satisfy both whenever a cap exists. '
            'Insufficient means even removing all queue time misses the target. '
            'This diagnostic changes no measured results and gives no scheduling or release credit.</p></details></div>')


def warmed(bank):
    out = []
    for name,(kind,s,r) in bank.items():
        if "warm_answers" in s:
            out.append(warm_answers(s["warm_answers"]))
        if "private_feedback" in s:
            out.append(private_feedback(s["private_feedback"]))
        if kind=="private-drain":
            out.append(private_witness(name,r))
            continue
        if kind=="generation-interrupt":
            out.append(interruption_panel(name,s,r))
            continue
        if kind=="prefix-joint":
            pp,pe=r["parent_pin"],r["parent_evidence"]
            matches=[(key,result) for key,(k,_,result) in bank.items() if k=="prefix-device" and
                     (result["pin"],result["evidence_sha256"])==(pp,pe)]
            if len(matches)!=1:
                raise ValueError("missing or ambiguous mapping prerequisite")
            source,device=matches[0]
            B["prefix_device_check"](device,pp,pe)
            B["prefix_joint_check"](r,r["pin"],r["evidence_sha256"],pp,pe)
            peaks=r["max_observed_bytes"]
            out.append('<details><summary>Cancelled prefix · 4 full mappings reconciled</summary>'
                       '<p>Each process cancelled one unpublished mapping with 30,660 active rows '
                       'on a 30,720-row allocation. MLX and Metal checked every active and padding byte '
                       'in both release orders for G64 and K32/V64. Each mapping stayed live until '
                       'the last view left. The registry collected each unmap once. The gate held '
                       'the entire reservation until a separate synthetic acknowledgment.</p>'
                       f'<p>Peak task footprint {peaks["task_footprint_peak"]/2**20:,.1f} MiB. '
                       'Each of four overlapping memory indicators stayed below 4 GiB. '
                       'No model or private tail was allocated. This grants zero live bytes '
                       'and measures no inference speed. '+link(source,"Prerequisite")+' · '
                       +link(name,"Reconciliation receipts")+'</p></details>')
            continue
        if kind=="prefix-device":
            B["prefix_device_check"](r,r["pin"],r["evidence_sha256"])
            out.append('<details><summary>Shared memory · 4 mappings released exactly once</summary>'
                       '<p>Two processes checked G64 and K32 with 512 synthetic rows. Across both release '
                       'orders, MLX and Metal each checked 92.5 MiB and delivered 960 finalizers. '
                       'Every mapping survived until the last reference left. All four stale generations '
                       'and all four duplicate claims were rejected.</p><p>No model was loaded. '
                       'The test grants zero live bytes and measures neither chat speed nor peak memory. '
                       +link(name,"Inspect the lifetime receipts")+'</p></details>')
            continue
        if kind=="warm-keys":
            out.append(warm_key_panel(name,r))
            continue
        if kind=="late-warm":
            out.append(late_warm(name,r))
            continue
        if kind in ("warm","sustained-chat"):
            usable,explanation=first_digit_guard(name,s.get("callback_guard"))
            out.append(explanation)
            if kind=="warm" and "correct_stop" in s:
                hold=warm_resources(name,s)
                if hold:
                    out.append(hold)
                    continue
            if not usable:
                continue
        if kind=="sustained-chat":
            out.append(repeated_chat(name,r))
            continue
        if kind=="sustained-long":
            out.append(repeated_long(name,r))
            continue
        if kind in B["SESSIONS"]:
            api=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))
            out.append(api["view"](kind,name,r,link,table))
            continue
        if kind=="width-inventory":
            out.append(width_inventory(name,r))
            continue
        if kind in ("restore-probe","restore-keys"):
            extra=runpy.run_path(str((B["SRC"]/B["KINDS"][kind]).with_name("panel.py")))
            out.append(extra["view"](name,r,link,table))
            continue
        if kind in ("restore-service","restore-cap"):
            out.append(service_table(name,r))
            continue
        if kind=="restore-fit":
            out.append(restore_table(name,r))
            continue
        if kind in ("launch-footprint","tight-cache"):
            out.append(fresh_memory(name,kind,r))
            continue
        if kind=="chunk-drain":
            out.append(chunk_memory(name,r))
            continue
        if kind=="admission":
            out.append(admission_table(name,r))
            continue
        if kind=="postnorm":
            out.append(interruption_windows(name,s,r))
            continue
        if kind in ("private-service","prompt-polling"):
            out.append(private_view(name,kind,s))
            continue
        if kind=="yield":
            rows=[]
            for key,label in (("full","Whole prediction"),("quarters","Ten layers")):
                for mode,work in (("alone","Idle"),("decode","Busy")):
                    item=s["by_arm"][key][mode]
                    m=item["means_ms"]
                    rows.append([label,work,wait(m["queue"]),wait(m["submit"]),wait(m["arrival"]),
                                 wait(m["finish"]),str(item["recomputed_layers"])])
            out.append('<details><summary>'+LENGTH[s["n"]]+' · chat arriving during a prediction · '+
                       ("Retest" if s["advance"] else "Hold")+'</summary>'+
                       table(["Check","Load","Queue","Since submission","Since arrival","Last output",
                              "Layers redone"],rows,
                             "Four observations per setting. Means include late sends. Repeated layers are totals.")+
                       f'<p>Mean saving from scheduled arrival {s["mean_arrival_saved_ms"]:+.2f} ms. '
                       f'Receipts fell inside the measured host windows on {s["whole_step_receipts"]}/4 '
                       f'whole and {s["partial_step_receipts"]}/4 partial commands. '
                       f'The interrupted command met the timing rule on {len(s["winning_ordinals"])} of four pairs. '
                       f'{s["all_correct"]} of 32 answers were correct. The schedule tests two fixed offsets. '
                       'It cannot establish a 95th percentile. '+link(name)+'</p>'+peak_table(s)+'</details>')
        if kind=="veto":
            rows=[]
            for key,label in (("old","After token"),("recheck","Also before submission")):
                for mode,work in (("alone","Idle"),("decode","Busy")):
                    item=s["by_arm"][key][mode]
                    m=item["means_ms"]
                    rows.append([label,work,wait(m["queue"]),wait(m["submit"]),wait(m["intended"]),
                                 wait(m["finish"]),str(item["discarded"])])
            out.append('<details><summary>'+LENGTH[s["n"]]+' · checking for chat before GPU submission · '+
                       ("Advance" if s["advance"] else "Hold")+'</summary>'+
                       table(["Check","Load","Queue","Since submission","Since signal","Last output","Discarded"],rows,
                             "Four arrivals per setting. Waits are averages. Discards count encoded predictions "
                             "stopped before submission. No queued command can be stopped here.")+
                       f'<p>The additional check saved {s["mean_scheduled_saved_ms"]:+.2f} ms on average '
                       f'from the signal. It won {len(s["winning_ordinals"])} of four paired arrivals with a '
                       f'verified interruption window. {len(s["memory_regressions"])} memory checks regressed. '
                       f'{link(name)}</p>'+peak_table(s)+'</details>')
            continue
        if kind=="service":
            rows=[]
            for k,label in (("conventional","Separate waits"),("coalesced","One wait")):
                for mode,work in (("alone","Idle"),("deadline","Busy")):
                    item=s["by_arm"][k][mode]
                    row=item["means_ms"]
                    rows.append([label,work,wait(row["queue"]),wait(row["private"]),
                                 wait(item["stages_ms"]["eval"]),wait(row["intended"])])
            out.append('<details><summary>'+LENGTH[s["n"]]+' · private chat evaluation · '+
                       ("Advance" if s["advance"] else "Hold")+'</summary>'+
                       table(["Schedule","Load","In queue","Service","Evaluation","Chat visible"],rows,
                             "Four blocks per setting. Evaluation is part of private service. "
                             "These means do not estimate a 95th percentile.")+
                       f'<p>The difference in service time between busy and idle changed by '
                       f'{-s["mean_service_excess_saved_ms"]:+.2f} ms. '
                       f'{len(s["memory_regressions"])} memory checks regressed. {link(name)}</p>'+
                       peak_table(s)+'</details>')
            continue
        if kind not in ("warm","boundaries"):
            continue
        if kind=="warm":
            out.append(warm_stops(s))
            out.append(joint_service(s.get("continuity")))
        length = LENGTH[s["n"]]+(" · more frequent polls" if kind=="boundaries" else "")
        if kind=="boundaries" and s["profile"]=="screen":
            columns=[]
            for label,k in (("Ordinary","base"),("Extra polls","fine")):
                v=s["means"][k]
                columns.append([label,wait(v["queue_ms"]),wait(v["user_ms"]),
                               f'{v["agent_a_s"]:.2f} s',f'{v["agent_b_s"]:.2f} s',f'{v["finish_s"]:.2f} s'])
            out.append('<details><summary>'+length+' · '+("Advance" if s["advance"] else "Hold")+'</summary>'+
                       table(["Reader","In queue","Chat visible","A first","B first","Last output"],columns,
                             "Eight pairs during the first prompt chunk. Both readers use a two-token queue.")+
                       f'<p>The extra opportunities served {s["extra_claims"]} requests. '
                       f'Chat arrived sooner in {s["scheduled_wins"]} of eight comparisons. '
                       f'The sampled peak was {s["peak_gib"]:.3f} GiB. {link(name)}</p></details>')
            continue
        if s["profile"]=="screen":
            modes = []
            for route,label in [("alone","Idle"),("deadline","Reading"),("decode","Generating")]:
                for arm,q in (("two","2"),("one","1")):
                    v = s["means"][arm][route]
                    modes.append([label,q,str(v["n"]),wait(v["queue_ms"]),wait(v["pickup_ms"]),
                                  wait(v["user_ms"]),wait(1e3*v["last_s"])])
            choice = ("one pending prediction" if s["use_one_for_generation"] else "two pending predictions"
                     ) if s["advance_generation"] else "hold for review"
            out.append('<details><summary>'+length+' · warm queue depth · '+choice+' during generation</summary>'+
                    table(["Chat","Depth","Runs","Queue","Service","Scheduled","Last"],modes,
                          "Mean waits with matching private preload and reset. Scheduled wait includes "
                          "late submission. Last runs from service start to the final token and excludes "
                          "later callbacks and return.")+
                    f'<p>One pending token saved {s["mean_wait_saved_ms"]:.1f} ms on average during generation. '
                    f'It won {s["user_wins"]} of four arrivals. '
                    f'Peak process RSS reached {s["lifetime_peak_rss_gib"]:.2f} GiB, including startup. '
                    f'{link(name)}</p></details>')
            continue
        title = "while reading" if s["profile"]=="prompt" else "during generation"
        rows = []
        for label,k in [("Scheduled","from_intended_arrival"),("Submitted","from_submit")]:
            v = s[k]
            lo,hi = v["delete_ten_range"]
            rows.append([label,wait(v["reference"]["p95_ms"]),wait(v["agents"]["p95_ms"]),
                       f'{v["ratio"]:.3f}×',f'{v["alone_first"]["ratio"]:.3f}×',
                       f'{v["agents_first"]["ratio"]:.3f}×',f'{lo:.3f}–{hi:.3f}×'])
        outcome = "First visible text passed" if s["target_met"] else "First visible text missed target"
        out.append('<div class="panel"><h3>'+length+' · '+title+' · '+outcome+'</h3>'+
                   table(["Clock","Idle p95","Busy p95","Ratio","Idle first","Busy first","Omit 10"],rows,
                         "100 matched pairs. Each ratio compares busy with idle. The limit is 1.10× for both "
                         "clocks. Omit 10 drops one consecutive block of ten pairs at a time.")+
                   f'<p>Foreground answers correct under load {s["exact_loaded_chat"]}/{s["loaded"]}. '
                   f'Individual jobs correct under load {s["exact_loaded_all"]}/{s["total_loaded_all"]}. '
                   f'The slowest background completion took {s["latest_background_s"]:.2f} s. '
                   f'The workload produced {s["correct_per_minute"]:.2f} correct jobs per minute. '
                   f'{link(name)}</p>'+warm_arrivals(s,r)+(warm_breakdown(r) if kind=="warm" else "")+'</div>')
    return ('<h3>Matched warm arrivals</h3><p>Each process runs a private warmup, clears the history and '
            'starts a new session. These comparisons exclude startup. A short direct turn can finish '
            'between process samples. The launch record also includes lifetime memory counters.</p>'+warm_matrix(bank)+
            "".join(out)) if out else ""


def precision_clocks(r):
    """Keep both orders visible even where pooling would conceal a loss."""
    groups = [("Initial",r["latency"])]
    if "prior_latency" in r:
        groups = [("Initial",r["prior_latency"]),("Reverse",r["latency"]),("Pooled",r["both_orders"])]
    rows = []
    for label,times in groups:
        for n in (8192,32704):
            if str(n) not in times or not times[str(n)]:
                continue
            now=times[str(n)]
            first=now["ttft_s"]
            last=now["forced_completion_s"]
            rows.append([label+" · "+LENGTH[n],str(first["pairs"]),f'{first["control_mean"]:.3f} s',
                         f'{first["candidate_mean"]:.3f} s',delta(100*(1-first["candidate_over_control"])),
                         delta(100*(1-last["candidate_over_control"]))])
    if not rows:
        return ""
    note = ("The reverse run reproduces "+f'{r["forced_ids_checked_against_first"]:,}'+
            " earlier predictions. "+("Both times held at both lengths in each order."
                if r["repeat_screen_passed"] else "The full repeat gate did not pass.")) if "prior_latency" in r else ""
    return (table(["Order","Pairs","Original first","Candidate first","First change","To 64 IDs"],rows,
                  "First prediction and completion of 64 forced predictions. Times after the ordinary "
                  "stop count only toward the forced measure. Negative changes mean less time.")+
            ("<p>"+note+"</p>" if note else ""))


def gaps(bank):
    rows=[]
    for name,(_,s,r) in bank.items():
        if "pair_gaps_s" not in s:
            continue
        seconds=s["pair_gaps_s"]
        rows.append([link(name,name),str(len(seconds)),f'{median(seconds):.1f} s',f'{max(seconds):.1f} s',
                     str(sum(x>60 for x in seconds))])
    if not rows:
        return ""
    return ('<details><summary>How closely were pairs measured?</summary>'+
        table(["Study","Pairs","Median gap","Longest","Over 60 s"],rows,
              "Time from one process ending to its partner starting, outside the service clocks. "
              "The projection comparison uses only its clean first-read pairs. A long gap allows "
              "temperature and other workloads to change. All recorded pairs remain in the results.")+'</details>')


def list_order(name,r):
    if (r["documents"]!=1 or r["eligible_for_unseen"] or r["timing_eligible"] or
            r["release_qualified"] or bool(r["contrasts"])!=r["complete"]):
        raise ValueError("Invalid scope for a single seen document")
    title='<h3>Does the omission move when the question order changes?</h3>'
    if not r["complete"]:
        item=r["failures"][0]
        return (title+f'<p>Stopped at launch {item["index"]+1} of six. '
                +escape(", ".join(item["codes"]))+'. No comparison is scored. '+link(name)+'</p>')
    patterns={
        "inconclusive":"The controls do not isolate a cause.",
        "late_omission_moves_to_cedar":"Elm was correct earlier. Cedar was omitted when asked last.",
        "early_elm_attempt_incorrect":"Elm was attempted earlier but the number was wrong.",
        "both_correct_after_exchange":"Both the earlier Elm and final Cedar were correct after the swap."}
    names={"original":"Original","exchange":"Elm second","sham":"Oak second"}
    rows=[]
    for case in r["cases"]:
        elm=case["slots"]["Elm"]
        rows.append([case["arm"].upper(),names[case["name"]],str(elm["slot"]),
                     escape(elm["observed"].replace("_"," ")),str(case["correct_positions"])+" / 8",
                     str(case["visible_ids"]),"Stop" if case["stop"] is not None else "Limit"])
    summary=" ".join(arm.upper()+". "+patterns[r["contrasts"][arm]["pattern"]] for arm in ("g64","k32"))
    return (title+'<p>'+summary+'</p>'+
            table(["Profile","Question order","Elm slot","Elm response","Official fields","IDs before stop","End"],
                  rows,"One previously used 32K logbook. Two name tokens change in each variant. "
                  "The document and all source positions are identical.")+
            '<p>The comparison changes the requested order and therefore the history of earlier answers. '
            'It cannot identify a specific internal mechanism. No scores from the original study change. '
            +link(name,"Inspect the paired control and both name swaps")+'</p>')


def dictionary_audit(name, r):
    rows = []
    for job in r["rows"]:
        ids = str(job["matching_ids"])+" of 64" if "matching_ids" in job else "Unknown"
        gap = f'{job["max_gap_s"]:.6f} s' if "max_gap_s" in job else "Unknown"
        result = ", ".join(job["codes"]) if job["codes"] else "Matched"
        fields=str(job["correct"])+" / 8" if "correct" in job else "Unknown"
        peak=f'{job["sampled_peak_bytes"]/2**30:.2f} GiB' if job.get("sampled_peak_bytes") else "Unknown"
        rows.append([escape(job["arm"].title()),ids,fields,gap,peak,escape(result)])
    outcome = ("Both launches matched their 64 reference predictions and the active prompt and final caches."
               if r["dictionary_pair_matched"] else "This separate observation stopped on a failed check.")
    return ('<h3>Dictionary follow-up · diagnostic only</h3><p>'+outcome+' '+
            'The original fourth reference remains unverified. A new observation cannot establish '
            'why that process failed. No timing or release decision changes. '+link(name)+'</p>'+
            table(["Route","Anchored IDs","Fields","Longest poll interval","Sampled peak","Observation"],rows,
                  "One previously seen 32K prompt. The native route must match the prior successful native audit. "
                  "The reference must match the new native audit. A gap above 1.5 s fails coverage."))


def fast_screen(name,r):
    state = ("Passed the initial speed check" if r["faster_screen"] else
             "Held for review" if r["complete"] else "Stopped before completion")
    detail = ""
    timed = [x for x in r["pairs"] if not x["audit"]]
    if timed:
        rows = []
        for pair in timed:
            a,b=(r["rows"][pair[k]] for k in ("reference_index","native_index"))
            rows.append([escape(a["case"].replace("_"," ")),f'{a["ttft_s"]:.3f} s',f'{b["ttft_s"]:.3f} s',
                         delta(100*(1-b["ttft_s"]/a["ttft_s"])),f'{pair["forced_saved_s"]:+.3f} s'])
        detail = table(["Seen request","K32 control","K32 Metal","First change","Saved to ID 64"],rows,
                       "Same binary with separate switches. Each pair starts with empty history. "
                       "Audit launches are excluded from these times.")
        times = r["timed_pair_metrics"]
        first = times["ttft_s"]
        last = times["forced_completion_s"]
        detail += (f'<p>Mean first wait changed by {delta(100*(1-first["native_over_reference"]))}. '
                   f'Time through all 64 predictions changed by {delta(100*(1-last["native_over_reference"]))}. '
                   f'Metal won {r["ttft_wins"]} of {len(timed)} first waits. '
                   'One observation per mode and case cannot establish stability.</p>')
        if r["complete"]:
            reference=[r["rows"][p["reference_index"]] for p in timed]
            native=[r["rows"][p["native_index"]] for p in timed]
            if (len(native)!=4 or len(r["rows"])!=16 or r["confirmed_exit_misses"]!=
                sum(x["confirmed_exit_misses"] for x in r["rows"]) or
                any((a["case"],a["fields"],a["strict"],a["ids_sha256"])!=
                    (b["case"],b["fields"],b["strict"],b["ids_sha256"])
                    for a,b in zip(reference,native,strict=True))):
                raise ValueError("inconsistent timed K32 answers")
            counts=sum(sum(x["fields"].values()) for x in native)
            total=sum(len(x["fields"]) for x in native)
            strict=sum(x["strict"] for x in native)
            mem=times["sampled_peak_gib"]
            peak=max(x["sampled_peak_gib"] for x in r["rows"])
            detail += (f'<p>Each mode got {counts}/{total} fields and {strict}/4 strict replies. '
                       f'Mean wait changed from {first["reference_mean"]:.3f} to {first["native_mean"]:.3f} s. '
                       f'Mean sampled peak changed from {mem["reference_mean"]:.3f} to {mem["native_mean"]:.3f} GiB. '
                       f'The largest sample across all launches was {peak:.3f} GiB. '
                       f'Confirmed exit polls without a sample · {r["confirmed_exit_misses"]}. '
                       'This comparison uses its own K32 control. Keep the original fresh-document baseline separate.</p>')
    if r["failures"]:
        fail=r["failures"][0]
        if fail=={"index":7,"reasons":["verify"],"exit_code":0}:
            detail += ('<p>The eighth launch was the dictionary reference. It exited successfully, '
                       'then failed verification. Only the phase and exit status were retained. '
                       'The fourth active-state comparison never ran, and no timed pair launched. '
                       'This record cannot identify a model, cache or measurement error.</p>')
        else:
            detail += '<p>First rejected attempt · '+escape(str(fail)[:210])+'</p>'
    return (f'<h3>32K · native Metal with smaller key groups</h3><p><strong>{state}</strong>. '
            f'{r["matched_ids"]:,} of {r["compared_ids"]:,} predictions matched the earlier K32 outputs. '
            f'Both cache checks matched in {r["matched_active_pairs"]} of {r["audit_pairs"]} completed audit pairs. '
            'Preserving a known error still counts as an error. '+link(name)+'</p>'+detail)


def recovery(name,kind,r):
    if kind=="schema":
        pairs=[]
        for j,v in enumerate(r["pairs"]):
            first,second=r["rows"][2*j:2*j+2]
            baseline=first["unassisted"]
            if first["unassisted"]!=second["unassisted"] or any(
                    (x["case"],x["group"])!=(v["case"],v["group"]) for x in (first,second)):
                raise ValueError("different schema anchor")
            verified=v["verified"]
            status=("Recovered" if v["recovered_last_field"] else "No recovery") if verified else "Rejected"
            pairs.append([escape(v["case"].replace("_"," ")),escape(str(v["group"])),
                          "Yes" if v["intervened"] else "No",str(baseline["correct"]),
                          str(v["structured_correct"]) if verified else "Excluded",
                          escape(v["final_slot"]) if verified else "Excluded",status])
        if len(r["rows"])%2:
            x=r["rows"][-1]
            pairs.append([escape(x["case"].replace("_"," ")),escape(str(x["group"])),
                          "—",str(x["unassisted"]["correct"]),"Excluded","Excluded","Incomplete pair"])
        return ('<h3>Explicit eight-code output</h3>'+
                table(["Seen logbook","Profile","Extra space","Prior","Structured","Last field","Result"],pairs,
                      "This separate test can replace one early stop with a required space. The model must "
                      "provide every digit. Prior is the earlier unassisted result. Its score stays unchanged.")+
                '<p>'+("Stopped on a failed check. " if r["failures"] else "")+link(name)+'</p>')
    if kind=="active-kv":
        passed = "Repeated exactly" if r["same_profile_repeatable"] else "Failed or incomplete"
        return ('<p><strong>'+escape(r["profile"].upper())+' state check · '+passed+'</strong>. '
                f'{r["processes"]} fresh launches. This compares active plane digests within one cache format '
                'and predictions against that same format. It does not qualify sharing or overturn a wrong answer. '
                +link(name)+'</p>')
    if kind=="intervention":
        failures = [x for x in r["rows"] if x["failures"]]
        if failures and failures[0]["phase"]=="direct":
            failed = failures[0]
            score = failed["score"]
            return ('<p><strong>Stopped at the direct answer.</strong> The edited '+
                    escape(score["station"])+" control in the "+escape(failed["document"])+
                    f' emitted {score["visible_ids"]} visible IDs and failed the strict answer check. '
                    'This leaves the proposed effect on a different record unresolved. '+link(name)+'</p>')
        return '<p>'+link(name,"Single-digit edits and reversions")+'</p>'
    if kind=="query":
        values = [[escape(doc).title(),str(v["pairs"]),str(v["original"]),str(v["restated"]),
                   str(v["original_misses_recovered"])] for doc,v in r["documents"].items()]
        return ('<h3>Changing the question</h3>'+table(["Document","Pairs","Original","Restated","Recovered"],values,
               "Exact answers on two previously seen documents. Wording changed while the engine stayed fixed.")+
               '<p>'+("Eligible for a new diagnostic. " if r["eligible_for_new_diagnostic"] else
                       "Held for review. ")+link(name)+'</p>')
    if kind=="panel":
        rows = [[escape(k),str(v["correct"])+' / '+str(v["fields"]),str(v["exact"])+' / '+str(v["prompts"])]
                for k,v in r["totals"].items()]
        diagnostic=r["phase"]=="diagnostic"
        status=("Stopped at a failed check. " if r["failures"] else
                "Incomplete. " if not r["complete"] else "")
        if len(rows)>1:
            status+=f'{len(r["pairs"])} matched questions. '
        return (('<h3>Name and position</h3>' if diagnostic else '<h3>Reserved confirmation</h3>')+
                table(["Profile","Correct fields","Exact answers"],rows,
                 "Planned across four logbooks with four related questions each. Totals include completed trials only."
                 if diagnostic else "Two lists and two separate project journals.")+
                '<p>'+status+link(name,"View results by document")+'</p>')
    result = r["long"]
    title = "Native positions" if kind=="positions" else (
            "Key groups of 32" if r["group_sizes"]["key"]==32 else "Value groups of 32")
    if kind=="repeat":
        title += " · reverse order"
    status = "Stopped early" if not r["complete"] else (
             "Seen quality check passed" if r["eligible_for_unseen"] else "Held for review")
    data = [[a.title(),str(result[a]["correct"])+" / "+str(result["fields"]),
             str(result[a]["exact"])+" / "+str(result["prompts"]),f'{result[a]["max_sampled_gib"]:.3f} GiB']
            for a in ("control","candidate")]
    seen = [p for p in r["pairs"] if p["n"]==32704]
    rows = []
    for pair in seen:
        trial = pair["candidate"]
        mark = pair["first_changed_index"]
        rows.append([escape(pair["name"].replace("_"," ")),str(pair["control"]["correct_positions"]),
                     str(trial["correct_positions"]),"Yes" if trial["format_ok"] else "No",
                     "Yes" if trial["exact"] else "No","Same" if mark is None else str(mark+1),
                     escape(", ".join(pair["lost"])) or "—",
                     escape(", ".join("format" if k=="format_ok" else k.replace("_"," ")
                                      for k in pair["lost_checks"])) or "—"])
    detail = ""
    if seen:
        v = r["latency"]["32704"]["ttft_s"]
        sensitivity = ""
        if len(seen)>=3:
            omitted=[]
            for i in range(len(seen)):
                denominator,numerator=(sum(x[k]["ttft_s"] for j,x in enumerate(seen) if j!=i)
                                       for k in ("control","candidate"))
                omitted.append(100*(numerator/denominator-1))
            sensitivity=(f'Dropping each request in turn gives a change of {min(omitted):+.2f}% to '
                         f'{max(omitted):+.2f}%. Median paired difference {median(v["deltas"]):+.3f} s. ')
        detail = (f'<p>Mean first token {v["control_mean"]:.2f} s → {v["candidate_mean"]:.2f} s '
                  f'({v["wins"]}/{v["pairs"]} shorter). {sensitivity}These timings are diagnostic. '
                  'Different cache or position settings can change the answer.</p>'+
                  table(["Question","Before","After","Format","Exact","First change","Lost fields","Lost checks"],rows,
                        "Before and after count correct fields. Changes refer to the first differing "
                        "prediction out of 64, including any forced after the natural stop."))
    return ('<details><summary>'+title+' · '+status+'</summary>'+
           table(["32K profile","Correct fields","Exact answers","Peak sample"],data)+detail+precision_clocks(r)+link(name)+'</details>')


def native_widths(name,r):
    release = ("Both means held under all timing checks." if r["no_mean_loss"] else
               "A timing check did not hold." if r["complete"] else "Stopped before completing all pairs.")
    rows=[]
    for k,profile in r["profiles"].items():
        def gib(key):
            return f'{profile[key]/(1<<30):.3f} GiB' if profile[key] is not None else "—"
        rows.append([escape(k.upper()),str(profile["processes"]),f'{profile["correct"]} / {profile["fields"]}',
                     str(profile["strict"]),str(profile["stops"]),gib("allocation_bytes"),
                     gib("sampled_peak_bytes"),str(profile["exit_misses"])])
    result=('<h3>32K · cache precision on the same Metal schedule</h3>'+
            f'<p><strong>{release}</strong> {r["matched_ids"]:,} of {r["compared_ids"]:,} predictions matched '
            'the earlier outputs for the corresponding precision. The two profiles can give different answers. '
            'Timing runs omit physical cache audits. '+link(name)+'</p>'+
            table(["Profile","Runs","Correct fields","Exact replies","Stops","Allocated KV","Peak sample",
                   "Polls missed at exit"],rows,
                  "Eight seen requests were scheduled once per profile. Only complete pairs enter timing. "
                  "Peaks are samples. An exit poll can miss a process that has already finished."))
    clocks=[]
    for k,label in (("ttft_s","First ID"),("forced_completion_s","Through ID 64")):
        if k not in r["clocks"]:
            continue
        measure=r["clocks"][k]
        cases=[x["delta_pct"] for x in measure["omit"].values()]
        leave=f'{min(cases):+.2f}% to {max(cases):+.2f}%' if cases else "—"
        clocks.append([label,f'{measure["g64_mean"]:.3f} s',f'{measure["k32_mean"]:.3f} s',
                       f'{measure["median_delta"]:+.3f} s',delta(-measure["delta_pct"]),leave])
    if clocks:
        result+=table(["Clock","G64","K32","Median change","Mean change","Omit one"],clocks,
                      "Both means must hold overall, within each order and after dropping any one prompt.")
    if r["complete"]:
        orders=[]
        for key,label in (("ttft_s","First ID"),("forced_completion_s","Through ID 64")):
            m=r["clocks"][key]
            for p in ("g64","k32"):
                row=m["by_first"][p]
                orders.append([label,p.upper(),f'{row["wins"]} / {row["pairs"]}',
                               f'{row["g64_mean"]:.3f} s',f'{row["k32_mean"]:.3f} s',
                               delta(-row["delta_pct"])])
        result+=table(["Clock","First build","Faster with K32","G64 mean","K32 mean","Change"],orders,
                      "Different requests ran in each order. These groups cannot isolate an order effect. "
                      "Timing through 64 predictions includes work after a stop.")
    return result


def issued_codes(history):
    h=history["history"]
    targets=history["distinct_targets"]
    rows=[]
    for label,key in (("Different digit after the same prefix","digit_vs_digit"),
                      ("Word or digit at the start","non_digit_vs_digit"),
                      ("Earlier answers already differed","after_divergence")):
        c=history["cross_counts"][key]
        rows.append([label,str(c["same_reply"]),str(c["another_reply"]),str(c["absent"]),str(h[key])])
    return (f'<p>All {history["gains"]} gains came from {history["replies_with_gains"]} replies. '
            f'For {h["after_divergence"]} gains, the readers had already generated different answers '
            'before reaching that field. These are related outcomes within a reply. '
            'The data cannot isolate a change in access to the middle of a document.</p>'
            '<details><summary>Which codes did each reader print?</summary>'+
            table(["First change","Same G64 reply","Other G64 reply only","Missing on G64","Gains"],rows,
                  "A code counts here if the reader printed a standalone run of exactly six digits on a request "
                  "for that code, in any position. Some requests ask for the same public data.")+
            f'<p>Of {targets["requested"]} distinct requested codes, G64 printed {targets["g64"]} and '
            f'K32 printed {targets["k32"]}. This check ignores order and gives no additional credit.</p></details>')


def raw_fields(bank):
    v=RECOVERY["review"](bank)
    if not v["observed"]:
        return ""
    score=v["long"]
    rows=[]
    for label,arm in (("G64","control"),("K32","candidate")):
        counts=score[arm]
        values=[f'{counts[k]} / {counts["fields"]}' for k in ("frozen","raw_slot","anywhere")]
        rows.append([label,*values,f'{counts["exact"]} / {counts["prompts"]}'])
    time=score["ttft_s"]
    order=time["by_order"]
    elapsed=v["intervals"]["long"]
    gap=f'{elapsed["median_s"]:.1f} s'
    decision=v["decision"]
    blockers="".join("<li>"+escape(msg)+"</li>" for msg in decision["blockers"])
    status = "Eligible to request independent confirmation" if decision["confirmation_ready"] else "Confirmation blocked"
    return ('<h3>What changed in the 32K answers?</h3>'+
            table(["Cache","Original scorer","Correct raw slot","Present anywhere","Exact replies"],rows,
                  "Eight previously seen synthetic prompts. The weights and prepared prompts match. K32 uses smaller key groups during prompt processing and generation. "
                  "The original scoring rule determines the result.")+
            '<p>Some G64 answers started with a seven-digit number. The scorer skips that number, shifting '
            'later fields. Counting original slots keeps those positions. Counting each target anywhere '
            'ignores order. Those two checks separate formatting and ordering effects from missing codes. '
            'K32 still stopped after seven correct codes on the archived logbook. Elm was requested last.</p>'+
            issued_codes(bank[v["study"]][1]["answer_history"])+
            f'<p>The mean first wait changed by {time["delta_pct"]:+.2f}%, with {time["wins"]} wins in '
            f'{time["pairs"]} comparisons. The median paired change was {time["median_delta_s"]:+.3f} s. '
            f'G64 first gave {order["control_first"]["delta_pct"]:+.2f}%, K32 first '
            f'{order["candidate_first"]["delta_pct"]:+.2f}%. The median gap from estimated exit to the next launch was {gap}, '
            f'with {elapsed["over_60s"]} of eight gaps over a minute. Timing remains uncertain.</p>'
            '<p><strong>'+status+'.</strong> The initial 8K pair was slower to the first ID and through '
            '64 predictions. The decision requires both orders and both sizes to hold. A better average '
            'cannot reverse an earlier loss. '+link(v["study"],"Inspect all paired responses")+'</p>'
            '<details><summary>Outstanding checks under the original rules</summary><ul>'+blockers+
            '</ul></details>')


def by_name(detail):
    rows=[]
    for arm in detail["receipts"]:
        col=[escape(arm.upper())]
        for key in ("E0","E1","A0","A1"):
            cases=[d[arm]["cells"][key] for d in detail["documents"] if key in d[arm]["cells"]]
            # On a stopped candidate compare only the subset with observations in both arms.
            if len(detail["receipts"])>1:
                cases=[d[arm]["cells"][key] for d in detail["documents"] if key in d["matched"]]
            col.append(str(sum(c["exact"] for c in cases))+" / "+str(len(cases)) if cases else "—")
        rows.append(col)
    return table(["Reader","Elm early","Elm late","Ash early","Ash late"],rows,
                 "Same four texts per reader, one answer per request. In a paired study only questions "
                 "with both outcomes appear here. Changing the name also changes the question. "
                 "Moving the record preserves 512 IDs on each side and changes more distant "
                 "context and the distance to the question.")


def history_changes(check):
    if not check:
        return ""
    rows=[]
    if not check["matched_checked"]:
        raise ValueError("conditional proposals must be replayed before scoring")
    for group,label in (("neither_changed","Neither"),("only_g64_changed","G64 only"),("both_changed","Both")):
        v=check["partition"][group].values()
        rows.append([label]+[str(sum(x[k] if x["decisions"] else 0 for x in v)) for k in ("decisions","g64_correct","k32_correct")])
    return (table(["Changed history","Decisions","G64 correct","K32 correct"],rows,
                  "Compare supplied prior IDs with each reader’s own earlier answer. "
                  "Only seven decisions followed a correction to both readers. All seven concern the same "
                  "final logbook field and stop.")+
            ('<p>After the required space, structured K32 and the conditional test agreed on all '
             'six greedy digits and the following stop. This checks consistency within one reply.</p>'
             if check["continuation"] else ""))


def loss_table(q):
    if (q["changes_scores"] is not False or q["release_qualified"] is not False or
        q["documents"]!=1 or q["crosses_measured"]!=0 or q["assisted_only"]["after_natural_stop_comparable"]):
        raise ValueError("changed loss scope")
    g=q["g64_first_digit"]
    a,b=q["k32_birch"],q["k32_boundary"]
    data=[]
    for label,v in [("G64 · Hazel",g),("K32 · Birch",a),("K32 · separator",b)]:
        data.append([label,str(v["index"]),str(v["equal_immediate_history"]),
                     str(len(v["previous_differences"])),str(v["choices"][0]),str(v["choices"][1])])
    stop={r["first_blocks_eight"] for k,r in q["budget"].items() if k.startswith("g64_")}
    if (stop!={23} or a["correct_prior_fields_each"]!=6 or b["correct_prior_fields_each"]!=7):
        raise ValueError("wrong ordered prefix")
    return ('<details><summary>32K · what preceded the two list errors?</summary>'+
            table(["Decision","Index","Equal suffix","Earlier differences","Original ID","Reordered ID"],data,
                  "Zero-based output indices. Both sides use the free replies on one logbook. Equal suffix "
                  "counts matching IDs immediately before the decision.")+
            '<p>Six correct fields preceded the Birch error, and seven preceded the premature stop. Both '
            'orders still requested Birch then Elm at index 42. The first digit differed, 2 versus 7. At '
            'index 48 one reply stopped and the other continued. The earlier answers and the questions '
            'also differed, so matching a suffix cannot isolate the cause.</p>'
            '<p>In all three G64 orders only 40 IDs remained after index 23. Even without any further labels, '
            'six digit groups and their separators needed 41 IDs under the observed grammar. '
            'The separate supplied-space continuation receives no free-answer credit.</p></details>')


def cross_table(name,q,agreement):
    B["cross_check"](q,q["plan_sha256"],q["evidence_sha256"],q["partial"])
    if not q["complete"]:
        return ('<p>Crossed histories stopped after '+str(q["attempts"])+' attempts. No conclusion. '
                +link(name)+'</p>')
    if not agreement or agreement["equal_proposals"]!=49 or agreement["stop"]!=151645:
        raise ValueError("missing history overlap")
    rows=[]
    for label,j in (("Birch","42"),("Separator","48")):
        pair=q["contrasts"][j]
        describe={"question":"Question","supplied_history":"Supplied order","unresolved":"Unresolved"}
        def show(choices):
            return " / ".join(map(str,choices))
        rows.append([label,j,show(pair["own_proposals"]),show(pair["crossed_proposals"]),
                     describe[pair["pattern"]],"Yes" if pair["earlier_stop_proposed"] else "No"])
    return ('<details><summary>32K · exchanging previously emitted answer prefixes</summary>'+
            table(["Choice","Index","Own IDs","Crossed IDs","Pattern","Prior stop"],rows,
                  "Each pair uses the original question first. A prior stop makes the later proposal "
                  "conditional on overriding that stop.")+
            '<p>All 49 common proposals matched the earlier original-history control. The supplied prefixes '
            'can violate the requested order. Neither crossed continuation is a free answer. '
            'No scores change and no additional documents were opened. '+link(name)+'</p></details>')


def known_prefix(name,r,check=None):
    if not r["complete"] or r["failures"]:
        return ('<h3>Answer prefix check stopped</h3><p>No conditional comparison qualifies. '+
                link(name,"Review the interrupted diagnostic")+'</p>')
    out=[]
    for area,title in (("by_role","Every decision"),("after_first_correction","After the first correction")):
        for key,label in (("first_digit","First digit"),("later_digit","Later digits"),
                          ("separator","Separator"),("terminal","Final stop")):
            items=[v[area][key] for v in r["pairs"] if key in v[area]]
            counts=[sum(v[k] for v in items) for k in ("both","g64_only","k32_only","neither")]
            if sum(counts):
                out.append([title,label,*map(str,counts),str(sum(counts))])
    anchors=sum(v["prior_ids_required"] for v in r["rows"])
    return ('<h3>What happens with identical preceding text?</h3>'
            f'<p>Both readers reproduced their own earlier choices across {anchors} checked predictions '
            'before any correction to that reader. Each next prediction used the expected earlier digits '
            'and spaces. The four selected replies had improved in the unassisted screen.</p>'+
            table(["History","Decision","Both correct","G64 only","K32 only","Both wrong","Total"],out,
                  "The second set is a subset after either reader first needed a correction. "
                  "No supplied digit counts as a model prediction.")+history_changes(check)+
            '<p>These conditional choices give no extra credit to free responses and do not establish '
            'speed or identical cache contents. '+link(name,"Inspect each next prediction")+'</p>')


def independent_widths(detail):
    if not detail:
        return ""
    rows=[]
    for key,label in (("screen","Initial"),("repeat","Reverse"),("active","Baseline cache audit"),
                      ("fast","Native K32 vs its reference"),("native","Native widths")):
        audit=detail[key]
        if audit is None:
            continue
        rows.append([label,str(audit["processes"]),str(audit["ids_through_first_stop_or_limit"]),
                     str(audit["ids_after_stop"]),str(audit["active_pairs"])])
    post=sum(x["only_after_stop"] for x in detail["original_pairs"].values())
    early=sum(x["through_stop_or_limit"] for x in detail["original_pairs"].values())
    return ('<details><summary>What the 64-ID comparisons establish</summary>'+
            table(["Completed check","Launches","Through stop or limit","After stop","Active pairs"],rows,
                  "Every prediction is checked against its own precision and input. Repeated launches "
                  "are never additional tasks. Active pairs compare only within the same audit.")+
            f'<p>Of the nine initial G64 and K32 pairs, {post} diverged only after a shared stop and '
            f'{early} differed earlier or without stopping. The cache audits cover separate prompts. '
            'These counts exclude the separate dictionary follow-up.</p></details>')


def matched_questions(info):
    if not info:
        return ""
    labels=(("frozen","Original scoring rule"),("raw_slot","All numeric slots"),
            ("anywhere","Distinct requested codes in the reply"))
    rows=[]
    for key,label in labels:
        a,b,gain,loss=info["all"][key]
        rows.append([label,f"{a} / 16",f"{b} / 16",str(gain),str(loss)])
    docs=info["documents"].values()
    before=sum(doc["g64"]["exact"] for doc in docs)
    after=sum(doc["k32"]["exact"] for doc in docs)
    locations=[]
    for region,total in (("early",6),("middle",4),("late",6)):
        a,b,added,lost=info["regions"][region]["anywhere"]
        locations.append([region.title(),f"{a} / {total}",f"{b} / {total}",str(added),str(lost)])
    return ('<h3>32K · the same two questions, scored three ways</h3>'
            '<p>The two documents in the first-read test are part of the eight-prompt precision study. '
            'The prompt hashes, checkpoint inputs and all 64 original predictions for each question match. '
            'Count each question once. The two experiments used distinct executables.</p>'+
            table(["Through the first stop or limit","G64","K32","Gained","Lost"],rows,
                  "Only the original rule counts toward benchmark accuracy. The other rows diagnose mistakes.")+
            f'<p>Complete answers rose from {before} to {after} of 2. Of the 11 gains under the original rule, '
            'six came from repairing a shift after a seven-digit number. One code moved into the correct slot. '
            'Four requested codes appeared for the first time. The K32 logbook response still stopped after '
            'seven of eight fields, omitting Elm.</p>'
            '<details><summary>Where did new codes appear?</summary>'+
            table(["Record location","G64","K32","New","Lost"],locations,
                  "Location uses the generator’s approximate early, middle and late record positions. "
                  "Each distinct code counts once per reply regardless of order. These small groups cannot "
                  "separate the effects of location, station name, answer order and early stopping.")+
            '<p>'+link("ac-02","First-read evidence")+' · '+link("k32-02","Precision evidence")+'</p></details>')


def control8k(name,r):
    out=['<h3>8K precision and projection controls</h3>']
    old=r["original_delta_pct"]
    out.append(f'<p>One previously scored document. The original K32 first-token change of '
               f'{old["ttft_s"]:+.2f}% and the change to the 64th ID of {old["forced_s"]:+.2f}% '
               'remain on record. The two archived replies ended at the same stop. Each new process '
               'must repeat the entire 64-ID stream for its own key width.</p>')
    t=r["timing_diagnostic"]
    if t is None:
        failure=r["failures"][0]
        out.append(f'<p>Stopped at launch {failure["index"]+1} of 20. '
                   f'{escape(", ".join(failure["codes"]))}. No timing comparison.</p>')
    else:
        rows=[]
        labels={"AB":"G64 · packed vs original","CD":"K32 · packed vs original",
                "AC":"K32 vs G64 · original","BD":"K32 vs G64 · packed","AD":"Packed K32 vs original G64"}
        for label,desc in labels.items():
            c=t["comparisons"][label]["clocks"]
            rows.append([desc,*[f'{c[key]["mean_delta_pct"]:+.2f}%' for key in
                               ("ttft_s","forced_s","entry_to_first_s")]])
        out.append(table(["Candidate vs reference","First ID","64th ID","Entry to first ID"],rows,
                         "Four setup audits precede four balanced timing blocks. Negative values mean less wait. "
                         "Entry starts inside the executable and includes session setup."))
        out.append('<p>'+('Eligible for another 8K test.' if t["warrants_follow_up_8k_only"] else
                         'Hold the packed K32 route.')+' This diagnostic cannot qualify a fresh document.</p>')
    return "".join(out)+'<p>'+link(name)+'</p>'


def natural_state(name,r):
    B["natural_check"](r,r["pin"],r["evidence"],not r["complete"])
    rows=[]
    for n in (8192,32704):
        for arm,caption in (("original","Original"),("current","Optimized")):
            group=r["groups"][f"{n}/{arm}"]
            def average(key):
                total=group["totals_ns"][key]
                return "—" if total is None else f"{total/4e9:.3f}"
            correct=group["correct_launch_ns"]
            outcomes=group["outcomes"]
            rows.append([LENGTH[n],caption,str(group["verified"])+" / 4",average("engine_ttft_ns"),
                         average("prepared_to_visible_ns"),average("launch_to_visible_ns"),
                         str(group["correct_stopped"]),str(outcomes["wrong_stop"]),
                         str(outcomes["capped_wrong"]+outcomes["capped_exact"]),
                         f"{sum(correct)/len(correct)/1e9:.3f}" if correct and group["verified"]==4 else "—"])
    status=("All 16 observations verified." if r["complete"] else
            "Stopped on request "+str(r["failure"]["index"]+1)+". Later requests deferred.")
    return ('<h3>What happens when the reader stops on its own?</h3><p>'+status+
            ' Two existing documents at each length, read in both orders. No history reused.</p>'+
            table(["Length","Reader","Verified","First ID","Ready to text","Launch to text",
                   "Correct stop","Wrong stop","Cap","Launch to correct"],rows,
                  "Means in seconds for complete groups. Launch to correct includes only correct stopped "
                  "answers. A dash means no such measurement.")+
            '<p>These instrumented natural replies check prompt and active cache state. '
            'The four inputs differ from the competitor tasks. Original fresh-read timings remain the '
            'baseline for the 60% goal. '+link(name)+'</p>')


def timed_state(name,r):
    total=B["state_check"](r,r["pin"],r["evidence"],not r["complete"])
    rows=[]
    for x in r["rows"]:
        doc,arm,n,_=x["job"].split("-")
        rows.append([LENGTH[int(n)],doc.title(),arm.title(),wait(x["first_ns"]/1e6),
                     wait(x["visible_ns"]/1e6),wait(x["audit_ns"]/1e6),str(x["matched_ids"])+" / 64",
                     str(x["correct_positions"])+" / 8",f'{x["process"]["sampled_peak_bytes"]/2**30:.2f}'])
    why=r["failure"]
    note=("Stopped at request "+str(total["verified"]+1)+" of eight. "+
          escape(why.get("phase") or ", ".join(why["issues"])).replace("_"," ")+". " if why else "")
    return ('<h3>Does the timed request preserve the entire active cache?</h3>'+
            (table(["Length","Document","Route","First ID","First text","Audit","Matched IDs","Fields","Peak GiB"],
                   rows,"Audit after drain. Field counts preserve the original errors. Each row is one forced stream.") if rows else "")+
            f'<p>{note}{total["predictions"]} predictions in verified streams and {total["pairs"]} complete '
            'cache pairs. The dictionary also has a historical prompt digest. The logbook compares only the two new runs. '
            'One pair per document cannot establish a speedup or authorize automatic routing. '+link(name)+'</p>')


def history_precision(name,r):
    B["history_check"](r,r["plan_sha256"],r["evidence_sha256"],bool(r["failures"]))
    if reference_load_stop(r):
        return reference_stop(name, "Precision on the model’s own reply", r)
    rows=[]
    for t in r["triplets"]:
        a,_,c=[r["cases"][i] for i in t["indices"]]
        diff=c["first_difference_through_stop"]
        stop=c["state"]["stop_index"]
        rows.append([escape(t["name"].title()),f'{a["correct_positions"]} / 8',f'{c["correct_positions"]} / 8',
                     "None" if diff is None else str(diff),"No stop" if stop is None else str(stop),
                     "Yes" if c["exact"] else "No","Pass" if t["accepted"] else "Hold"])
    decision=("All three orders passed." if r["complete"] else
              f'Stopped at request {r["failures"][0]["index"]+1} of nine. '+
              escape(", ".join(r["failures"][0]["codes"]).replace("_"," "))+".")
    return ('<h3>Does precision on the model’s own reply change retrieval?</h3>'+
            (table(["Order","Control","BF16 history","First difference","Stop","Strict","Check"],rows,
                   "Zero-based predictions up to the first stop. No supplied answers.") if rows else "")+
            '<p>'+decision+' The registered window adds 9.84 MiB of history and 10 MiB of diagnostic data. '
            'One seen logbook. No latency or release credit. '+link(name)+'</p>')


def question_precision(name,r):
    B["question_check"](r,r["plan_sha256"],r["evidence_sha256"],bool(r["failures"]))
    rows=[]
    for t in r["triplets"]:
        first,_,result=[r["cases"][i] for i in t["indices"]]
        obs=t["resource_observations"][2]
        c=t["comparison"] or {}
        layer=c.get("first_attention_difference")
        rows.append([escape(t["name"].title()),f'{first["correct_positions"]} / 8',
                     f'{result["correct_positions"]} / 8',"Yes" if result["exact"] else "No",
                     "Unresolved" if layer is None else str(layer),
                     f'{obs["sampled_bytes"]/2**30:.3f}',"Pass" if t["accepted"] else "Hold"])
    decision=("Three orders cleared these checks." if r["complete"] else
              f'Stopped at launch {r["failures"][0]["index"]+1} of nine. '+
              escape(", ".join(r["failures"][0]["codes"]).replace("_"," "))+".")
    return ('<h3>Can the last prompt token read the original question more accurately?</h3>'+
            (table(["Order","Control","BF16 window","Strict","First changed layer","Peak sample GiB","Check"],
                   rows,"K32/V64 in all arms. Only the final query sees 63 previous rows at higher precision.") if rows else "")+
            '<p>'+decision+' The carried payload was set to 9.84 MiB. The process can use more memory. '
            'No supplied answer IDs, new documents or speed credit. '+link(name)+'</p>')


def key_regions(name,r):
    B["regions_check"](r,r["pin"],r["stamp"],bool(r["failures"]))
    rows=[]
    for row in r["runs"]:
        q=row["quality"]
        pairs=[row["versus"][m] for m in ("GG","KK")]
        rows.append([row["mode"],row["case"][-1].upper(),
                     *(str(q["counts"][k]) for k in ("correct","shifted","missing")),
                     str(q["stop_index"]) if q["stop_index"] is not None else "Absent",
                     *("Match" if x["first_through_stop"] is None else str(x["first_through_stop"]) for x in pairs),
                     "Match" if pairs[1]["first_id"] is None else str(pairs[1]["first_id"]),
                     "Hold" if row["failures"] else "Exact" if q["exact_and_stopped"] else "Miss"])
    grid=table(["Mode","Agent","Correct","Shifted","Missing","Stop","Δ GG","Δ KK","Δ KK all 64","Answer"],rows,
               "Four fields per answer. The first two differences count through the stop. "
               "The last includes forced predictions after the stop. Indices start at zero.") if rows else ""
    if r["complete"]:
        wins=[m for m,v in r["mixed"].items() if v["recovered_without_loss"]]
        result=("Both mixed settings reproduced both KK answers." if len(wins)==2 else
                "Only "+wins[0]+" reproduced both KK answers without a loss." if wins else
                "Neither mixed setting reproduced both KK answers without a loss.")
    else:
        result="Stopped at request "+str(1+r["failures"][0]["index"])+". No recovery decision."
        left=len(r["pending"])
        if left:
            result+=(" One request remained unrun." if left==1 else f" {left} requests remained unrun.")
        if r["runs"] and r["runs"][-1]["failures"]:
            q=r["runs"][-1]["quality"]
            if q["counts"]["correct"]==4 and q["stop_id"] is None:
                result+=" All four fields matched on that request, but the model never stopped. The answer failed."
    return ('<h3>Which part of the 32K project needs finer keys?</h3><p>'+result+
            ' The first letter covers 30,660 public tokens. The second covers the private prompt and '
            'generated history. G uses groups of 64 and K uses groups of 32. Values always use groups of 64. '
            'All four modes use the larger physical cache.</p>'+grid+
            '<p>Two known questions on one project, each forced to 64 predictions. Only the prefix through the '
            'first stop counts. Public changes can also alter later representations. '
            'No independent timing, memory saving or release claim. '+link(name)+'</p>')


def choices(name,r):
    B["choice_check"](r,r["plan_sha256"],r["evidence_sha256"],not r["complete"])
    rows=[]
    for pair in r["pairs"]:
        for decision in pair["decisions"]:
            digits=decision["index"]==42
            delta=decision["expected_minus_alternative"]
            winners={17:"2",22:"7",220:"Space",151645:"Stop",151643:"Stop"}
            rows.append([escape(pair["name"].title()),str(decision["index"]),
                         "Correct" if decision["prefix"]=="correct" else "Already wrong",
                         "2 vs 7" if digits else "Space vs 151645",
                         winners[decision["emitted"]],f'{delta["raw"]:+.5g}',
                         str(delta["bf16_steps"]),"—" if digits else
                         f'{decision["space_minus_best_stop"]["raw"]:+.5g} ({decision["best_stop"]})',
                         str(pair["correct_positions"])+" / 8"])
    visible=table(["Order","Index","Earlier output","Expected vs rival","Chosen","Score gap",
                   "BF16 steps","Space vs best stop (ID)","Fields"],rows,
                  "Expected score minus rival. Positive favors the expected choice. Indices start at zero. "
                  "Repeated field counts apply to the whole reply.") if rows else ""
    stop=("Stopped at run "+str(r["failures"][0]["index"]+1)+". " if r["failures"] else "")
    return ('<h3>How close was the model to choosing the right next token?</h3>'+visible+
            '<p>'+stop+'One known document, three question orders. The first comparison checks a digit '
            'in field seven. A leading 2 alone cannot distinguish Birch from Cedar. '
            'The second checks whether to continue to field eight against both stop IDs. Once an earlier digit '
            'is wrong, the later decision has a different context. Scores describe the choice and cannot '
            'establish what caused it. Each verified pair retains the original predictions and active caches. '
            'The pinned observer records selected values and a digest. The exported summary cannot '
            'reconstruct the whole logit vector. No timing credit. '+link(name)+'</p>')


def early_keys(name,r,values=False):
    B["value_check" if values else "early_check"](r,r["plan_sha256"],r["evidence_sha256"],bool(r["failures"]))
    rows=[]
    cases={"sham":"Oak second","original":"Original","exchange":"Elm second"}
    for t in r["triplets"]:
        a,_,b=[r["cases"][i] for i in t["indices"]]
        v=t["comparison"]
        diff="Unchecked" if not v else ("None" if v["first_difference"] is None else str(v["first_difference"]))
        rows.append([cases[t["name"]],f'{a["correct_positions"]} / 8',f'{b["correct_positions"]} / 8',
                     diff,"Unchecked" if not v else ("Yes" if v["same_prefix_to_42"] else "No"),
                     "Yes" if b["exact"] else "No","Pass" if t["accepted"] else "Hold"])
    decision=("All three orders cleared this diagnostic." if r["complete"] else
              "Stopped at launch "+str(r["failures"][0]["index"]+1)+" of nine. "+
              escape(", ".join(r["failures"][0]["codes"]).replace("_"," "))+".")
    intro='<h3>Does preserving the last 64 prompt keys help?</h3>'
    if values:
        status=("The first value comparison passed its control checks." if r["sham_comparable"] else
                "No comparable value result was obtained.")
        intro=('<h3>Does preserving the last 64 prompt values help?</h3>'+
               '<p>The preceding key-only trial did not recover Birch. '+status+
               ' The window, grouped keys and prompt attention remain fixed.</p>')
    return (intro+
            (table(["Order","K32","BF16 tail","First change","Same before 42","Strict","Decision"],rows,
                   "The question and decoder limits stay fixed. A different history before index 42 prevents "
                   "attribution to the seventh field alone. Changes after a stop earn no credit.") if rows else "")+
            '<p>'+decision+' One previously seen document. No timing or deployment credit. '+
            link(name,"Inspect all attempts and pending work")+'</p>')


def order_guard(d):
    both=d["ordered"]
    g=both["profiles"]["g64"]
    k=both["profiles"]["k32"]
    labels=[("original","Original"),("exchange","Exchange"),("sham","Sham")]
    if (both["documents"]!=1 or both["questions"]!=3 or both["order_effect"]!="inconclusive" or
            d["release_qualified"] or d["changes_scores"]):
        raise ValueError("order coverage or authority")
    output=[]
    for profile,arm in (("G64",g),("K32",k)):
        records=arm["rows"]
        same=sorted(set.intersection(*(set(records[key]["correct"]) for key,_ in labels)))
        if (same!=arm["all_three"] or any(records[key]["slots"]!=len(records[key]["correct"]) for key,_ in labels)
                or [records[j]["slots"] for j,_ in labels]!=([4,4,4] if profile=="G64" else [7,8,6])):
            raise ValueError("wrong cross-order positions")
        output.append([profile,*(str(records[j]["slots"])+" / 8" for j,_ in labels),
                       ", ".join(map(escape,same))])
    if (g["all_three"]!=["Oak","Pine"] or [k["rows"][j]["single_deletion"] for j,_ in labels]!=["Elm",None,"Birch"]
            or [g["rows"][j]["sixth"]["start"] for j,_ in labels]!=[59,59,58]):
        raise ValueError("unexpected omission pattern")
    return ('<h3>Which fields survived every order?</h3>'+
            table(["Profile",*(title for _,title in labels),"Correct in all three"],output,
                  "The same eight fields on one document. Each score uses the original requested positions.")+
            '<p>G64 kept the same total while the fields it got right changed. Starting the sixth code '
            'one token earlier left space for all six digits in the sham order. K32 omitted Elm in the '
            'original list. In the sham order removing Birch alone reproduces the output, which puts '
            'Elm one place early. Both wrong slots still count. The order effects remain inconclusive.</p>')


def order_attribution(detail):
    rows=[]
    for key in ("g64","k32"):
        p=detail["by_arm"][key]
        cases=p["cases"]
        if (detail["ordered_documents"]!=1 or set(cases)!={"original","exchange","sham"} or
                p["orders"]!=3 or p["fields"]!=24 or p["order_pattern"]!="inconclusive" or
                any(p[k]!=sum(v[k] for v in cases.values()) for k in
                    ("correct_slots","present_anywhere","strict","eligible")) or
                any((v["schema"] is not None)!=(name=="original") for name,v in cases.items())):
            raise ValueError("unassisted order totals or controls changed")
        rows.append([key.upper(),f'{p["correct_slots"]} / 24',f'{p["present_anywhere"]} / 24',
                     f'{p["strict"]} / 3',f'{p["eligible"]} / 3'])
    cases=detail["by_arm"]["k32"]["cases"]
    original,sham=cases["original"],cases["sham"]
    if (original["stop_index"]!=48 or sham["stop_index"]!=48 or
            not original["schema"]["recovered"] or not original["schema"]["strict"] or
            original["schema"]["first_change"]!=48 or sham["first_wrong_prefix_id_index"]!=42 or
            sham["slots"][6]["requested"]!="Birch" or sham["slots"][6]["emitted_source"]!="Elm" or
            any(p["remaining_strict_opportunities"] for p in detail["by_arm"].values())):
        raise ValueError("one-space bound changed")
    return ('<h3>Which omissions could a space repair?</h3>'+
            table(["Profile","Correct slot","Present anywhere","Strict lists","Eligible stops"],rows,
                  "One seen document, three question orders. All scores here are unassisted. "
                  "A complete code counts once per question even if repeated.")+
            '<p>Both short K32 lists stopped at index 48. The original seven fields were correct. '
            'In a separate assisted run one space let the model finish the list. With Oak second, '
            'the first wrong digit was already at index 42. Elm took Birch’s place. '
            'Any continuation that keeps those seven fields must fail the strict list. '
            'No assisted run was made for that order. Indices start at zero. '+
            link("schema-01","Inspect the separate assisted result")+'</p>')


def answer_service_rows(review):
    if review["timing_eligible"] or review["release_qualified"]:
        raise ValueError("unsupported scorecard claim")
    rows=[]
    for label,group in (("Shared","sharedk32"),("Reversed","receiver"),("Fused trial","sharedpacked")):
        entry=review["k32_service"][group]
        if entry is None:
            continue
        for arm,log in sorted(entry["arms"].items()):
            row=[label+" · "+arm]
            for policy in ("natural","forced"):
                count=log.get(policy)
                if count and count["correct_stop"]!=count["turns"]:
                    raise ValueError("lost completed K32 answer")
                row.append(f'{count["correct_stop"]} / {count["turns"]}' if count else "—")
            row.extend(str(log["aborted"].get(k,0)) for k in ("cancelled_ids","deferred","retries"))
            rows.append(row)
    return (table(["K32 path","Natural","Forced","Cancelled IDs","Deferrals","Retries"],rows,
                  "Correct through stop. Count retries once and exclude cancelled prefixes from answer credit. "
                  "Forced predictions after the first stop earn no credit.") if rows else
            '<p>No complete K32 shared condition has qualified for this comparison.</p>')


def matched_shared(old,new,audit):
    if len(old["runs"])!=14 or len(new["runs"])!=14 or any(
            (a["command"][:1]+a["command"][2:])!=(b["command"][:1]+b["command"][2:])
            for a,b in zip(old["runs"],new["runs"])):
        raise ValueError("shared workload mismatch")
    standard=audit["g64"]["c-smoke-32704-01"]
    changed=audit["k32_service"]["sharedk32"]["arms"]["stock"]
    rows=[]
    for name,study,result in (("G64",old,standard),("K32",new,changed)):
        natural=result["natural"]
        controls=[result["natural/"+t+"/alone"] for t in ("agent_a","agent_b","chat_short")]
        all_turns=natural["turns"]
        correct=natural["correct_stop"]
        loaded=all_turns-sum(z["turns"] for z in controls)
        success=correct-sum(z["correct_stop"] for z in controls)
        hits=[(sum(n["correct_stop"] for k,n in result.items() if k.startswith("natural/"+task+"/")),
               sum(n["turns"] for k,n in result.items() if k.startswith("natural/"+task+"/")))
              for task in ("agent_a","agent_b","chat_short")]
        if all_turns!=21 or loaded!=18 or sum(x for x,_ in hits)!=correct or any(n!=7 for _,n in hits):
            raise ValueError("shared turn scope")
        rows.append([name,*[f'{x} / {n}' for x,n in hits],f'{success} / {loaded}',f'{correct} / {all_turns}',
                     f'{max(r["retained"] for r in study["runs"])/2**20:,.2f}',
                     f'{study["summary"]["max_admission"]/2**20:,.2f}'])
    return (table(["Keys","A","B","Chat","Loaded only","All natural","Retained MiB","With reserve MiB"],
                  rows,"Same 14 commands per profile. The first three answer columns include the idle controls. "
                  "Only natural replies through stop count. Peak cache capacity is separate from process memory.")+
            '<p>All seven extra successes repeat one question. A reads first in both profiles. The private '
            'chat always starts separately. The forced controls and wider G64 history are shown separately.</p>')


def answer_service(bank):
    reader=runpy.run_path(str(HERE.parent/"ProjectSharedAnswers/review.py"))
    links={}
    for kind,key in (("shared-k32","shared"),("receiver","receiver"),("shared-packed","packed")):
        ok=[(name,r) for name,(k,_,r) in bank.items() if k==kind and r["complete"]]
        if len(ok)>1:
            raise ValueError("ambiguous shared answer control")
        if ok:
            name,r=ok[0]
            if not B["NAME"].fullmatch(name) or r["failures"] or not r["contract_verified"]:
                raise ValueError("unsafe shared answer evidence")
            links[key]=(ROOT/"evidence"/name/"data",r["pin"],r["stamp"])
    audit=reader["review"](**links)
    paired=""
    if "shared" in links:
        name=links["shared"][0].parent.name
        paired=matched_shared(bank["c-smoke-32704-01"][2],bank[name][2],audit)
    rows=[]
    for name,label in (("agent_a","Agent A"),("agent_b","Agent B"),("chat_short","Private chat")):
        row=[label]
        for policy in ("natural","forced"):
            c=audit["g64_by_task"][policy][name]
            row.append(f'{c["correct_stop"]} / {c["turns"]}')
        natural=audit["g64_by_task"]["natural"][name]
        row.extend(str(natural[k]) for k in ("prefix_hits","empty_last_slots","absent_final_codes"))
        rows.append(row)
    return ('<details><summary>32K · did the last code disappear?</summary>'+paired+
            table(["G64","Natural","Forced","Prefix hits","Last slot empty","Last code absent"],rows,
                  "Correct answers through stop on three repeated requests. The last three columns cover natural "
                  "replies only. These counts include controls, shared service and interruptions.")+
            '<p>Agent A mistyped the first code, omitted the middle one and gave the last two one position early. '
            'Both standalone K32 agent answers were correct, with first tokens 0.453 s and 0.693 s later. '
            'K32 ran first in both pairs. The separate logbook test still has two misses across three question orders.</p>'+
            answer_service_rows(audit)+'<p>See the '+link("k32-02","precision controls")+', '+
            link("c-smoke-32704-01","sharing controls")+', '+link("w-screen-32704-01","warm trials")+
            ' and '+link("transfer-32704-01","handoff trials")+'.</p></details>')


def cache_crossover(r):
    if not r:
        return ""
    if (r["release_qualified"] is not False or r["timing_eligible"] is not False or
        (r["matched_g64_ids"],r["fields"],r["prompts"])!=(512,48,8) or
        (r["k32_bf16_same_through_stop"],r["k32_bf16_same_forced"])!=(6,3)):
        raise ValueError("changed precision crossover")
    delta=[(v["name"],v["bf16_gained"],v["bf16_lost"]) for v in r["questions"]
           if v["bf16_gained"] or v["bf16_lost"]]
    if delta!=[("archive_logbook",["Elm"],[]),("held_out_dictionary",[],["Maple","Elm"])]:
        raise ValueError("changed field exchange")
    rows=[]
    for key,label,count,exact in (("g64","G64",28,4),("k32","K32 / V64",47,7),("bf16","BF16",46,7)):
        item=r["profiles"][key]
        if (item["correct_positions"], item["exact"], item["correct_stopped"])!=(count,exact,exact):
            raise ValueError("changed strict score")
        rows.append([label,f'{count}/48',f'{exact}/8',f'{item["stopped"]}/8',
                     f'{item["allocated_bytes"]/2**20:,.1f} MiB',f'{item["sampled_peak_bytes"]/2**30:.2f} GiB'])
    for key,ids in (("g64",[21,28,7]),("k32",[28,28,7])):
        fresh=r["fresh_natural"][key]
        if [fresh[k]["through_stop"] for k in ("agent_a","agent_b","chat_short")]!=ids:
            raise ValueError("changed natural stop controls")
    return ('<details><summary>32K · Why did two caches tie at 7/8?</summary>'+
            table(["Cache","Fields","Exact with stop","Stopped","KV allocation","Peak sample"],rows,
                  "Eight known prompts. The original G64 controls matched on all 512 predictions. "
                  "The samples come from separate runs.")+
            '<p>BF16 recovered Elm on the original logbook but lost Maple and Elm on a dictionary '
            'that K32 answered correctly. Its peak also exceeded 12 GiB. Keep K32 under test. '
            'These observations provide no BF16 result for a reordered question.</p>'
            '<p>K32 and BF16 matched through the first stop on six of eight prompts and across all '
            '64 predictions on three. Six independent runs of A, B and a short private chat matched '
            'their own G64 or K32 controls through the stop. Those six exclude the logbook. '
            +link("k32-02","K32 records")+'</p></details>')


def precision_controls(bank):
    module=runpy.run_path(str(HERE.parent/"ProjectPrecisionJoin/review.py"))
    check=module["review"](bank)
    if any(check[k] for k in ("historical_state_observed","release_qualified","eligible_for_unseen",
                              "timing_eligible")):
        raise ValueError("precision controls overclaim")
    if not check["planned"]:
        return ""
    rows=[]
    for kind,title in zip(module["STUDIES"],("Keys","Values","Questions","Generated history"),strict=True):
        item=check["studies"][kind]
        if item["status"]=="absent":
            continue
        fail=item["first_failure"]
        cause=('Run '+str(fail["index"]+1)+' · '+escape(", ".join(fail["codes"]))) if fail else "—"
        cells=[escape(entry["status"].replace("_"," ")) for entry in item["pairs"]]
        rows.append([link(item["study"],title),*cells,cause])
    issues="".join("<li>"+escape(x["study"]+" · "+x["question"]+" · "+", ".join(x["snapshots"]))+
                   "</li>" for x in check["unexplained"])
    detail=('<p>Unexplained active-state differences</p><ul>'+issues+'</ul>') if issues else ""
    return ('<details><summary>Do identical controls retain the same 32K state?</summary>'+
            f'<p>{check["matched"]} of {check["compared"]} comparable controls match. '
            f'{check["unavailable"]} of {check["planned"]} planned comparisons are unavailable. '
            'Each row uses the same document. A failed intervention can still have matching controls.</p>'+
            table(["Study","Sham","Original","Exchange","First failure"],rows,
                  "The ordinary K32 controls must agree with the instrumented reader before comparing builds.")+
            detail+'<p>Each match covers the prompt, 64 predictions, first stop and state after prefill '
            'and after 63 appends. The last snapshot includes forced predictions after the visible reply. '
            'The original order study supplied scores and IDs only. No improvement is credited.</p></details>')


def precision_decision(bank):
    """Keep the first unassisted score separate from answers after interventions."""
    ledger=runpy.run_path(str(HERE.parent/"ProjectPrecisionDecision/review.py"))["review"](bank)
    head=ledger["screen"]
    rows=[]
    total=[0]*6
    for scope,item in head["long_classes"].items():
        nums=[item["requests"],item["requested_fields"],item["frozen"]["gained"],
              item["frozen"]["lost"],item["anywhere"]["gained"],item["anywhere"]["lost"]]
        total=[a+b for a,b in zip(total,nums,strict=True)]
        rows.append([scope.capitalize(),*map(str,nums)])
    rows.append(["Total",*map(str,total)])
    rule=ledger["decision"]
    status="Ready for independent review" if rule["confirmation_ready"] else "Confirmation on hold"
    seen=head["by_size"]["32704"]
    reasons="".join("<li>"+escape(s)+"</li>" for s in rule["blockers"])
    if reasons:
        reasons="<ul>"+reasons+"</ul>"
    paired=ledger["panel"]
    decisions=[]
    for key,item in paired.items():
        decisions.append(link(key,("Stopped on a failed check" if item["failures"] else
                         "Passed" if item["qualifies_diagnostic"] else "Held")+" · "+key))
    trials=", ".join(decisions) if decisions else "No paired result has been verified."
    return ('<details><summary>32K precision · '+status+'</summary>'
            f'<p>Of {total[1]} requested fields, the original cache placed {seen["fields"][0]} correctly '
            f'and the narrower key groups placed {seen["fields"][1]} correctly. Entire correct answers '
            f'increased from {seen["exact"][0]} to {seen["exact"][1]} across {total[0]} requests. '
            'These requests include repeated material.</p>'+
            table(["Task","Requests","Fields","In place +","In place −","Present +","Present −"],rows,
                  "Field changes on the original requests",chosen=len(rows)-1)+
            f'<p>Only {total[4]} requested codes appeared in a reply that previously omitted them. '
            'A code already present in another slot can improve the official score when it moves. '
            'The two counts overlap. Only the original slot and format rules award points. '
            'Other request orders, supplied histories and assisted stops add no credit.</p>'
            f'<p>Across both lengths, {head["through_stop_same"]} of {len(head["rows"])} pairs agreed '
            f'through the normal stop or cap. All 64 IDs agreed in {head["forced_equal"]} pairs.</p>'
            '<p>Paired order checks on previously seen records · '+trials+'</p>'+
            reasons+'<p>'+link("k32-02","Original precision results")+
            ' · A timing or quality failure stays in the decision even if a later variant improves.</p></details>')


def shared_retrieval(bank):
    review=runpy.run_path(str(HERE.parent/"ProjectSharedAttribution/review.py"))["review"]
    audit=review(bank)
    pair=audit["standalone_forced"]
    cancel=audit["cancellation"]["k32"]
    if (audit["release_qualified"] or audit["timing_eligible"] or audit["reversed_g64_pair"] is not None
            or not cancel["same_first_four"] or cancel["aborted_state_observed"]
            or cancel["verified_distinguishing_field"]!="private"):
        raise ValueError("unsupported private receiver claim")
    rows=[]
    for key,label in (("g64","G64"),("k32","K32")):
        p=pair["per_profile"][key]
        rows.append([label,f'{p["distinct_facts_present"]} / {pair["distinct_facts"]}',
                     f'{p["role_fields_present"]} / {pair["role_fields"]}',
                     f'{p["role_fields_positional"]} / {pair["role_fields"]}',
                     f'{p["exact_stopped"]} / {pair["requests"]}'])
    studies=[]
    for key,label in (("shared","Forward"),("receiver","Reversed"),("packed","Packed")):
        seal=audit["sealed"][key]
        if seal["status"]=="complete":
            text=link(seal["name"],"Verified")
        else:
            text="Pending" if seal["status"]=="not_supplied" else "Held"
        for failure in seal.get("terminal",[]):
            text+=" · "+link(failure["name"],"Stopped at index "+str(failure["failed_index"]))
        studies.append([label,text])
    note=""
    if audit["natural_both_correct_forward"] is True:
        note+=" Both agents answered correctly in the verified forward K32 trials with natural stops."
    if audit["natural_both_correct_both_directions"] is True:
        note+=" Both agents also passed in reverse order on K32. Only K32 has this reversal."
    return ('<details><summary>Shared 32K project · Did each agent receive the facts?</summary>'+
            table(["Cache","Found across both","Found per request","In the right slot","Correct through stop"],
                  rows,"One project. Two requests share three facts and have one private field each.")+
            '<p>Both cache settings produced all five distinct facts across the two replies. '
            'G64 supplied the early and middle codes only to agent B. K32 supplied both to A as well '
            'and put its other two fields in place. This table uses independent runs through the first stop. '
            'Repeating them with sharing adds no new questions.</p>'+
            table(["Shared execution","Evidence"],studies,"K32 service checks. Count each retry once.")+
            '<p>In the two K32 controls the first four IDs match. The first private difference appears at '
            f'delivery {cancel["first_distinguishing_delivery"]}. Delivery {cancel["first_callback_after_feedback"]} '
            'is the first point after that digit has been fed back. A four-ID cancellation tests rollback '
            'before the replies diverge. It cannot prove erasure of the cancelled state.'+note+'</p></details>')


def recall_view(name,r):
    return runpy.run_path(str(B["SRC"]/"ProjectRecallReadback/check.py"))["view"](name,r,link,table)


def reference_load_stop(r):
    return (not r["complete"] and not r["triplets"] and len(r["cases"])==1 and
            r["cases"][0].get("mode")=="reference" and
            r["cases"][0].get("phase")=="collect" and "token_ids" not in r["cases"][0] and
            r["failures"]==[dict(index=0,codes=["load"])])


def reference_stop(name,subject,r):
    return ("<h3>32K · "+escape(subject)+"</h3>"
            "<p>The prelaunch load check stopped the first control. "
            "No prediction, accuracy score or timing was recorded. "
            f'{len(r["pending"])} later requests stayed unrun. '+link(name)+"</p>")


def older_keys(name,r,values=False):
    subject="values" if values else "keys"
    B["older_check"](r,r["plan_sha256"],r["evidence_sha256"],not r["complete"])
    if values and reference_load_stop(r):
        return reference_stop(name,"Older prompt values",r)
    rows=[]
    for a in r["cases"]:
        mode={"reference":"Regular K32","shadow":"Shadow","bf16":"Older BF16 "+subject}[a["mode"]]
        issue=", ".join(escape(x.replace("_"," ")) for x in a["failures"])
        if "token_ids" not in a:
            rows.append([mode,"—","—","—","—",issue])
            continue
        c=a.get("comparison")
        first="—" if not c or c["first_difference"] is None else str(c["first_difference"])
        cut="Reference" if not c else (str(c["changed_cut_planes"])+"/240" if c["comparable_cut"] else "Confounded")
        stop=a["state"]["stop_index"]
        rows.append([mode,f'{a["correct_positions"]}/8',"None" if stop is None else str(stop),first,cut,
                     issue or ("Exact" if a["exact"] else "Reproduced miss")])
    result="Sham recovered" if r["complete"] else "Stopped at first failed check"
    return ('<details><summary>32K · Older prompt '+subject+' · '+result+'</summary>'+
            table(["Path","Fields","Stop index","First change","Changed cut planes","Outcome"],rows,
                  "One seen question. Only IDs before the first stop score. Indices start at zero.")+
            f'<p>{len(rows)} of 3 attempts. Each instrumented process maps 382.5 MiB of {subject} and '
            '5.90625 MiB of witness data from prefill through verification. The mapping ends with the request. '
            'The 2,489.03125 MiB charge includes the chat reserve and workspace allowances. '
            'It cannot bound every process transient.</p>'
            '<p>The cut rehashes 32,746 rows of the final cache. Its first 42 generated inputs must match. '
            'A correction at 42 changes the history by 48, so a later stop does not independently identify '
            'a stopping mechanism. No speed, release or unseen credit. '+link(name)+'</p></details>')


def layer_history(name,r):
    B["layer_check"](r,r["plan_sha256"],r["evidence_sha256"],not r["complete"])
    rows=[]
    for a in r["cases"]:
        label={"held_out_dictionary":"Second dictionary","sham":"Sham","exchange":"Exchange",
               "original":"Original"}[a["name"]]
        mode={"reference":"Stock","rounded":"Rounded control","bf16":"BF16 history"}[a["mode"]]
        note=", ".join("whole-answer check failed" if t=="incomplete_or_changed_format"
                       else escape(t.replace("_"," ")) for t in a["failures"])
        if "token_ids" not in a:
            rows.append([label,mode,"—","—","—",note])
            continue
        z=a["state"]
        cmp=a.get("comparison")
        change=str(cmp["prefill"]["different_planes"]) if cmp else "Reference"
        rows.append([label,mode,str(a["correct_positions"])+"/8","Yes" if a["exact"] and a["stop"] else "No",
                     change,note or ("Pass" if cmp else "Scored")])
    outcome="All four questions passed" if r["complete"] else "Stopped at the first failed check"
    return ('<details><summary>32K · unrounded history one layer at a time · '+outcome+'</summary>'+
            table(["Question","Path","Fields","Exact + stop","Changed prompt planes","Check"],rows,
                  "Each control must match all 64 predictions and all active planes at both boundaries. "
                  "The BF16 variant may change internal state. Its answer must retain every field and "
                  "finish in the requested order.")+
            f'<p>{len(rows)} of 12 planned processes. The unassisted schedule covers two previously scored documents. '
            'The original scores stay in the comparison. No speed or release decision follows. '+link(name)+'</p></details>')


def fitted_outcomes(doc):
    """Count one reply per question and mode after the original replay."""
    v=runpy.run_path(str(HERE.parent/"ProjectRecoveryPanels/check.py"))
    gate=v["validate"]("fit-trial",doc,doc["plan_sha256"],doc["evidence_sha256"],not doc["complete"])
    if gate["status"]!="complete":
        raise ValueError("incomplete coefficient panel")
    rows=doc["cases"]
    if (doc["assisted"] or doc["supplied_history"] or doc["timing_eligible"] or doc["eligible_for_unseen"]
            or doc["release_qualified"] or len(rows)!=12 or doc["documents_planned"]!=2):
        raise ValueError("different question scope")
    counts=[]
    fitted=rows[2::3]
    for i,mode in enumerate(("off","shadow","fit")):
        batch=rows[i::3]
        exact=fields=literal=anywhere=0
        for x in batch:
            state=x["state"]
            slots=list(x["slots"].values())
            if (x["mode"]!=mode or len(slots)!=8 or x["token_ids"][state["stop_index"]]!=151645 or
                    state["prompt_rows"]!=32704 or state["final_rows"]!=32767 or
                    state["active_bytes"]!=32767*48640 or state["witness_bytes"]!=32768 or
                    i and sum(state["outcomes"])!=41859840):
                raise ValueError("changed cache or answers")
            exact+=int(x["exact"])
            fields+=sum(y["official"] for y in slots)
            literal+=sum(y["raw_slot"] for y in slots)
            anywhere+=sum(y["anywhere"] for y in slots)
        counts.append((exact,fields,literal,anywhere))
    for a,b,c in zip(rows[::3],rows[1::3],fitted):
        if (a["token_ids"]!=b["token_ids"] or not a["name"]==b["name"]==c["name"] or
                any(a["state"][k]!=b["state"][k] or a["state"][k]==c["state"][k]
                    for k in ("prefill_sha256","final_sha256"))):
            raise ValueError("changed shadow or missing fit effect")
    def render(metric,title,denominator):
        return bars(title,[(label,x[metric]) for x,label in zip(counts,("Original K32","Shadow","Fitted K32"))],
                    lambda n:f"{n}/{denominator}",2)
    changed=[r for r in fitted if r["quality"]["strict_gain"]]
    kept=len(fitted)-len(changed)
    words=sum(x["state"]["selected"] for x in fitted)
    total=sum(sum(x["state"]["outcomes"]) for x in fitted)
    peak=max(x["peak_bytes"] for x in rows)/2**30
    missed=sum(x["exit_misses"] for x in rows)
    extra=max(x["state"]["metal_high"] for x in rows)
    late=sum(x["state"]["first_difference"] is not None and
             x["state"]["first_difference"]>x["state"]["stop_index"] for x in fitted)
    return ('<div class="panel"><h3>What changed in the 32K key cache?</h3>'
            '<p>All three modes use the same four-bit key format. Shadow computes new scales and offsets '
            'but keeps the original values. The fitted reader applies them while reading the prompt. '
            'Each question starts fresh, with no answer history supplied.</p>'
            '<div class="flex">'+render(0,"Exact answers through the first stop",4)+
            render(1,"Correct fields in the original order",32)+'</div>'
            f'<p>The fitted reader recovered {len(changed)} full answers and kept {kept}. '
            f'Literal positions went from {counts[0][2]}/32 to {counts[2][2]}/32. Codes found anywhere went '
            f'from {counts[0][3]}/32 to {counts[2][3]}/32. The same logbook appears in three question orders. '
            'The fourth question uses a second document. The shadow controls reproduced all 256 predictions '
            'and both active-state checks per question. The fitted states changed on all four. '
            f'In {late} of the preserved replies the first difference occurred after the stop.</p>'
            f'<p class="caption">Across the four fitted readers, {100*words/total:.2f}% of key groups used new '
            f'coefficients. The cache pitch stayed at 48,640 bytes per row. The largest total for the seven '
            f'Metal buffers was {extra:,} bytes. Peak sampled memory was {peak:.3f} GiB across all modes. '
            f'Across twelve runs, possible missed exit polls totaled {missed}. The forced 64-token checks '
            'cannot establish a latency change or accuracy on unseen questions.</p></div>')


def fit_operand_view(name,doc):
    order={"prefill_one_round":"one final BF16 rounding",
           "prefill_split_round":"BF16 rounding after the product and after the addition"}[doc["prefill_order"]]
    return ('<details><summary>How did MLX round these 4-bit keys?</summary>'
            '<p>The synthetic history matched '+order+'. The check covered 6,144 MLX words and '
            '12,288 native key words across the original, shadow and fitted paths. The shadow '
            'left all coefficients intact. The fit changed 31 of 64 groups while preserving '
            'the packed codes. Both native attention kernels matched the scalar calculation.</p>'
            '<p>No model or question was used. These measurements cannot establish a retrieval '
            'gain, speedup or permission to reuse a fitted cache. '+link(name,"Check the arithmetic")+'</p></details>')


def field_stability(bank):
    path=HERE.parent/"ProjectFieldStability"
    v=runpy.run_path(str(path/"review.py"))
    parents=v["INDEX"]|v["DIAGNOSTICS"]
    if not parents.keys()<=bank.keys():
        return ""
    for name,pin in parents.items():
        ix=checked(ROOT/"evidence"/name/"index.json",pin)
        k,_,full=bank[name]
        if k!=ix["study"]["kind"] or B["receipt"](B["encode"](full))!=ix["report_sha256"]:
            raise ValueError("field study parent mismatch")
    r=v["review"](ROOT.parent)
    if (B["encode"](r)!=B["encode"](checked(path/"report.json",
            "34aa46880833f0e9672d611a67a803f2bb50dfb39ed37f38ad7b824b839b8240"))
            or r["complete_seen_no_loss_improvements_vs_g64"]!=["K32"]
            or any(r[k] for k in ("release_qualified","eligible_for_unseen","timing_eligible"))):
        raise ValueError("invalid field audit")
    rows=[]
    for key,label in (("G64","K64 / V64"),("K32","K32 / V64"),("G32","K32 / V32"),("BF16","BF16")):
        d=r["policies"][key]
        if (d["core_fields"],d["core_answers"])!=(48,8):
            raise ValueError("partial field comparison")
        a=r["original_logbook"][key]
        rows.append([label,f'{d["core_right"]}/48',f'{d["core_strict_stopped"]}/8',
                     escape(a["seventh_source"] or "Absent"),escape(a["eighth_source"] or "Absent"),
                     str(a["stop_index"]) if a["stop_index"] is not None else "At cap"])
    return ('<details><summary>Same 47 fields, different answers at 32K</summary>'
            '<p>K32 / V64 got seven answers exactly right. K32 / V32 got five. '
            'Changing value groups brought back Elm, but the model had already repeated '
            'Cedar in place of Birch. The first different digit came at index 43, '
            'before the earlier stop at 48. Two other replies included all four requested '
            'codes and still failed the exact format and stop check.</p>'+
            table(["Cache","Correct fields","Exact replies","Slot 7","Slot 8","Stop index"],rows,
                  "Eight previously scored questions. The last three columns describe the original logbook. "
                  "Indices start at zero. A repeated code keeps its source name.",chosen=1)+
            '<p>Of 68 archived streams, only 43 prompt and profile combinations were distinct. '
            'Two order variations on one document are separate diagnostics. Only K32 / V64 '
            'improved on the original while keeping its successes across all measured orders. '
            'No profile solved every question. Keep the original reader as the fallback. '+
            link("order-01","Compare question orders")+' · '+
            link("choice-01","Inspect the observed decisions at 42 and 48")+'</p></details>')


def stop_comparison():
    r=runpy.run_path(str(HERE.parent/"ProjectDigitAudit/review.py"))["published"]()
    stop=r["stop_48"]
    if (r["free"]["first_difference"]!=43 or stop["preceding_differences"]!=[43,44,45,46]
        or stop["same_history"] or stop["g32_margin"] is not None or r["free"]["exact_answers"]!=0
        or not r["separate_free_bf16"]["matches_assisted_through_stop"]):
        raise ValueError("historical continuation changed")
    rows=[]
    for name,arm in (("K32 / V64",r["anchors"]["k32"]),("K32 / V32",r["anchors"]["g32"]),
                     ("BF16 · separate free run",r["separate_free_bf16"]["result"]),
                     ("K32 / V64 · supplied space",r["assisted_only"]["result"])):
        rows.append([name,*[escape(x or "Absent") for x in arm["last_two_sources"]],
                     str(arm["stop_index"]),f'{arm["correct_slots"]}/8'])
    gap=stop["k32"]
    return ('<details><summary>The missing last answer and the repeated digit</summary>'+
            table(["Reader","Seventh field","Eighth field","Stop index","Fields"],rows,
                  "Original 32K question. Only the first three rows are unassisted.")+
            f'<p>At index 48, K32 / V64 ranked stop above space by {gap["raw_gap"]:g} logit units '
            f'({gap["bf16_steps"]} BF16 steps). K32 / V32 had already changed four predictions '
            'at indices 43–46. We do not know how it would have continued after a correct Birch. '
            'The separate BF16 run continued freely after the same 48 correct IDs. Its reply agreed '
            'with the assisted answer through stop 55. The supplied space earns no free-answer credit. '+
            link("choice-01","Stop evidence")+' · '+link("schema-01","Assisted evidence")+'</p></details>')


def digit_view(name,r):
    runpy.run_path(str(HERE.parent/"ProjectDigitChoice/catalog_check.py"))["validate"](
        r,r["plan_sha256"],r["evidence_sha256"],not r["complete"])
    head='<h3>The first differing digit at 32K</h3>'
    if not r["complete"]:
        return (head+f'<p>Stopped at attempt {len(r["cases"])} of four. '
                'No paired margin is available. '+link(name,"Inspect the failure")+'</p>')
    rows=[]
    for arm,case in zip(("K32 / V64","K32 / V32"),r["cases"][1::2]):
        d=case["decision"]
        gap=d["birch_minus_cedar"]
        rows.append([arm,"Birch" if d["emitted"]==23 else "Cedar",
                     f'{gap["raw"]:+g}',f'{gap["steps"]:+d}',str(d["winner_minus_runner_up"]["steps"])])
    near=len(r["contrast"]["near_tie_profiles"])
    finding=("Neither profile placed the two digits within one BF16 step.",
             "One profile placed the two digits within one BF16 step.",
             "Both profiles placed the two digits within one BF16 step.")[near]
    return (head+table(["Profile","Chosen digit source","Birch − Cedar","Signed BF16 steps",
                        "Steps above runner-up"],rows,
                       "Raw scores at index 43 after 43 identical free predictions. Positive favors Birch.")+
            '<p>'+finding+' '
            'Each observer preserved its own control’s 64 IDs and both 240-plane snapshots. '
            'Both unassisted replies still scored 7/8 on this question. This check measures no speed gain. '+
            link(name)+'</p>')


def quality(bank):
    out = [raw_fields(bank)]
    if {"ac-02","k32-02","fast-k32-02","order-01","c-smoke-32704-01","sharedk32-32704-01","rc-32704-01"}<=set(bank):
        strict=runpy.run_path(str(B["SRC"]/"ProjectStrictAttribution/panel.py"))
        out.append(strict["display"](strict["snapshot"](),table))
    out.append(field_stability(bank))
    if {"choice-01","order-01","schema-01"}<=set(bank):
        out.append(stop_comparison())
    if "k32-02" in bank:
        out.append(precision_decision(bank))
        out.append(cache_crossover(bank["k32-02"][1].get("crossover")))
    if {"choice-01","order-01"}<=set(bank):
        out.append(precision_controls(bank))
    if {"k32-02","c-smoke-32704-01","w-screen-32704-01","transfer-32704-01","order-01"}<=set(bank):
        out.append(answer_service(bank))
        if "p-packed-32704-02" in bank:
            out.append(shared_retrieval(bank))
    out.append('<details><summary>Question-only intervention · retired</summary>'
               '<p>The first dictionary miss persisted and the ninth request changed a previously wrong '
               'Elm response into another wrong response. The next launch stopped during a resource check. '
               'Only four pairs completed. These observations receive no timing or accuracy credit. '
               '<a href="exclusions.json">See the excluded launch record</a>.</p></details>')
    if "k32-02" in bank:
        out.append(matched_questions(bank["k32-02"][1].get("matched_questions")))
        out.append(independent_widths(bank["k32-02"][1].get("width_check")))
    for name,(kind,s,r) in bank.items():
        if kind=="combined" and r["profile"]=="smoke":
            n = r["n"]
            answers = []
            for job in r["runs"][3:6]:
                key,item = next(iter(job["tasks"].items()))
                score = item["score"]
                answers.append([key.replace("_"," ").capitalize(),str(item["emitted"]),
                                str(sum(score["correct"].values()))+" / "+str(len(score["correct"])),
                                "Correct" if score["exact"] else '<span class="rust">Incorrect</span>'])
            out.append('<h3>'+LENGTH[n]+' independent answers</h3>'+
                       table(["Turn","IDs emitted","Fields","Entire answer"],answers))
    out.append('<p>The original 32K control has missed information in the middle of a document. Matching its '
               'generated IDs can reproduce that error. Each quality test keeps the existing scoring rule, '
               'including missing fields and malformed answers.</p>')
    for name,(kind,s,r) in bank.items():
        if kind=="matched-history":
            out.append(known_prefix(name,r,s.get("history_check")))
        if kind=="cross-history":
            out.append(cross_table(name,r,s.get("matched_agreement")))
        if kind=="fast-k32":
            out.append(fast_screen(name,r))
        if kind=="dictionary":
            out.append(dictionary_audit(name,r))
        if kind=="control8k":
            out.append(control8k(name,r))
        if kind=="list-order":
            out.append(list_order(name,r))
            if "order_attribution" in s:
                out.append(order_attribution(s["order_attribution"]))
                if "ordered_guard" in s:
                    out.append(order_guard(s["ordered_guard"]))
                out.append(loss_table(s["loss_check"]))
        if kind=="key-regions":
            out.append(key_regions(name,r))
        if kind=="choice-margin":
            out.append(choices(name,r))
        if kind=="digit-choice":
            out.append(digit_view(name,r))
        if kind in ("current-row","fit-trial","order-robustness"):
            reader="ProjectOrderRobustness" if kind=="order-robustness" else "ProjectRecoveryPanels"
            view=runpy.run_path(str(HERE.parent/reader/"check.py"))["view"]
            out.append(view(kind,name,r,link,table))
            if kind=="fit-trial" and r["complete"]:
                out.append(fitted_outcomes(r))
        if kind=="fit-operand":
            out.append(fit_operand_view(name,r))
        if kind=="early-keys":
            out.append(early_keys(name,r))
        if kind=="tail-values":
            out.append(early_keys(name,r,values=True))
        if kind=="question-precision":
            out.append(question_precision(name,r))
        if kind=="generated-history":
            out.append(history_precision(name,r))
        if kind=="older-keys":
            out.append(older_keys(name,r))
        if kind=="older-values":
            out.append(older_keys(name,r,True))
        if kind=="recall-groups":
            out.append(recall_view(name,r))
        if kind=="layer-history":
            out.append(layer_history(name,r))
        if kind=="earlier-value":
            api=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))
            out.append(api["render"](name,r,link,table))
        if kind=="history-split":
            api=runpy.run_path(str(B["SRC"]/B["KINDS"][kind]))
            out.append(api["render"](name,r,link,table))
            if "joined" in s:
                message=("Both sides received independent checks on the same dictionary."
                         if s["joined"]["paired_observations"] else
                         "At least one comparison remains incomplete. Preserve individual failures.")
                out.append('<p>'+message+' This single question cannot establish a general cause.</p>')
        if kind=="native-width":
            out.append(native_widths(name,r))
        if kind in ("selective","repeat","positions","panel","intervention","query","active-kv","schema"):
            out.append(recovery(name,kind,r))
            if kind=="panel" and "by_name" in s:
                out.append(by_name(s["by_name"]))
            if kind=="panel" and "contrast_note" in s:
                out.append('<p>'+escape(s["contrast_note"])+'</p>')
    return section("quality","04  /  Retrieval","Do the answers remain correct?","".join(out))


def senders(bank):
    out = []
    for name,(kind,s,r) in bank.items():
        if kind=="interactive":
            title = LENGTH[s["n"]]+" · "+s["profile"]
            if s["profile"]=="pilot":
                values = [[x["mode"]+" "+str(x["value"]),x["route"].replace("_"," "),
                           (x["phase"] or "—").replace("_"," "),wait(x["intended_ns"]/1e6),
                           wait(x["submit_ns"]/1e6)] for x in r["runs"]]
                out.append('<details><summary>'+title+' · independent sender</summary>'+
                           table(["Arrival","Reader","Phase","Intended wait","From submit"],values,
                                 "Deadlines are milliseconds from admission. Decode signals are emitted token ordinals. "
                                 "A missed signal after an ordinary stop is retained.")+link(name)+'</details>')
                timing = []
                for j,analysis in zip((8,16),s["opportunities"],strict=True):
                    for job in ("agent_a","agent_b"):
                        d = analysis[job]
                        timing.append([job[-1].upper()+" · ID "+str(j),wait(d["first_ns"]/1e6),
                                       wait(d["registered_p95_ns"]/1e6) if job=="agent_a" else "—",
                                       wait(d["uniform"]["p95_ns"]/1e6),wait(d["uniform"]["worst_ns"]/1e6)])
                out.append('<details><summary>'+LENGTH[s["n"]]+' · how long until the next chance to interrupt?</summary>'+
                    table(["Reader · trace","First chance","Early p95","Uniform p95","Longest gap"],timing,
                          "Modeled time to the next safe poll, from two observed reading schedules. "
                          "Early uses the 100 planned A deadlines, 50–1,436 ms after opening. Uniform assumes "
                          "an equally likely arrival at every instant while reading. Neither includes the time "
                          "to answer. User p95 needs a separate live test.")+'</details>')
            else:
                v = s["from_intended_arrival"]
                out.append('<h3>'+title+'</h3><p>Visible p95 was <strong>'+wait(v["reference"]["p95_ms"])+'</strong> '
                           'alone and <strong>'+wait(v["agents"]["p95_ms"])+'</strong> while busy. '
                           f'The ratio was {v["ratio"]:.3f}× over {s["loaded"]} matched pairs. '
                           +("Passed" if s["target_met"] else "Did not pass")+" the registered test. "+link(name)+'</p>')
    if out:
        return ('<h3>Requests sent from another thread</h3><p>The producer signals a deadline or a token. '
               'An intended wait includes any delay before the producer actually submits the request. '
               'These direct controls include initial dispatch costs. The earliest memory sampler could miss '
               'a short turn, so idle memory is excluded from comparisons.</p>'+"".join(out))
    return ""


def fresh_summary(bank):
    """Show speed and strict outcomes on the very same eight pairs, without averaging away failures."""
    if "ac-02" not in bank:
        return ""
    kind,s,doc=bank["ac-02"]
    latency=s["correct_latency"]
    if (kind!="ac" or latency["plan"]!=doc["plan"] or B["derived"]("ac",doc)["timings"]!=s["timings"]):
        raise ValueError("fresh summary registration")
    blocks=[]
    shapes={"dictionary":"Dictionary","logbook":"Logbook"}
    marks={"correct":"Correct","wrong":"Wrong at stop","truncated":"Truncated"}
    for size in ("8192","32704"):
        t=s["timings"][size]
        times=doc["lengths"][size]["per_document_s"]
        controls=latency["lengths"][size]
        paired={}
        for arm in ("original","current"):
            v=controls[arm]
            if (len(v["records"])!=v["requests"] or v["requests"]!=4 or v["unique_documents"]!=2 or
                v["sampled_peak_gib"]!=t["peak_gib"][arm] or v["mean_ttft_s"]!=t["mean_"+arm+"_s"]):
                raise ValueError("fresh summary coverage")
            for row in v["records"]:
                key=row["name"].replace("-"+arm+"-","-")
                if (key==row["name"] or key not in times[arm] or arm in paired.setdefault(key,{}) or
                    row["ttft_s"]!=times[arm][key] or row["reused"]!=0 or row["swapout_pages"]!=0 or
                    row["outcome"] not in marks or not 0<=row["fields_correct"]<=8):
                    raise ValueError("fresh summary request")
                paired[key][arm]=row
            if any(v[k]!=sum(r["outcome"]==k for r in v["records"]) for k in marks):
                raise ValueError("fresh summary outcome")
        rows=[]
        docs={}
        wins=0
        for key,group in sorted(paired.items()):
            a,b=group["original"],group["current"]
            role,_,repeat=key.split("-")
            signature=tuple(b[k] for k in ("prompt_sha256","tokens_sha256","stop_ordinal","outcome","fields_correct"))
            if (signature!=tuple(a[k] for k in ("prompt_sha256","tokens_sha256","stop_ordinal","outcome","fields_correct"))
                or docs.setdefault(role,signature)!=signature):
                raise ValueError("fresh summary equivalence")
            wins+=b["ttft_s"]<a["ttft_s"]
            first="Original" if (role,repeat) in (("dictionary","1"),("logbook","2")) else "Candidate"
            rows.append([shapes[role]+" "+repeat,first,f'{a["ttft_s"]:.3f} s',f'{b["ttft_s"]:.3f} s',
                         f'{b["fields_correct"]}/8',marks[b["outcome"]]])
        correct=sum(v[3]=="correct" for v in docs.values())
        fields=sum(v[4] for v in docs.values())
        if (len({v[0] for v in docs.values()})!=2 or fields!=t["correct_fields"] or
            t["total_fields_per_panel"]!=16 or wins!=doc["lengths"][size]["paired_wins"]):
            raise ValueError("fresh summary document counts")
        original=t["mean_original_s"]
        current=t["mean_current_s"]
        goal=t["targets"]["60"]["target_s"]
        reduction=t["ratio_of_means_saved_pct"]
        if not 0<=reduction<=60:
            raise ValueError("unexpected AC baseline")
        blocks.append(
            '<div class="readout"><div class="line"><h3>'+LENGTH[int(size)]+' · New document</h3>'
            f'<span>{wins}/4 faster</span></div>'
            f'<div class="value">{reduction:.2f}% <span>less wait</span></div>'
            '<div class="goal-track" aria-hidden="true"><span style="width:'
            f'{reduction/60*100:.4f}%"></span></div>'
            '<div class="scale"><span>0%</span><span>30%</span><span>60%</span></div>'
            f'<p>From <strong>{original:.3f} s</strong> to <strong>{current:.3f} s</strong>. '
            f'The goal is {goal:.3f} s.</p>'
            f'<p>Both readers answered <strong>{correct} of 2 documents</strong> correctly '
            f'and placed {fields} of 16 fields correctly.</p>'
            '<details><summary>See all four paired reads</summary>'+
            table(["Request","Ran first","Original","Candidate","Fields","Both answers"],rows,
                  "Each document ran twice. Each time starts with an empty history.")+
            f'<p>Peak sample {t["peak_gib"]["original"]:.2f} GiB original, '
            f'{t["peak_gib"]["current"]:.2f} GiB candidate. No swap-outs. '
            +link("ac-02","Open the paired evidence")+'</p></details></div>')
    return ('<div class="tag status-line">Fresh reads · 60% lower first-token latency is the goal</div>'
            '<div class="readouts">'+"".join(blocks)+'</div>'
            '<p class="caption">Each bar measures the reduction in first-token wait against the original reader. '
            'The middle mark is the 30% checkpoint. Correct answers require the exact response and a stop. '
            'The separate K32 recovery test used a larger set of questions and different cache precision.</p>')


def overview(bank):
    rows=[]
    first=[]
    queued=[]
    for name,(kind,s,r) in bank.items():
        if kind=="ac":
            for n in (8192,32704):
                t=s["timings"][str(n)]
                first.append([link(name,LENGTH[n]+" · new document"),"First prediction",
                              wait(1e3*t["mean_original_s"]),wait(1e3*t["mean_current_s"]),
                              delta(t["ratio_of_means_saved_pct"]),"4 pairs"])
        if kind=="combined" and r["profile"]=="smoke":
            cell,=s["cells"].values()
            a,b=(cell["mode"][key] for key in ("00","11"))
            rows.append([link(name,LENGTH[r["n"]]+" · shared project"),"Last output",
                         wait(1e3*a["last_output_s"]),wait(1e3*b["last_output_s"]),
                         delta(cell["joint_completion_saved_pct"]),"1 per mode"])
        if kind in ("handoff","transition"):
            old,new=(s["late"][key]["mean_wait_ms"] for key in ("old","new"))
            title=" · first handoff" if kind=="handoff" else " · revised handoff"
            queued.append([link(name,LENGTH[s["n"]]+title),"Late chat",wait(old),wait(new),
                           delta(100*(1-new/old)),"4 per mode"])
    return (fresh_summary(bank)+'<details><summary>Compare fresh reads, shared projects and late chat</summary>'+
            table(["Comparison","Clock","Original","Candidate","Time change","Runs"],first+rows+queued,
                  "A minus sign means a shorter wait. Only the first prediction with no reusable history "
                  "counts toward the 60% target.")+
            '<p class="caption">The first 32K agent reproduces an incorrect reference answer. '
            'The chat and the second agent still answer correctly in the short shared-project pilot. '
            'The experimental changes remain separate and disabled by default.</p></details>')


def hours(bank):
    ledger=ACCOUNT["combine"](bank)
    if not ledger["groups"]:
        return ""
    body=[[name,str(n),f'{ns/60e9:.1f}'] for name,(n,ns) in ledger["groups"].items()]
    return ('<h3>Measured process time</h3>'+
            table(["Work","Measurements","Minutes"],body,
                  "Includes model loading and recorded failures with complete clocks. "
                  "Excludes builds, setup checks, excluded attempts, gaps, waiting and unrelated work.")+
            f'<p>Measured processes took {ledger["total_ns"]/3.6e12:.2f} hours in total on the local M5 Pro. '
            f'The {ledger["dated"]} timestamped intervals did not overlap. '
            f'{ledger["undated"]} additional measurements include elapsed time only. '
            'The total describes process time. It does not measure GPU utilization or cloud billing.</p>')


def standard(proof):
    run=proof["comparison"]
    summary=proof["summary"]
    verdict="Standard gates met" if summary["stock_pass"] else "Held"
    timing=[]
    memory=[]
    for key,label in (("coding_prompt","Code · 42"),("context_16k","16,384"),("context_32k","32,768")):
        w=run["workloads"][key]
        a,b=w["mlx"],w["oscilla"]
        gate="No floor" if w["speed_pass"] is None else ("Pass" if w["speed_pass"] else "Miss")
        timing.append([label,wait(1e3*a["ttft_s"]),wait(1e3*b["ttft_s"]),f'{a["decode_tps"]:.3f}',
                      f'{b["decode_tps"]:.3f}',f'{w["speed_ratio"]:.4f}×',gate])
        memory.append([label,f'{a["peak_bytes"]/2**30:.2f}',f'{b["peak_bytes"]/2**30:.2f}',
                       f'{100*w["footprint_ratio"]:.1f}%',str(w["claimed_identical_ids"])])
    sensitivity=proof["sensitivity"]
    live=run["follow_up"]
    busy=sum(row["prelaunch_gpu_above_15"] for row in sensitivity.values())
    missing=sum(row["missing_prelaunch_gpu"] for row in sensitivity.values())
    long=sensitivity["context_16k"]
    right=summary["decoded"]["context_32k"]
    facts=", ".join(map(escape,run["failures"]))
    return ('<h3>Standard Qwen 14B versus MLX · '+verdict+'</h3>'
            '<p>These runs use the aligned checkpoint and 16-bit history. The 32,768-token cargo prompt '
            'is different from the 32,704-token project reader. Each row covers the same single prompt '
            'five times. MLX ran first in each pair.</p>'+
            table(["Input IDs","MLX first","OS first","MLX tok/s","OS tok/s","OS / MLX","Speed"],timing,
                  "Median first prediction and generation rate. The minimum ratio of medians is 0.9700 "
                  "for coding and 16K. No minimum is set at 32K.")+
            table(["Input IDs","MLX GiB","OS GiB","OS / MLX","Matching IDs"],memory,
                  "Largest process physical footprint across five runs. Clean mapped weights are excluded. "
                  "The 16K footprint must be at most half the MLX footprint.")+
            ('<p><strong>Failed checks</strong> · '+facts+'</p>' if facts else '')+
            f'<p>Both readers matched on {summary["aligned_id_matches"]:,} predicted IDs. The live '
            f'follow-up reused {live["reused"]:,} IDs. First text arrived in {wait(1e3*live["first_text_s"])}. '
            f'The follow-up matched the fresh conversation over {live["identical"]} '
            +("ID. " if live["identical"]==1 else "IDs. ")+
            f'The 32K cargo answer was correct before the stop on {right["before_stop"]} of '
            f'{right["n"]} repetitions. This single question cannot establish general retrieval quality.</p>'
            f'<p>At 16K, {long["pairs_meeting_floor"]} of five individual pairs met the rate floor. '
            f'Leaving out one pair at a time placed {long["omissions_meeting_floor"]} of five '
            'ratios above or at the floor. The recorded decision always uses all five pairs. '
            f'Of 30 pre-run GPU readings, {busy} exceeded 15% and {missing} were unavailable. '
            'These snapshots cannot establish continuous idle conditions. '
            '<a href="aligned/verified.json">Audit the ordinary comparison</a>.</p>')


def follow_compile(name,r):
    B["follow_compile_check"](r,r["pin"],r["evidence_sha256"])
    verdict={None:"Incomplete attribution",True:"Test a separate preparation step",
             False:"Hold"}[r["threshold_crossed"]]
    rows=[]
    for i,label in enumerate(("First trace","Standard","Last trace")):
        t=r["observations"][i]
        values=[label,f'{t["visible_ms"]:.3f} ms']
        if i==1:
            values.extend(["—"]*4)
        else:
            v=r["first" if i==0 else "last"]
            for k in ("prediction_ns","creation_union_ns","gpu_observed_union_ns","creation_outside_gpu_ns"):
                values.append(f'{v[k]/1e6:.3f} ms' if v[k] is not None else "Unavailable")
        rows.append(values)
    return ('<details><summary>16K · Metal setup on a 26-token follow-up · '+verdict+'</summary>'+
            table(["Process","Visible","Prediction","Setup","Observed GPU","Setup outside GPU"],rows,
                  "Setup includes library, function and pipeline creation during prediction. The last column "
                  "excludes overlapping MLX command intervals. Other GPU work may be unobserved.")+
            '<p>The original 424.071 ms miss remains. The first trace must miss 300 ms and the last must '
            'clear it. Both visible time and setup outside observed GPU work must drop by at least '
            '124.070542 ms to warrant a separate trial. These observations cannot establish a cause or '
            'a gain on a fresh document. '+link(name)+'</p></details>')


def follow_up_details(name,r):
    first,middle,last=r["observations"]
    if r["original_aligned_pass"] or r["original_gate_replaced"] or [
            v["arm"] for v in (first,middle,last)]!=["phase","stock","phase"]:
        raise ValueError("invalid diagnostic designation")
    keys=[("assembled","Build prompt"),("matched","Validate and match"),("reserved","Reset KV"),
          ("ready","Input and cache"),("prepared","Prepare model"),("graph","Build prediction graph"),
          ("predicted","Evaluate and read prediction"),("cache","Evaluate 80 KV planes"),
          ("buffers","Views and pointers"),("callback","First ID callback"),("visible","First text")]
    rows=[]
    for key,label in keys:
        rows.append([label]+[f'{v["warm_ms"][key]:.3f} ms' for v in (first,last)])
    rows.append(["First visible text"]+[f'{v["visible_ms"]:.3f} ms' for v in (first,last)])
    return ('<details><summary>16K follow-up · three fresh processes</summary>'
            f'<p>The unmodified middle run returned visible text in {middle["visible_ms"]:.1f} ms. '
            'All three matched the same reply, reused 16,388 IDs and processed 26 more. '
            'The original 424 ms miss still counts.</p>'+
            table(["Host interval","Before stock","After stock"],rows,
                  "Both outer runs recorded additional timestamps. The intervals end at visible text. "
                  "Later generation and drain are excluded. Host times can include deferred GPU work.")+
            '<p>These three observations cannot identify the original slowdown or establish a tail rate. '
            +link(name,"Review the two turns and phase counters")+'</p></details>')


def decoder_screen(name,r):
    status="Eligible for official comparison" if r["advance_to_new_comparison"] else "Hold"
    active=r["arms"]
    rows=[]
    for arm,label in (("reference","Original merge"),("shuffle","SIMD shuffle")):
        v=active[arm]
        rows.append([label,f'{v["mean_us_per_id"]/1000:.3f} ms',f'{v["peak_footprint_bytes"]/2**30:.2f} GiB',
                    str(v["prelaunch_gpu_above_15"]),str(v["missing_prelaunch_gpu"])])
    splits=r["by_first"]
    omission=r["omit_one_mean_saved_us"]
    first_wins=sum(p["first_id_delta_ms"]<0 for p in r["pairs"])
    last_wins=sum(p["last_id_delta_ms"]<0 for p in r["pairs"])
    decode_ms=r["mean_last_id_delta_ms"]-r["mean_first_id_delta_ms"]
    if abs(decode_ms + 63*r["mean_saved_us"]/1000)>1e-6:
        raise ValueError("Decode and callback clocks disagree")
    return (f'<h3>16K generation with the new merge · {status}</h3>'+
            table(["Kernel","Mean time per ID","Peak footprint","GPU above 15%","GPU unknown"],rows,
                  "One executable, six matched pairs in alternating order on one repeated prompt. "
                  "GPU snapshots were taken before each process. The first predicted ID is excluded.")+
            f'<p>The candidate won {r["wins"]} of six. Mean and median savings were '
            f'{r["mean_saved_us"]:+.2f} and {r["median_saved_us"]:+.2f} µs per ID. '
            f'With the reference first, mean savings were {splits["reference"]["mean_saved_us"]:+.2f} µs. '
            f'With shuffle first they were {splits["shuffle"]["mean_saved_us"]:+.2f} µs. '
            f'Omitting one pair at a time gave {min(omission):+.2f} to {max(omission):+.2f} µs. '
            f'The minimum for both mean and median was {float(r["historical"]["floor_gap_us_per_id"]):.2f} µs, '
            'the size of the earlier shortfall against MLX. The original failures stand.</p>'
            f'<p>Relative to the original, the first ID changed by {r["mean_first_id_delta_ms"]:+.2f} ms '
            f'({first_wins} of six sooner), the next 63 by {decode_ms:+.2f} ms combined, and the final ID '
            f'by {r["mean_last_id_delta_ms"]:+.2f} ms overall ({last_wins} of six sooner). '
            'The merge runs after the first ID. Differences before it indicate variation elsewhere. '
            'The GPU snapshots cannot identify the cause.</p>'
            f'<p>All {r["matched_ids"]:,} IDs matched, including the coding and 32K fallback checks. '
            f'The engine recorded {r["dispatches"]:,} shuffle dispatches. In the 16K test, 59 of 63 '
            'decode intervals follow the first stop. This measures forced generation on one input. '
            'Natural replies and active cache contents need separate checks. '
            +link(name,"See the paired decoder report")+'</p>')


def short_rows(name,r):
    results=r["shapes"]
    if r["release_qualified"] or results["42"]["advance_to_separate_trial"]:
        raise ValueError("Short attention scope changed")
    rows=[]
    for q,label in (("26","Follow-up, 26 new IDs"),("42","Coding, 42 IDs")):
        t=results[q]
        rows.append([label,f'{t["stock_ms"]:.3f} ms',f'{t["trimmed_ms"]:.3f} ms',
                     delta(t["saved_pct"]),f'{t["wins"]}/8',f'{t["compared_bf16"]:,}'])
    status="Test a full follow-up" if results["26"]["advance_to_separate_trial"] else "Hold"
    return (f'<details><summary>Skipping empty attention groups · {status}</summary>'+
            table(["Synthetic batch","Standard","Fewer groups","Time change","Wins","BF16 matches"],
                  rows,"Median GPU time for 40 repeated dispatches. Negative changes mean less time.")+
            '<p>Only the 26 new queries against 16,388 retained IDs can advance. The coding shape '
            'is a control. This isolates attention with repeated inputs. It gives no first-token '
            'measurement for a conversation or a fresh 8K or 32K document. '
            +link(name,"Inspect the dispatch timings")+'</p></details>')


def grouped_decode(name,r):
    B["grouped_check"](r,r["pin"],r["evidence"])
    fail=r["failed"]
    if fail=="process":
        body=f'The measurement process ended with status {r["exit"]}. No speed result is available.'
    elif fail is not None:
        counts=fail["planes"]
        words=sum(p["words"] for p in counts.values())
        body=(f'The first mismatch occurred at {fail["n"]:,} active rows, phase {fail["phase"]}. '
              f'{words:,} words and {sum(p["guard_bytes"] for p in counts.values()):,} guard bytes differed. '
              'The screen stopped immediately. No timing qualifies.')
    elif not r["guarded"]:
        body="The process did not pass the run guards. The timing is excluded."
    else:
        body=(f'All {r["positions"]} positions matched, including both partial and final state. '
              f'The original took {r["stock_us"]/1000:.3f} ms and the grouped version took '
              f'{r["grouped_us"]/1000:.3f} ms per 40-layer batch. Time change {delta(r["saved_pct"])}. '
              f'The grouped version won {r["wins"]} / {r["pairs"]} pairs. '
              'Advance requires 600 µs and 5% saved, at least 378 wins and a positive result in each order '
              'and after omitting any one position.')
    decision="Eligible for a separate test" if r["allow_engine_study"] else "Hold"
    return ('<details><summary>One K/V load for five heads · '+decision+'</summary><p>'+body+
            '</p><p>These synthetic 16K generation steps occur after the first prediction. '
            'They contribute no improvement to the 8K or 32K first-read result. '+
            link(name,"Inspect the recorded screen")+'</p></details>')


def decode_probe(bank):
    out=[]
    for name,(kind,s,r) in bank.items():
        if kind=="shuffle-run":
            out.append(decoder_screen(name,r))
            continue
        if kind=="short-rows":
            out.append(short_rows(name,r))
            continue
        if kind=="g5":
            out.append(grouped_decode(name,r))
            continue
        if kind=="follow-compile":
            out.append(follow_compile(name,r))
            continue
        if kind=="follow-up":
            out.append(follow_up_details(name,r))
            continue
        if kind not in ("merge","shuffle"):
            continue
        outcome="Eligible to test" if r["allow_full_comparison"] else "Held"
        label="Four-plane transpose" if kind=="merge" else "Transpose with SIMD shuffle"
        if r["allow_full_comparison"]:
            gate="This qualifies only for a separate matched decoder comparison."
        elif r["saved_batch_us"]<100:
            gate="The measured saving missed the 100 µs minimum per batch."
        else:
            gate="The consistency checks for a full run did not pass."
        out.append(f'<details><summary>BF16 attention merge · {label} · {outcome}</summary>'
              f'<p>The original and candidate kernels took {r["stock_batch_us"]:.2f} and '
              f'{r["candidate_batch_us"]:.2f} µs per 40 dispatches. The candidate won {r["wins"]} of '
              f'{r["pairs"]} pairs. All {r["compared_bf16"]:,} checked BF16 words matched across '
              f'{r["positions"]} synthetic positions. Mean saving across position medians was '
              f'{r["saved_batch_us"]:.2f} µs. {gate} This isolates one warm decode operation. '
              'The original speed and follow-up failures stand. '
              +link(name,"Inspect the timed batches")+'</p></details>')
    return "".join(out)


def backend_clocks(name,score):
    if (score["release"] is not False or score["eligible_for_claims"] is not False
            or score["energy_j"] is not None or score["sustained_capacity"] is not None):
        raise ValueError("unsupported backend claim")
    status=("All 48 positions accounted for" if score["complete"] else
            f'Stopped at position {score["terminal"]} · {score["observed_positions"]} of 48 accounted for')
    outer=score["supervision"]
    if (outer["pin"]!=score["pin"] or outer["evidence"]!=score["evidence"] or
            outer["release"] or outer["eligible_for_claims"]):
        raise ValueError("supervisor identity")
    rows=[]
    outcomes=[]
    notes=[]
    for count in (8192,32704):
        for policy in ("natural","forced"):
            for arm,label in (("original","OS original"),("llama","llama.cpp"),("mlx","MLX-LM")):
                g=score["groups"][f"{count}/{policy}/{arm}"]
                audit=outer["groups"][f"{count}/{policy}/{arm}"]
                usable=g["complete"] and audit["guarded_valid"]==4 and audit["outer"]["passed"]==4
                nameplate=f'{LENGTH[count]} · {policy} · {label}'
                if audit["outer"]["failed"] or audit["outer"]["unknown"]:
                    notes.append(escape(nameplate+" · supervisory failures "+
                        str(audit["outer"]["failed"])+", missing returns "+str(audit["outer"]["unknown"])))
                def mean(key):
                    total=g["valid_waits"][key]["total"]
                    return wait(total/4e6) if usable and total is not None else "—"
                conditional=g["conditional_correct"]["launch_to_correct_ns"]
                correct=conditional["median_observed"] if usable else None
                tpm=g["correct_per_observer_minute"] if usable else None
                forced=g["forced_work"] if usable else None
                peak=g["observed_peak_bytes"]
                rows.append([nameplate,str(audit["guarded_valid"])+" / 4",mean("engine_ttft_ns"),
                             mean("prepared_to_visible_ns"),mean("launch_to_visible_ns"),
                             wait(correct/1e6) if correct is not None else "—",
                             f'{audit["guarded_correct"]} / 4',f'{tpm:.2f}' if tpm is not None else "—",
                             f'{forced["decode_ids_per_second"]:.2f}' if forced else "—",
                             f'{peak/2**30:.3f}' if peak is not None else "—"])
                outcomes.append([nameplate,str(g["wrong_stopped"]),str(g["capped_exact"]+g["capped_wrong"]),
                                 str(g["failed"]),str(g["unrun"]),str(g["excluded"]),
                                 str(len(g["archive_drift"])),f'{g["legacy"]} / {g["fields_observed"]}' if g["valid"] else "—",
                                 str(g["unknown_attempt_costs"])])
                for f in g["failures"]:
                    notes.append(escape(f'{nameplate} · {f["task"]} · {f["reason"]}'))
    drift=sum(s=="drift" for s in score["prefix"].values())
    pairs=sum(s in ("drift","agree") for s in score["prefix"].values())
    return ('<h3>Time to first text and a correct answer</h3><p>'+escape(status)+'. '
            'Each row schedules four previously seen requests. The first three time columns are means '
            'only when all four clocks are available. Correct answer time is the median from launch to '
            'the first stop among strictly correct answers in that row. A cap without a stop fails.</p>'+
            table(["Same four tasks","Valid","First ID","Ready to text","Launch to text","Correct answer",
                   "Correct","Right/min","ID/s","Peak GiB"],rows,
                  "First ID uses the engine clock. Text is the first nonblank decoded prefix in the host, "
                  "before UI display. Launch includes process startup. The ready clock starts at the host signal.")+
            '<p>Times and rates require four successful supervised executions. Right/min includes incorrect '
            'answers. The underlying record retains costs for failed attempts. The first three positions '
            'can have one collective supervision receipt. Forced generation measures 63 additional IDs per attempt and charges output '
            'after stop. The peak is a sampled estimate. A dash means the measure is unavailable.</p>'+
            '<details><summary>Failures, budget exclusions and control checks</summary>'+
            table(["Condition","Wrong stop","No stop","Failed","Unrun","Excluded","IDs changed","Fields","Unknown cost"],
                  outcomes,"Fields use the original rule on valid attempts. IDs changed compares valid answers with archived output.")+
            ('<p>'+'<br>'.join(notes)+'</p>' if notes else '')+
            f'<p>Natural and forced IDs differed through the first stop on {drift} of {pairs} available pairs. '
            'MLX-LM exceeded the 12 GiB limit on each archived 32K document, so no matching three-way '
            'comparison is available there. OS and MLX-LM use aligned 4-bit weights. llama.cpp uses Q4_K_M '
            'and a q4_0 cache. Prompt chunks, cache precision and token delivery boundaries differ. '
            'The OS original uses MLX during prefill. Weight verification may warm storage. Backend order '
            'was fixed within each task and policy, so correct-only waits can also reflect run order. '
            'These observations cannot establish a winner. This comparison covers whole configurations and '
            'provides no release, energy or sustained throughput '
            'claim. The separate 60% target retains its original uninstrumented baseline. '+
            link(name,"See each attempt and the scoring checks")+'</p></details>')


def backend_answers():
    reader=runpy.run_path(str(HERE.parent/"ProjectBackendQuality/review.py"))
    bank=reader["review"]()
    raw=(json.dumps(bank,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if raw!=(ROOT/"backend-scorecard.json").read_bytes():
        raise ValueError("Changed backend scorecard")
    rows=[]
    for n in (8192,32704):
        for key,name in (("original","Original OS"),("os","M4 settings on M5"),
                         ("mlx","MLX-LM"),("llama","llama.cpp")):
            x=bank["lengths"][str(n)][key]
            support="Over 12" if x["under_12_observed_correct_per_forced_engine_min"] is None else "Below 12"
            rows.append([LENGTH[n]+" · "+name,f'{x["mean_ttft_s"]:.2f} s',
                         f'{x["median_decode_tps"]:.2f}',f'{x["sampled_peak_gib"]:.2f} · {support}',
                         str(x["correct_stopped"]),str(x["wrong_stopped"]),str(x["no_stop"]),
                         f'{x["legacy"]} → {x["positional"]}',f'{x["correct_per_forced_engine_min"]:.3f}',
                         f'{x["leave_one_out"]["logbook"]["correct_per_forced_engine_min"]:.3f}'])
    return ('<h3>Which requests finished correctly?</h3>'
            '<p>On eight previously measured M5 Pro documents the original OS path returned the first ID '
            'fastest each time. It finished 2 of 8 answers correctly. llama.cpp finished 4 and MLX-LM finished 0. '
            'Both extra wins came from the logbook. Removing that task reverses the correct answers per minute '
            'comparison between OS and llama.cpp at both lengths.</p>'+
            table(["Four tries per row","Mean first ID","Median ID/s","Peak GiB","Right","Wrong","No stop",
                   "Fields of 21","Right/min","Without logbook"],rows,
                  "Right and wrong require a stop. A missing stop counts separately. The field score shows "
                  "the original rule then whitespace positions. Both rates include all failures and charge "
                  "64 generated IDs per attempt, including IDs after the stop. The last column uses three tries.")+
            '<p>The original OS and MLX-LM runs used aligned 4-bit weights. MLX-LM reduced prompt chunks from '
            '2,048 to 512 at 32K. llama.cpp used Q4_K_M weights and a q4_0 cache. These single runs used '
            'prepared inputs and loaded models. The sampled 12 GiB screen cannot establish sustained throughput '
            'under an enforced budget. All four 32K MLX-LM runs exceeded it. We lack natural completion clocks, '
            'first visible text and energy for this archive. The 60% fresh-document goal has a separate baseline. '
            '<a href="backend-scorecard.json">Review all 32 attempts and the recorded timing bounds</a>.</p>')


def fallback():
    record=checked(ROOT/"stock/verified.json","14f8e886e8cba765e68bbae9f64578f32898b4001fa4a516dea54563af170643")
    tests,tiles=record["checks"],record["tiles"]
    rows=[[name,f'{tiles[mode]["equal"]:,}',f'{tiles[mode]["total"]:,}']
          for mode,name in (("safe","Safe"),("mixed","Experimental mixed"))]
    reference=checked(ROOT/"aligned/verified.json","c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f")
    return (standard(reference)+'<h3>Standard engine checks</h3>'
            f'<p>All {tests["strict_steps"]} build and comparison steps passed. The first suite passed '
            f'{tests["initial_passed"]} tests and skipped {tests["initial_skipped"]} kernel cases. '
            f'The follow-up passed all {tests["rechecked"]} kernels, covering '
            f'{tests["distinct_tests_passed_across_both"]} distinct tests across both runs. '
            'The 4B model matched MLX on 128 archived predictions. The short 14B C++ check kept a digest.</p>'+
            table(["Arithmetic","Identical tiles","Checked"],rows,
                  "These optional diagnostics compare four combinations of layout and pass count. "
                  "The mixed variants differ and remain disabled. A passing suite does not certify them.")+
            '<p><a href="stock/verified.json">Review the checks</a> or '
            '<a href="stock/data/suite.json">inspect individual test outcomes</a>. '
            'This separate regression suite contributes no first-read timings.</p>')


def render(bank,pin):
    title = "First reads, shared projects and chat latency"
    style = (HERE/"report.css").read_text()
    head = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="color-scheme" content="light dark"><title>OS Inference · M5 Pro review</title>'
            '<style>'+style+'</style></head><body><main>'
            '<header><strong>Oscilla / OS Inference</strong><span>Research build · Apple M5 Pro · 48 GiB</span></header>'
            '<h1>'+title+'</h1><p class="lead">Sharing a project reduces repeated reading. Giving chat priority '
            'changes when the answer appears. These local experiments measure each effect independently '
            'using Qwen3-14B 4-bit and synthetic documents.</p>'
            '<nav aria-label="Experiments"><a href="#queue">Busy project</a><a href="#fresh">First read</a>'
            '<a href="#safety">Interruption</a><a href="#quality">Answer quality</a><a href="#evidence">Evidence</a></nav>')
    foot = section("evidence","05  /  Method","What these measurements cover",
                   '<p><a href="ROADMAP.md">See the approved roadmap and competitive scorecard</a>. '
                   'All measurements come from a local research host on external power. The user interface and '
                   'app rendering are outside these clocks. The KV ledger counts retained attention state. '
                   'Samples of process memory include much more and can miss brief peaks. A single comparison '
                   'cannot establish the 95th percentile.</p>'+fallback()+backend_answers()+
                   ''.join(backend_clocks(k,v["scorecard"]) for k,(kind,_,v) in bank.items() if kind=="backend-clocks")+
                   decode_probe(bank)+hours(bank)+gaps(bank)+'<div class="list">'+
                   "".join(link(name,name) for name in bank)+'</div>'+
                   '<p><a href="OPERATIONS.md">Interrupted runs and preflight failures</a> have a '
                   '<a href="exclusions.json">separate record</a>. They contribute no scored timings.</p>')
    footer = ('<footer><span>Local review · experimental paths disabled by default</span>'
              f'<a href="catalog.json">Verified catalog {pin[:12]}</a></footer></main></body></html>\n')
    return (head+overview(bank)+queues(bank).replace("</section>",allocations()+ordering()+handoff_costs()+senders(bank)+warmed(bank)+"</section>")+fresh(bank)+safety(bank)+
            quality(bank)+foot+footer).encode()


if __name__=="__main__":
    q = ArgumentParser(description=__doc__)
    q.add_argument("--pin",required=True)
    q.add_argument("--check",action="store_true")
    arg = q.parse_args()
    bank = load(arg.pin)
    content = render(bank,arg.pin)
    dest = ROOT/"index.html"
    if arg.check:
        if dest.read_bytes()!=content:
            raise ValueError("stale report")
    else:
        dest.write_bytes(content)
    print(len(bank),"studies",len(content),"bytes",sha256(content).hexdigest())
