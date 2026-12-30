"""Import a fixed list of synthetic evidence types. Replay uses neither weights nor a device."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT/"docs/prefill/project-cycle2/evidence"
SRC = HERE.parent
KINDS = {
    "ac":"ProjectAC/controls.py",
    "activation-counts":"ProjectActivationCheck/study.py",
    "launch-footprint":"ProjectLaunchFootprint/study.py",
    "tight-cache":"ProjectTightCache/study.py",
    "chunk-drain":"ProjectChunkDrain/study.py",
    "natural-state":"ProjectNaturalState/study.py",
    "live-budget":"ProjectSessionPanels/check.py",
    "long-handoff":"ProjectSessionPanels/check.py",
    "timed-state":"ProjectTimedState/study.py",
    "backend-clocks":"ProjectBackendObserver/observer.py",
    "older-keys":"ProjectOlderKeys/study.py",
    "older-values":"ProjectOlderValues/study.py",
    "recall-groups":"ProjectRecallTrial/study.py",
    "question-precision":"ProjectQuestionPrecision/study.py",
    "generated-history":"ProjectGeneratedHistory/study.py",
    "unrelated-repeat":"ProjectUnrelatedRepeat/study.py",
    "receiver-drain":"ProjectReceiverDrain/study.py",
    "combined":"ProjectCombinedCheck/study.py",
    "interactive":"ProjectLiveCheck/interactive.py",
    "projections":"ProjectPathCheck/packed.py",
    "prefix":"ProjectPathCheck/prefix.py",
    "prefix-check":"ProjectPrefixCheck/check.py",
    "prefix-rejection":"ProjectPrefixRejection/reject.py",
    "merge":"ProjectStandardDecode/screen.py",
    "shuffle":"ProjectShuffledMerge/screen.py",
    "short-rows":"ProjectShortLogits/screen.py",
    "g5":"ProjectCriticalPath/screen.py",
    "rolling":"ProjectPromptOverlap/probe.py",
    "mixed-operands":"ProjectMixedOperands/probe.py",
    "staggered-attention":"ProjectStaggeredAttention/stagger.py",
    "slab-schedule":"ProjectAttentionSchedule/schedule.py",
    "paired-panels":"ProjectPairedPanels/panels.py",
    "shuffle-run":"ProjectShuffleReview/review.py",
    "follow-up":"ProjectFollowUpReview/replay.py",
    "follow-compile":"ProjectFollowUpCompile/follow.py",
    "prefix-device":"ProjectPrefixDevice/probe.py",
    "fit-operand":"ProjectFitOperand/review.py",
    "matrix-plan":"ProjectDeviceMatrixPlan/view.py",
    "matrix-parity":"ProjectMatrixParity/trial.py",
    "pointwise":"ProjectPointwise/run.py",
    "turn-window":"ProjectTurnCommitTrial/review.py",
    "prefix-joint":"ProjectPrefixJoint/probe.py",
    "private-drain":"ProjectPrivateDrain/probe.py",
    "paired-pilot":"ProjectPairedPilot/study.py",
    "warm":"ProjectPathCheck/warm.py",
    "warm-keys":"ProjectWarmKeys/study.py",
    "late-warm":"ProjectLateWarm/study.py",
    "admission":"ProjectAdmissionProbe/study.py",
    "restore-fit":"ProjectRestoreFitCheck/study.py",
    "restore-service":"ProjectRestoreService/study.py",
    "restore-cap":"ProjectRestoreCapCheck/study.py",
    "restore-probe":"ProjectRestoreChunkProbe/study.py",
    "restore-keys":"ProjectRestoreKeyCheck/study.py",
    "service":"ProjectPathCheck/service.py",
    "veto":"ProjectPathCheck/veto.py",
    "generation-interrupt":"ProjectGenerationInterrupt/study.py",
    "sender-device":"ProjectSenderDevice/device.py",
    "boundaries":"ProjectPathCheck/boundaries.py",
    "handoff":"ProjectPathCheck/handoff.py",
    "transition":"ProjectPathCheck/transition.py",
    "query":"ProjectQueryRecovery/recovery.py",
    "background":"ProjectBackgroundCheck/study.py",
    "retained":"ProjectRetainedCheck/study.py",
    "distinct-chat":"ProjectDistinctChatCheck/study.py",
    "key-regions":"ProjectKeyRegions/study.py",
    "shared-k32":"ProjectSharedKeysCheck/study.py",
    "receiver":"ProjectSharedReceiverCheck/study.py",
    "late-receiver":"ProjectLateReceiver/study.py",
    "choice-margin":"ProjectChoiceMargin/study.py",
    "shared-packed":"ProjectSharedPackedCheck/study.py",
    "width-inventory":"ProjectWidthInventory/study.py",
    "transfer-cancel":"ProjectTransferCancelCheck/study.py",
    "yield":"ProjectDecodeYield/study.py",
    "postnorm":"ProjectInterruptionBudget/study.py",
    "private-service":"ProjectPrivateService/study.py",
    "prompt-polling":"ProjectPromptPolling/study.py",
    "sustained-chat":"ProjectSustainedChat/study.py",
    "sustained-long":"ProjectSustainedLong/study.py",
    "live":"ProjectLiveCheck/contract.py",
    "dynamic":"ProjectLiveCheck/dynamic.py",
    "reliable":"ProjectLiveCheck/reliable.py",
    "selective":"ProjectSelective/screen.py",
    "repeat":"ProjectSelective/repeat.py",
    "active-kv":"ProjectActiveKV/audit.py",
    "schema":"ProjectSchemaStop/schema.py",
    "fast-k32":"ProjectFastK32Check/fast.py",
    "dictionary":"ProjectDictionaryAudit/audit.py",
    "list-order":"ProjectListOrder/study.py",
    "early-keys":"ProjectEarlyRetrievalCheck/study.py",
    "layer-history":"ProjectLayerHistory/study.py",
    "history-split":"ProjectSplitPanel/check.py",
    "earlier-value":"ProjectEarlierPanel/panel.py",
    "k32-completion":"ProjectK32Completion/view.py",
    "digit-choice":"ProjectDigitChoice/study.py",
    "current-row":"ProjectCurrentRow/study.py",
    "order-robustness":"ProjectOrderRobustness/study.py",
    "fit-trial":"ProjectFitTrial/study.py",
    "tail-values":"ProjectTailValues/study.py",
    "control8k":"ProjectControl8K/study.py",
    "native-width":"ProjectNativeWidthCheck/width.py",
    "matched-history":"ProjectMatchedHistory/matched.py",
    "cross-history":"ProjectCrossHistory/study.py",
    "positions":"ProjectNativeRange/range_check.py",
    "panel":"ProjectSelective/panel_check.py",
    "intervention":"ProjectFirstDifference/first.py",
    "device":"ProjectDeviceMatrix/probe.py",
    "lookup":"ProjectPalette/probe.py",
    "overlap":"ProjectDualStream/probe.py",
    "producers":"ProjectProducers/probe.py",
    "locality":"ProjectPanelLocality/probe.py",
    "word-decode":"ProjectWordDecode/probe.py",
    "affine":"ProjectMatrixNext/probe.py",
    "contiguous":"ProjectMatrixContiguous/probe.py",
    "history-fragments":"ProjectHistoryFragments/fragments.py",
    "mixed-issue":"ProjectMixedIssue/probe.py",
    "half-exact":"ProjectHalfExact/probe.py",
}
BLOCKS = ("half-exact","history-fragments","affine","contiguous","mixed-issue","device","lookup","overlap","producers","word-decode","locality","merge","shuffle","short-rows","g5","rolling","mixed-operands","paired-panels","staggered-attention")
QUALITY = ("older-keys","older-values","recall-groups","layer-history","choice-margin","digit-choice","current-row","fit-trial","order-robustness","control8k","prefix-rejection","dictionary","list-order","early-keys","tail-values","question-precision","generated-history","panel","intervention","selective","repeat","positions","query","active-kv","schema","fast-k32","native-width","matched-history","cross-history")
BLOCKS += ("matrix-plan","slab-schedule","pointwise","matrix-parity")
LINKED_SCREEN = ("active-kv","schema","fast-k32","native-width","matched-history")
HOSTS = ("live","dynamic","reliable","background","retained")
ATTEMPTS = {"paired-pilot":10, "key-regions":8, "width-inventory":5, "shared-packed":10, "receiver":5, "late-receiver":5, "shared-k32":14,
            "distinct-chat":6, "transfer-cancel":3}
SEALED = ("combined","interactive","projections","warm","admission","handoff","transition","prefix","boundaries","service","veto","yield","postnorm","sustained-chat","sender-device","prefix-check","private-service","prompt-polling")
SEALED += ("warm-keys","late-warm","receiver-drain","sustained-long")
SEALED += ("long-handoff","generation-interrupt")
SESSIONS = ("live-budget","long-handoff")
HOST_FILES = {"plan.json","started","events.jsonl","trace.json"}
NAME = re.compile("[a-z0-9][a-z0-9-]{0,62}")
HEX = re.compile("[a-f0-9]{64}")
LIMIT = 16*1024**2


def check(value,reason):
    if not value:
        raise ValueError(reason)


def receipt(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False)+"\n").encode()


def parse(data):
    def unique(rows):
        check(len(set(k for k,_ in rows))==len(rows),"duplicate keys")
        return dict(rows)
    def invalid(s):
        raise ValueError(s)
    return json.loads(data,object_pairs_hook=unique,parse_constant=invalid)


def secure(folder):
    check(folder.resolve(strict=True)==folder.absolute() and folder.is_dir() and not folder.is_symlink(),
          "expected real directory")


def read(filename):
    check(filename.is_file() and not filename.is_symlink() and 0<filename.stat().st_size<=LIMIT,
          "bad entry "+filename.name)
    data = filename.read_bytes()
    check(not any(s in data for s in (b"/Users/",b"/private/",b"/Volumes/",b"/home/",b"BEGIN PRIVATE KEY",
                                          b"AKIA",b"ASIA",b"Bearer ",b"hf_",b"ghp_")),"private material")
    return data


def entries(folder,kind,importing=False):
    """No directory traversal. Keep only the explicit machine-readable measurements."""
    secure(folder)
    source = folder/"records" if kind in (*BLOCKS,"ac") else folder
    secure(source)
    if source!=folder and not importing:
        check(set(x.name for x in folder.iterdir())=={"records"},"unexpected raw folder")
    names = {x.name for x in source.iterdir()}
    if kind in ATTEMPTS:
        allowed = {f"{i:02}.{ext}" for i in range(ATTEMPTS[kind])
                   for ext in ("started","json","failure.json")}
        check({"plan.json","00.started"}<=names<=allowed|{"plan.json"},
              "invalid "+kind+" inventory")
    elif kind=="unrelated-repeat":
        allowed={f"{i:02}.{ext}" for i in range(4) for ext in ("started","json","failed")}
        check({"plan.json","00.started"}<=names<=allowed|{"plan.json"},"unrelated repeat inventory")
    elif kind=="backend-clocks":
        fixed={"plan.json","seal.json","00.started"}
        check(fixed<=names<=fixed|{f"{i:02}.{ext}" for i in range(48) for ext in ("started","json")},
              "backend clock inventory")
    elif kind in ("timed-state","launch-footprint","tight-cache","chunk-drain"):
        check({"plan.json","00.started","00.json"}<=names<={"plan.json"}|{
              f"0{i}.{ext}" for i in range(8) for ext in ("started","json")},
              "timed state inventory")
    elif kind in SESSIONS:
        runpy.run_path(str(SRC/KINDS[kind]))["inventory"](kind,names)
    elif kind in ("earlier-value","history-split"):
        runpy.run_path(str(SRC/KINDS[kind]))["inventory"](names)
    elif kind in ("natural-state","k32-completion"):
        check({"plan.json"}<=names<={"plan.json"}|{f"{i:02}.{ext}" for i in range(16)
              for ext in ("started","json","outer")} and bool(names & {"00.started","00.outer"}),
              "natural clock inventory")
    elif kind=="activation-counts":
        check({"plan.json","00.started"}<=names<={"plan.json"}|{
              f"0{i}.{ext}" for i in range(2) for ext in ("started","json","failure.json")},
              "activation inventory")
    elif kind in ("restore-service","restore-cap","restore-probe","restore-keys"):
        base={"plan.json","started","00.started","terminal.json"}
        check(base<=names<=base|{f"0{i}.{suffix}" for i in range(10) for suffix in ("json","started")},
              "restore-service inventory")
    elif kind=="restore-fit":
        base={"plan.json","started","terminal.json"}
        check(base<=names<=base|{f"0{i}.{suffix}" for i in range(6) for suffix in ("json","started")},
              "restore-fit inventory")
    elif kind in HOSTS:
        check(names==HOST_FILES or importing and names==HOST_FILES|{"private.stderr"},"host file inventory")
        names = HOST_FILES
    elif kind=="receiver-drain":
        # This driver seals four successful captures only. An interrupted launch is private.
        check(names=={"plan.json","registry.json","verified.json","00.json","01.json","02.json","03.json"},
              "expected a sealed four-run receiver archive")
    elif kind in SEALED:
        check({"plan.json","registry.json","verified.json"}<=names and
              all(re.fullmatch(r"([0-9]{2,3}|plan|registry|verified)\.json",s) for s in names),
              "not a sealed combined trial")
    elif kind=="shuffle-run":
        check(names=={"plan.json","rows.jsonl","seal.json"},"decoder inventory")
    elif kind in ("follow-up","follow-compile"):
        check(names=={"plan.json","rows.jsonl","seal.sha256"},"follow-up inventory")
    elif kind in ("prefix-device","prefix-joint","private-drain"):
        check(names=={"plan.json","steps.json","seal.sha256"},"mapping lifetime inventory")
    elif kind=="fit-operand":
        check(names=={"plan.json","attempt.json","result.json"},"fit arithmetic inventory")
    elif kind in ("merge","shuffle","short-rows","g5"):
        check(names=={"plan.json","samples.json","clock.json"},"standard decode inventory")
    elif kind=="control8k":
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"[01][0-9]\.(attempt|result|trace|failure)\.json",s) for s in names),
              "control8k inventory")
    elif kind in ("older-keys","older-values"):
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"0[0-2]\.(attempt|result|trace|failure)\.json",s) for s in names),
              "older key inventory")
    elif kind in ("digit-choice","current-row","fit-trial","order-robustness"):
        n={"digit-choice":4,"current-row":3,"fit-trial":12,"order-robustness":8}[kind]
        allowed={"plan.json"} | {f"{i:02}.{suffix}.json" for i in range(n)
                                for suffix in ("attempt","result","trace","failure")}
        check({"plan.json","00.attempt.json"}<=names<=allowed,"quality probe inventory")
    elif kind in ("layer-history","recall-groups"):
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"(0[0-9]|1[01])\.(attempt|result|trace|failure)\.json",s) for s in names),
              "layer or precision inventory")
    elif kind in ("early-keys","tail-values","question-precision","generated-history"):
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"0[0-8]\.(attempt|result|trace|failure)\.json",s) for s in names),
              "early key inventory")
    elif kind in ("list-order","choice-margin"):
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"0[0-5]\.(attempt|result|trace|failure)\.json",s) for s in names),
              "list-order diagnostic inventory")
    elif kind=="dictionary":
        check({"plan.json","00.attempt.json"}<=names and all(
              s=="plan.json" or re.fullmatch(r"0[01]\.(attempt|capture|review)\.json",s) for s in names),
              "dictionary audit inventory")
    elif kind=="prefix-rejection":
        check(names=={"plan.json","00.result.json"},"rejected control inventory")
    elif kind in ("affine","contiguous","mixed-issue","half-exact"):
        check(names=={"plan.json","events.jsonl","clock.json"},"affine matrix inventory")
    elif kind=="turn-window":
        check({"plan.json","started.json"}<=names<=
              {"plan.json","started.json","closed.json","failure.json"}|{f"{i:02}.json" for i in range(15)},
              "turn-window inventory")
    elif kind=="matrix-parity":
        fixed={"plan.json","started.json","terminal.json"}
        check(fixed<=names<=fixed|{f"{i:02}.json" for i in range(10)},"parity inventory")
    elif kind=="pointwise":
        check(names=={"plan.json","clock.json","trials.jsonl"},"pointwise inventory")
    elif kind in ("staggered-attention","matrix-plan","slab-schedule"):
        check({"plan.json","samples.jsonl"}<=names<={"plan.json","samples.jsonl","clock.json"},
              "staggered attention inventory")
    elif kind in BLOCKS:
        check(names=={"plan.json","samples.jsonl","clock.json"},"matrix inventory")
    elif kind=="ac":
        check(len(names)==21 and "plan.json" in names and all(re.fullmatch(r"[a-z0-9-]+\.json",s) for s in names),
              "AC inventory")
    else:
        check(kind in QUALITY and "plan.json" in names and len(names)>1 and all(
              s=="plan.json" or re.fullmatch(r"[0-9]{2}\.(attempt|result|trace)\.json",s) for s in names),
              "quality inventory")
    out = {}
    for name in sorted(names):
        file = source/name
        # A failed process creation may leave a zero-byte, clock-bound event file.
        empty_allowed=((name=="samples.jsonl" and (
                       (kind in ("staggered-attention","slab-schedule") and "clock.json" in names)
                       or (kind=="matrix-plan" and "clock.json" not in names))) or
                       (kind=="pointwise" and name=="trials.jsonl" and "clock.json" in names))
        if (empty_allowed
                and file.is_file() and not file.is_symlink() and file.stat().st_size==0):
            out[str(file.relative_to(folder))]=b""
            continue
        data = read(file)
        if name.endswith(".jsonl"):
            if kind in ("staggered-attention","slab-schedule"):
                check(data.endswith(b"\n"),"incomplete public sample")
            for line in data.splitlines():
                parse(line)
        elif kind in ("follow-up","follow-compile","prefix-device","prefix-joint","private-drain") and name=="seal.sha256":
            check(re.fullmatch(rb"[a-f0-9]{64}\n",data),"seal receipt")
        elif kind in ("unrelated-repeat","restore-fit","restore-service","restore-cap","restore-probe","restore-keys","activation-counts","timed-state","launch-footprint","tight-cache","chunk-drain","natural-state","k32-completion","live-budget","backend-clocks") or name.endswith(".json") or (kind in ATTEMPTS and name.endswith(".started")):
            parse(data)
        else:
            check(name=="started" and HEX.fullmatch(data.decode().rstrip("\n")),"start receipt")
        out[str(file.relative_to(folder))] = data
    return out


def validate_meta(meta):
    check(set(meta)=={"kind","pin","evidence","stopped"} and meta["kind"] in KINDS,"study type")
    check(type(meta["pin"]) is str and HEX.fullmatch(meta["pin"]),"registration")
    stamp = meta["evidence"]
    check(stamp is None if meta["kind"]=="ac" else type(stamp) is str and HEX.fullmatch(stamp),"evidence")
    check(type(meta["stopped"]) is bool and (not meta["stopped"] or meta["kind"] in ("unrelated-repeat",*QUALITY,"history-split","earlier-value","k32-completion","matrix-parity","matrix-plan","turn-window","pointwise",*ATTEMPTS,"staggered-attention","slab-schedule","restore-fit","restore-service","restore-cap","restore-probe","restore-keys","activation-counts","timed-state","launch-footprint","tight-cache","chunk-drain","natural-state","live-budget","backend-clocks")),
          "invalid premature end")
    check(meta["kind"]!="prefix-rejection" or meta["stopped"],"rejected control cannot be complete")


def prior(root,pin,evidence,kinds,allow_stopped=False):
    """Resolve a linked trial by its intact registration. Never accept a path from the plan."""
    check(all(isinstance(s,str) and HEX.fullmatch(s) for s in (pin,evidence)),"bad parent receipt")
    secure(root)
    parents = []
    for d in root.iterdir():
        if not NAME.fullmatch(d.name) or d.is_symlink() or not d.is_dir() or not (d/"index.json").exists():
            continue
        v = parse(read(d/"index.json"))["study"]
        validate_meta(v)
        if v["kind"] in kinds and (allow_stopped or not v["stopped"]) and v["pin"]==pin and v["evidence"]==evidence:
            secure(d/"data")
            check(receipt(read(d/"data"/"plan.json"))==pin,"different parent plan")
            parents.append(d/"data")
    check(len(parents)==1,"missing or ambiguous linked study")
    return [str(parents[0]),pin,evidence]


def parents(root,k,plan):
    if k in LINKED_SCREEN:
        item = plan["screen"]
        return ["--screen",*prior(root,item["plan"],item["evidence"],("selective",),allow_stopped=k in ("schema","active-kv"))]
    if k=="repeat":
        parent,pin,stamp=prior(root,plan["first_pin"],plan["first_evidence"],("selective",))
        return ["--first",parent,"--first-pin",pin,"--first-evidence",stamp]
    if k!="panel":
        return []
    reg = plan["qualification"]
    confirmed = plan["phase"]=="confirmation"
    check(plan["phase"] in ("confirmation","diagnostic"),"unknown retrieval phase")
    if not reg:
        check(not confirmed,"missing prior profile")
        return []
    check(set(reg)==({"seen"} if confirmed else {"seen","diagnostic"}),"unexpected retrieval linkage")
    item = reg["seen"]
    lookup = ["--screen",*prior(root,item["plan"],item["evidence"],("selective","positions"))]
    if confirmed:
        return lookup+["--confirmation"]
    ctrl = reg["diagnostic"]
    return lookup+["--controls",*prior(root,ctrl["plan"],ctrl["evidence"],("panel",))]


def panel_endpoint(doc, pin, stopped):
    """Verify the first failed job or pair ends the panel, even in reversed order."""
    rows, pairs = doc["rows"], doc["pairs"]
    paired = bool(doc["qualification"])
    check(doc["plan_sha256"] == pin and doc["release_qualified"] is False and
          doc["complete"] is (not stopped) and bool(doc["failures"]) is stopped and
          rows and len(rows) == doc["processes"] and
          len(pairs) == (len(rows)//2 if paired else 0), "panel scope or stop status")
    issues = []
    for i, row in enumerate(rows):
        memory = row["sampled_peak_gib"] >= 12
        if row["foreign_markers"] or memory:
            check(i == len(rows)-1, "measurement after failed panel job")
            issues.append(dict(name=row["name"], group=row["group"],
                               privacy=row["foreign_markers"], memory=memory))
    for i, pair in enumerate(pairs):
        left, right = rows[2*i:2*i+2]
        check(left["name"] == right["name"] == pair["name"] and
              left["group"] != right["group"], "panel pairing drift")
        if pair["lost"] or pair["raw_slot_losses"] or pair["lost_checks"]:
            check(2*i+2 == len(rows), "measurement after failed panel pair")
            issues.append(dict(name=pair["name"], quality_loss=True))
    check(issues == doc["failures"] and
          doc["paired_quality_preserved"] is (paired and not stopped),
          "panel failure accounting")


def unrelated_check(doc,p,s,stopped):
    """Only the spent terminal prefix may be stopped. Timing misses do not truncate a pair."""
    u=runpy.run_path(str(SRC/"ProjectUnrelatedRepeat/review.py"))
    base=u["parent"]()
    n=len(doc["runs"])
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]=="unrelated-repeat" and
          doc["n"]==32704 and doc["complete"] is (not stopped) and
          doc["status"]==("failed" if stopped else "complete") and
          doc["original_failure_overturned"] is doc["p95_eligible"] is doc["release_eligible"] is False and
          doc["parent"]==dict(index=u["INDEX"],pin=u["PLAN"],stamp=u["SEAL"],indices=[16,15,15,16]) and
          encode(doc["original"])==encode(base["original"]) and
          encode(doc["quality_per_triplet"])==encode(base["quality"]),"unrelated repeat scope")
    check(((n<4 and isinstance(doc["failure"],dict) and doc["failure"]["index"]==n) if stopped else n==4 and doc["failure"] is None) and
          doc["pending"]==list(range(n+int(stopped),4)) and
          [r["arm"] for r in doc["runs"]]==["10","11","11","10"][:n] and
          doc["tasks"]==doc["matched_active_states"]==3*n and doc["matched_ids"]==56*n and
          doc["correct_stops"]==2*n and doc["correct_triplets"]==0,"unrelated repeat coverage")
    swapped=0
    for i,r in enumerate(doc["runs"]):
        a=r["pressure"]
        prior=doc["runs"][i-1] if i else None
        check(r["index"]==i and r["finish_ns"]==sum(r["pieces_ns"].values()) and
              r["tasks_ns"]["chat_short"]["arrival"]==250000000 and r["retired_slot"]==0 and
              r["final_slots"]==["1","2"] and a["swapouts_pages"]==0 and
              max(r["peak_mlx_bytes"],r["sampled_peak_bytes"])<12<<30 and
              a["gap_ns"]==(r["started_ns"]-prior["ended_ns"] if i else None),"repeat clock or state")
        if i:
            delta=a["start"]["swapouts_pages"]-prior["pressure"]["end"]["swapouts_pages"]
            check(a["gap_swaps"]["swapouts_pages"]==delta>=0,"interprocess swap counter")
            swapped+=delta
    check(doc["interprocess_swapouts_pages"]==swapped and
          doc["comparison_hold"]==("interprocess swapouts" if swapped else None) and
          encode(doc["comparison"])==encode(None if stopped or swapped else u["comparison"](doc["runs"])),
          "repeat timing verdict")
    old=base["rows"]
    gaps=[b["swap_before"]-a["swap_after"] for a,b in zip(old,old[1:])]
    return gaps[15],sum(gaps)


def transfer_check(doc,p,s,stopped,parent):
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]=="transfer-cancel" and
          doc["n"]==32704 and doc["parent"]==parent and doc["prior_32k_a_miss"] is True and
          doc["timing_eligible"] is doc["release_qualified"] is False and
          doc["complete"] is doc["contract_verified"] is (not stopped) and
          bool(doc["failures"]) is stopped and doc["verified"]==len(doc["runs"]) and
          1<=doc["attempted"]<=3 and doc["pending"]==list(range(doc["attempted"],3)),
          "invalid transfer status")
    if stopped:
        check(doc["verified"] in (doc["attempted"]-1,doc["attempted"]) and
              all(f["index"]==doc["attempted"]-1 for f in doc["failures"]),
              "measurement after failed transfer")
        return
    check(doc["attempted"]==doc["verified"]==3 and doc["matched_agent_ids"]==147 and
          doc["committed_chat_ids"]==7 and doc["cancelled_prefix_ids"]==4 and
          doc["total_delivered_ids"]==158 and doc["matched_active_states"]==7,
          "incorrect transfer counts")
    for i, (r,fault) in enumerate(zip(doc["runs"],("success","cancel-gap","cancel-four"),strict=True)):
        check(r["fault"]==fault and r["committed"] is (i==0) and r["transferred"] is (i!=1) and
              r["agent_a_exact"] is False and r["agent_b_exact"] is True and
              r["agent_ids"]==49 and r["chat_ids"]==(7,0,4)[i] and r["cancelled_ids"]==(0,0,4)[i] and
              r["matched_active_states"]==(3,2,2)[i] and
              r["retained"]==(35840+(512 if i==0 else 0))*46080 and
              0<r["sampled_peak_bytes"]<12*2**30 and not r["failures"],
              "transfer cancellation or state mismatch")


def inventory_check(doc,p,s,stopped,parent):
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]=="width-inventory" and
          doc["n"]==32704 and doc["parent"]=={k:parent[k] for k in ("pin","stamp")} and
          doc["whole_device_bound_bytes"] is None and doc["dispatch_authorized"] is
          doc["timing_eligible"] is doc["release_qualified"] is False and
          doc["complete"] is doc["inventory_verified"] is doc["contract_verified"] is (not stopped) and
          bool(doc["failures"]) is stopped and doc["verified"]==len(doc["runs"])<=5,
          "wrong inventory scope")
    if stopped:
        check(doc["failures"][0]["index"] in range(5),"wrong inventory failure")
        return
    check(doc["controls_verified"] and len(doc["runs"])==5 and not doc["pending"] and
          (doc["predictions"],doc["cancelled_prefix_ids"],doc["total_delivered_ids"])==(189,4,193) and
          (doc["matched_predictions"],doc["cache_audits"],doc["matched_active_caches"])==(126,9,6)
          and (doc["admissions"],doc["samples"])==(11,30),"incomplete inventory controls")
    for r,(stored,active) in zip(doc["runs"],((32768,32731),(32768,32731),(512,166),
                                            (36352,34968),(33280,32897)),strict=True):
        x=r["inventory"]
        check(x["active_rows"]==active and x["stored_rows"]==stored and
              x["retained_bytes"]==stored*48640 and x["active_bytes"]==active*48640 and
              x["dispatch_authorized"] is False and x["whole_device_bound_bytes"] is None,
              "inventory accounting")
    shared,private=[r["inventory"] for r in doc["runs"][3:]]
    check(shared["max_accepted_kv_bytes"]==1805<<20 and shared["cancelled_prefix_ids"]==4 and
          shared["paused_unobserved_mapping_bytes"]==30720*48640 and not shared["deferred"] and
          private["deferred"] and private["denied_required_bytes"]==6365<<19,"inventory defer outcome")


def packed_parents(root,parent):
    fast=parent["fast"]
    old=fast["screen"]
    base=prior(root,old["plan"],old["evidence"],("selective",))
    check(Path(base[0])==root/"k32-02/data","wrong shared packed control")
    flags=["--screen",*base]
    for name,kind,record in (("fast","fast-k32",fast),("shared","shared-k32",parent["shared"]),
                             ("receiver","receiver",parent)):
        flags.extend(["--"+name,*prior(root,record["pin"],record["stamp"],(kind,))])
    return flags


def packed_service_check(doc,p,s,stopped,parent):
    timing=runpy.run_path(str(SRC/"ProjectSharedPackedCheck/timing.py"))
    expected={key:parent[key] for key in ("pin","stamp","fast","shared")}
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]=="sharedpacked" and
          doc["n"]==32704 and doc["parent"]==expected and
          doc["timing_eligible"] is doc["release_qualified"] is False and
          doc["complete"] is doc["contract_verified"] is doc["receiver_a_verified"] is (not stopped) and
          bool(doc["failures"]) is stopped and doc["verified"]==len(doc["runs"])<=10,
          "wrong packed service scope")
    rows=doc["runs"]
    check([(r["case_index"],r["arm"]) for r in rows]==timing["ORDER"][:len(rows)] and
          doc["comparison"]==timing["compare"](rows,not stopped),"wrong packed service timings")
    if stopped:
        check(doc["failures"][0]["index"] in range(10),"missing first packed failure")
    else:
        check(doc["controls_verified"] is True and len(rows)==10 and doc["pending"]==[] and
              (doc["predictions"],doc["cancelled_prefix_ids"],doc["total_delivered_ids"])==(378,16,394) and
              (doc["matched_predictions"],doc["cache_audits"],doc["matched_active_caches"])==(252,18,12),
              "missing packed predictions or active states")


def receiver_check(doc,p,s,stopped,parent,*,late=False):
    cutoff=23 if late else 4
    link={k:parent[k] for k in ("pin","stamp")}
    if late:
        link["shared"]=parent["shared"]
        check(doc["feedback_verified"] is (not stopped) and doc["cancel_after"]==23 and
              doc["feedback_scope"]=="logical decode dependency" and doc["ordinal_proof"]==parent["proof"] and
              doc["ordinal_proof"]["first_difference_index"]==21 and
              doc["aborted_cache_observed"] is doc["physical_erasure_verified"] is False,
              "receiver feedback gate")
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]==("late-receiver" if late else "receiver") and
          doc["n"]==32704 and doc["parent"]==link and
          doc["timing_eligible"] is doc["release_qualified"] is False and
          doc["complete"] is doc["contract_verified"] is doc["receiver_a_verified"] is (not stopped) and
          bool(doc["failures"]) is stopped, "wrong receiver outcome")
    if stopped:
        check(doc["failures"][0]["index"] in range(5),"wrong failed receiver")
        return
    check(doc["controls_verified"] is True and doc["verified"]==len(doc["runs"])==5 and not doc["pending"]
          and doc["predictions"]==189 and doc["matched_predictions"]==126 and doc["total_delivered_ids"]==189+2*cutoff and
          doc["cache_audits"]==9 and doc["matched_active_caches"]==6 and doc["cancelled_prefix_ids"]==2*cutoff,
          "incomplete receiver evidence")
    for record,(a,b) in zip(doc["runs"][3:],(("agent_a","agent_b"),("agent_b","agent_a")),strict=True):
        check((record["producer"],record["receiver"])==(a,b) and
              record["exact"]==record["count"]==3 and record["cancelled_prefix_ids"]==cutoff and
              [record["tasks"][k]["slot"] for k in ("agent_a","agent_b","chat_short")]==[0,1,2] and
              [record["tasks"][k]["reused"] for k in (a,b,"chat_short")]==[0,30660,0] and
              record["tasks"][b]["processed"]==2044 and record["required"]==1805<<20 and
              record["retained"]==36352*48640, "receiver direction or budget drift")
        if late:
            check(record["first_private_delivery"]==22 and record["feedback_delivery"]==23 and
                  record["logical_rows_through_feedback"]==32726 and record["aborted_cache_observed"] is False,
                  "late receiver cutoff")


def grouped_check(doc,p,s):
    check(doc["pin"]==p and doc["evidence"]==s and doc["release"] is False and
          type(doc["guarded"]) is bool and type(doc["allow_engine_study"]) is bool,
          "grouped first pass scope")
    if doc["failed"] is not None:
        check(doc["allow_engine_study"] is False and "saved_us" not in doc and "wins" not in doc
              and "pairs" not in doc and doc["exit"]!=0,"invalid timing after grouped failure")
        return
    check(doc["exit"]==0 and doc["positions"]==63 and doc["pairs"]==504 and
          doc["dispatches"]==[25200,22680,47880] and doc["exact_bf16"]==59686502400 and
          doc["exact_fp32"]==928972800 and len(doc["order_median_us"])==2,
          "incomplete grouped comparison")
    eligible=(doc["guarded"] and doc["saved_us"]>=600 and doc["saved_pct"]>=5 and
              doc["wins"]>=378 and min(doc["worst_omission_us"],*doc["order_median_us"])>0)
    check(doc["allow_engine_study"] is eligible,"incorrect grouped decision")


def rolling_check(doc,p,s):
    check(doc["registration"]==p and doc["evidence_sha256"]==s and
          doc["eligible_for_release"] is doc["reader_test_authorized"] is False and
          doc["real_checkpoint"] is doc["synthetic_activations"] is doc["all_exact"] is True and
          doc["fp32_products"]==84 and doc["checked_bf16_outputs"]==1200 and doc["swapouts"]==0 and
          doc["power"]=="AC Power" and set(doc["lengths"])=={"8192","32704"},
          "rolling prefetch coverage")
    for n,bps in (("8192",372),("32704",499)):
        row=doc["lengths"][n]
        data=row["all_roles"]
        a,b=data["twice_median_sum_ns"]
        eligible=(10000*(a-b)>=bps*a and data["wins"]>=4 and data["full_wins"]>=2 and
                  min(data["ab_saved_pct"],data["ba_saved_pct"])>0 and data["no_extra_growth"]
                  and row["proxy_saved_pct"]>=3)
        check(row["minimum_bps"]==bps and row["screen_pass"] is eligible and
              abs(100*(a-b)/a-data["saved_pct"])<1e-10,"rolling prefetch decision")


def operands_check(doc,p,s):
    rolling_check(doc,p,s)
    check(doc["study"]=="mixed-operands" and doc["basis_fp32_words"]==16384 and
          doc["mixed_basis_sha256"]=="a95851b3e58f598bf183d9734b8bbd03f45804efd89b803dd32865b6113f1f96",
          "mixed operand witness")


def stagger_check(doc,p,s,stopped,kind="staggered-attention"):
    """Independently price complete pairs. Never credit a prefix or a short fallback."""
    scheduled=kind=="slab-schedule"
    check(kind in ("staggered-attention","slab-schedule") and
          (doc.get("study")=="direct-visible-slabs" and doc.get("reader_authorized") is False
           if scheduled else "study" not in doc and "reader_authorized" not in doc),
          "different attention trial")
    method="scheduled" if scheduled else "staggered"
    g=doc["progress"]
    rows=doc["by_shape"]
    c=doc["clock"]
    check(type(stopped) is bool and doc["complete"] is (not stopped) and
          doc["pin"]==p and doc["evidence_sha256"]==s and doc["synthetic"] is True and
          doc["promotion"] is doc["eligible_for_release"] is False and doc["trailing_bytes"]==0 and
          type(rows) is list and len(rows)==g["shapes"]<=g["started"]<=18 and
          g["shapes"]*16<=g["completed_timed_samples"]<=g["started"]*16 and
          all(type(v) is int and v>=0 for v in g.values()),"staggered workload")
    if stopped:
        check(doc["advance_to_first_reads"] is False and type(doc["failures"]) is list and
              bool(doc["failures"]) and not (set(doc)&{"long_totals","long_by_order",
              "extra_growth_shapes","scenario_saved_s_if_proportional"}),"stopped staggered comparison")
        check(("interrupted" in doc["failures"]) if c is None else
              (c["registration"]==p and (c["exit"]!=0 or c["unchanged"] is not True or
               c["end_power"]!="AC Power" or c["swapouts"]!=0 or c["elapsed_ns"]>360_000_000_000
               or abs(c["elapsed_ns"]-c["wall_ns"])>=500_000_000)),
              "no recorded staggered failure")
        return
    check(doc["failures"]==[] and doc["first_failure"] is None and c is not None and
          c["registration"]==p and c["start_power"]==c["end_power"]=="AC Power" and
          type(c["exit"]) is type(c["swapouts"]) is int and c["exit"]==c["swapouts"]==0 and
          c["unchanged"] is True and 0<g["peak"]<12<<30 and
          0<g["timed_ns"]+g["converter_only_ns"]<c["elapsed_ns"]<=360_000_000_000 and
          abs(c["elapsed_ns"]-c["wall_ns"])<500_000_000,"staggered environment")
    counts=dict(shapes=18,started=18,kv_words=602869760,fp32_words=216971776 if scheduled else 424364544,route_words=1178368,
                short_fallback_words=31452160,unsupported_checks=324,output_words=188426240,
                completed_timed_samples=288)
    check(all(g[k]==v for k,v in counts.items()),"staggered comparison counts")
    methods=("resident",method)
    geometry=[(n,start,min(w,n-1-start)) for n,w in ((8192,2048),(32704,2044))
              for start in range(w,n-1,w)]
    growth=[]
    ns=conversions=0
    for r,(n,start,m) in zip(rows,geometry,strict=True):
        mem=r["peak_growth_bytes"]
        check((r["n"],r["start"],r["m"])==(n,start,m) and set(mem)==set(r["times"])==set(methods)
              and all(type(v) is int and 10240*m<=v<=g["peak"] for v in mem.values())
              and type(r["converter_only_ns"]) is int and r["converter_only_ns"]>0,"staggered geometry")
        if mem[method]>mem["resident"]:
            growth.append(dict(n=n,start=start,m=m,delta_bytes=mem[method]-mem["resident"]))
        conversions+=r["converter_only_ns"]
        for samples in r["times"].values():
            check(type(samples) is list and len(samples)==8 and
                  all(type(x) is int and x>0 for x in samples),"staggered sample times")
            ns+=sum(samples)
    check((ns,conversions)==(g["timed_ns"],g["converter_only_ns"]) and
          encode(growth)==encode(doc["extra_growth_shapes"]),"staggered clocks or memory")
    def price(indices):
        a,b=(sum(sum(sorted(row["times"][method][i] for i in indices)[len(indices)//2-1:len(indices)//2+1])
                 for row in rows[3:]) for method in methods)
        work=10909070663680
        return dict({method+"_x2_ns":b},resident_x2_ns=a,saved_pct=100*(a-b)/a,faster=b<a,
                    at_least_ten_percent=10*b<=9*a,useful_ops=work,useful_tops=[work/(500*t) for t in (a,b)])
    total=price(range(8))
    orders={"resident_first":price((0,3,5,6)),method+"_first":price((1,2,4,7))}
    gate=total["at_least_ten_percent"] and all(x["faster"] for x in orders.values()) and not growth
    check(encode(doc["long_totals"])==encode(total) and encode(doc["long_by_order"])==encode(orders)
          and doc["advance_to_first_reads"] is gate,"staggered order or advancement")


def panel_attention_check(doc,p,s):
    check(doc["registration"]==p and doc["evidence_sha256"]==s and doc["synthetic"] is True and
          doc["methods"]==["resident","paired"] and doc["eligible_for_release"] is False and
          doc["shapes"]==18 and doc["pairs"]==144 and doc["trials"]==288 and
          doc["unsupported_checks"]==324 and doc["kv_words"]==602869760 and
          doc["attention_words_per_pass"]==188426240 and doc["short_fallbacks"]==3 and
          doc["short_fallback_words"]==31452160 and doc["power"]=="AC Power" and not doc["swapouts"]
          and doc["exact"] is (not doc["failures"]) and doc["minimum_long_saving_pct"]==10 and
          doc["mlx_active_below_cap"] is (doc["max_mlx_active"]<12<<30) and
          set(doc["long_by_order"])=={"resident_first","paired_first"},"paired panel workload")
    rates=[doc["long_totals"],*doc["long_by_order"].values()]
    for q in rates:
        a,b=q["resident_x2_ns"],q["paired_x2_ns"]
        check(type(a) is type(b) is int and min(a,b)>0 and q["faster"] is (b<a) and
              q["at_least_ten_percent"] is (10*b<=9*a) and
              abs(q["saved_pct"]-100*(a-b)/a)<1e-10,"panel durations")
    ok=doc["exact"] and doc["mlx_active_below_cap"] and rates[0]["at_least_ten_percent"] and all(
        q["faster"] for q in rates[1:])
    check(doc["advance_to_first_reads"] is ok and (doc["proxy_if_proportional"] is None)==(not ok),
          "paired panel advancement")


def tile_check(doc,p,s):
    check(doc["registration"]==p and doc["evidence_sha256"]==s and
          doc["eligible_for_release"] is doc["reader_test_authorized"] is False and
          doc["real_checkpoint"] is doc["synthetic_activations"] is doc["all_exact"] is True and
          doc["fp32_products"]==84 and doc["checked_bf16_outputs"]==1200 and
          doc["logical_inverse_bytes"]==2*7245987840 and doc["swapouts"]==0 and
          doc["power"]=="AC Power" and set(doc["lengths"])=={"8192","32704"},
          "invalid compressed tile scope")
    for length,minimum in (("8192",372),("32704",499)):
        r=doc["lengths"][length]
        q=r["all_roles"]
        a,b=q["twice_median_sum_ns"]
        gate=(10000*(a-b)>=minimum*a and q["wins"]>=4 and q["full_wins"]>=2 and
              min(q["ab_saved_pct"],q["ba_saved_pct"])>0 and q["no_extra_growth"])
        check(r["minimum_bps"]==minimum and r["resident_screen_pass"] is gate and
              r["second_copy_bytes"]==7245987840 and not r["duplicate_fits"] and
              r["scenarios"]["resident"]["charged_ns"]==0 and
              r["scenarios"]["resident"]["clears_3pct"] is gate and
              r["scenarios"]["one_pass"]["charged_ns"]==r["one_pass_ns"] and
              r["scenarios"]["one_verified_pass"]["charged_ns"]==r["one_pass_ns"]+r["cpu_inverse_ns"] and
              r["scenarios"]["chunk_major"]["charged_ns"]==r["one_pass_ns"]*(4 if length=="8192" else 16),
              "tile admission or charge drift")


def private_check(k,doc):
    r=doc["summary"]
    n=r["n"]
    check(r["complete"] and r["processes"]==len(doc["runs"])==16 and
          r["profile"]=="screen" and r["correct_chats"]==16 and
          r["release_qualified"] is r["paired_p95_established"] is False,"private screen scope")
    if k=="prompt-polling":
        cls=runpy.run_path(str(SRC/"ProjectPromptPolling/study.py"))["Polling"]
        check(n==8192 and r["loaded"]==16 and not r["standalone"] and
              r["operational_recommendation"] is False and
              r["delivered_ids"]==1008 and r["all_correct"]==r["matched_active_states"]==48 and
              len(r["pairs"])==8 and len(r["change_bytes"])==4,"prompt opportunity scope")
    else:
        check(k=="private-service","unknown private experiment")
        cls=runpy.run_path(str(SRC/"ProjectPrivateService/study.py"))["Head"]
        check(n in (8192,32704) and r["loaded"]==r["standalone"]==8 and
              r["preloads"]==r["matched_vectors"]==16 and r["warmup_ids"]==112 and
              r["matched_active_states"]==32 and r["known_agent_a_miss"] is (n==32704) and
              r["delivered_ids"]==(560 if n==8192 else 504) and r["all_correct"]==(32 if n==8192 else 24)
              and (n==8192 or not r["advance"]),"private final vector scope")
        for key,groups in r["by_arm"].items():
            for v in groups.values():
                count=32 if key=="tail32" else (128 if n==8192 else 160)
                check(v["count"]==4 and v["projected_rows"]==count
                      and v["nominal_logits_bytes"]==151936*count*2,"private output dimensions")
    check(encode(cls.outcome(doc["runs"],dict(n=n,profile="screen")))==encode(r),
          "changed private service clocks or memory")
    if r["advance"]:
        check(r["eligible"] and r["all_in_stage"] and not r["memory_regressions"] and
              not r["swapouts"] and not r["missed_polls"] and r["peak_gib"]<12,
              "invalid private service decision")


def regions_check(doc,p,s,stopped):
    check(doc["pin"]==p and doc["stamp"]==s and doc["profile"]=="keyregions" and
          doc["n"]==32704 and doc["stage"]=="e70c87a0dc9b5ab8a1c34bcf10eb6b0601df5a86280697a9b5e05a61f301902f" and
          doc["complete"] is (not stopped) and bool(doc["failures"]) is stopped and
          doc["timing_eligible"] is doc["release_qualified"] is False and
          set(doc["parents"])=={"screen","GG","KK"}, "key region registration")
    runs=doc["runs"]
    check(len(runs)==doc["verified"] and 0<=len(runs)<=8 and (stopped or len(runs)==8),
          "key region coverage")
    first_failure=doc["failures"][0]["index"] if stopped else 8
    check((not stopped or 0<=first_failure<8 and first_failure in (len(runs),len(runs)-1)) and
          doc["controls_verified"] is (first_failure>=4), "key region control gate")
    observed=[dict(index=r["index"],reason=f) for r in runs for f in r["failures"]]
    check(doc["pending"]==list(range(first_failure+1,8)) and
          (doc["failures"]==observed if first_failure<len(runs) or not stopped else
           not observed and len(doc["failures"])==1), "key region first failure or pending")
    helper=runpy.run_path(str(SRC/KINDS["key-regions"]))
    for i,row in enumerate(runs):
        check((row["index"],row["case"],row["mode"])==(i,("agent_a","agent_b")[i%2],
              ("GG","KK","KG","GK")[i//2]) and bool(row["failures"]) is (i==first_failure),
              "key region order")
        q=row["quality"]
        check(len(q["fields"])==4 and sum(q["counts"].values())==4 and
              all(q["counts"][k]==sum(x["status"]==k for x in q["fields"].values())
                  for k in ("correct","shifted","missing")) and
              q["exact_and_stopped"] is bool(q["exact"] and q["stop_id"]), "key region fields")
        for base in ("GG","KK"):
            diff=row["versus"][base]
            full,through=diff["first_id"],diff["first_through_stop"]
            check((full is None or type(full) is int and 0<=full<64) and
                  (through is None and (full is None or q["stop_index"] is not None and full>q["stop_index"])
                   or type(through) is int and through==full and
                   (q["stop_index"] is None or through<=q["stop_index"])), "key region difference boundary")
        if i<first_failure:
            check(q["visible"] and q["stop_id"] and not row["versus"]["GG"]["losses"] and
                  (i>=4 or row["versus"][row["mode"]]["first_id"] is None and
                  q["counts"]["correct"]==(0 if i==0 else 4)), "key region regression")
    check(doc["totals"]==helper["totals"](runs) and
          doc["mixed"]==helper["disposition"](runs,not stopped), "key region verdict")


def choice_check(doc,p,s,stopped):
    rows=doc["cases"]
    check(doc["plan_sha256"]==p and doc["evidence_sha256"]==s and
          doc["complete"] is (not stopped) and doc["original_gate_unchanged"] is True and
          doc["timing_eligible"] is doc["release_qualified"] is doc["eligible_for_unseen"] is doc["assisted"] is False
          and doc["documents"]==1 and doc["units"]=="pre_argmax_bf16_logits" and
          1<=len(rows)<=6 and doc["pending"]==list(range(len(rows),6)) and
          (stopped or len(rows)==6) and bool(doc["failures"]) is stopped and
          doc["failures"]==[dict(index=i,codes=x["failures"]) for i,x in enumerate(rows) if x["failures"]],
          "choice diagnostic scope")
    names=("sham","original","exchange")
    for i,row in enumerate(rows):
        n=i//2
        check((row["index"],row["name"],row["mode"])==(i,names[n],("off","on")[i%2]) and
              (not row["failures"] or i==len(rows)-1),"choice schedule")
        if row["failures"]:
            continue
        check(row["arm"]=="k32" and len(row["token_ids"])==64 and
              (row["correct_positions"],row["state"]["stop_index"],row["exact"])==
              ((6,48,False),(7,48,False),(8,55,True))[n],"choice output")
        if i%2:
            check(row["token_ids"]==rows[i-1]["token_ids"] and row["off_index"]==i-1 and
                  row["matching_planes_per_snapshot"]==240,"choice pair drift")
    check(len(doc["pairs"])==(len(rows)-int(stopped))//2,"choice pair count")
    payloads={}
    for i,pair in enumerate(doc["pairs"]):
        on=rows[i*2+1]
        check(pair["name"]==names[i] and pair["indices"]==[i*2,i*2+1] and
              pair["scratch_delta_bytes"]==622592 and pair["correct_positions"]==on["correct_positions"]
              and pair["first_wrong_index"]==(42,48,None)[i] and pair["stop_index"]==on["state"]["stop_index"]
              and pair["decisions"]==on["decisions"] and [d["index"] for d in pair["decisions"]]==[42,48],
              "choice provenance")
        for d in pair["decisions"]:
            j=d["index"]
            key=d["payload_sha256"]
            check(HEX.fullmatch(key) and key!="0"*64, "choice payload identity")
            observation=(d["selected"],d["emitted"],d["runner_up_bf16"])
            if key in payloads:
                check(payloads[key]==observation,"conflicting choice summaries for one vector")
                raise ValueError("repeated choice vector across distinct decisions")
            payloads[key]=observation
            a,b=(17,22) if j==42 else (220,151645)
            tokens={x["id"]:x for x in d["selected"]}
            check(len(tokens)==len(d["selected"])==13 and set(tokens)=={*range(15,25),220,151643,151645},
                  "choice token coverage")
            def word(t):
                w=tokens[t]["bf16"]
                check(type(w) is int and 0<=w<65536 and w&0x7f80!=0x7f80 and
                      struct.unpack(">f",(w<<16).to_bytes(4,"big"))[0]==tokens[t]["score"],
                      "choice BF16 word")
                return -(w&32767) if w&32768 else w
            ordered={token:word(token) for token in tokens}
            strongest=max((151643,151645),key=ordered.__getitem__)
            check(d["best_stop"]==strongest,"choice best stop")
            for label,left,right in (("expected_minus_alternative",a,b),("space_minus_best_stop",220,strongest)):
                steps=ordered[left]-ordered[right]
                check(d[label]==dict(raw=tokens[left]["score"]-tokens[right]["score"],bf16_steps=steps,
                                      separation="tie" if steps==0 else "adjacent" if abs(steps)==1 else "multiple"),
                      "choice contrast")
            check(d["eligible"] is True and d["prefix"]==("already_wrong" if i==0 and j==48 else "correct")
                  and (d["expected"],d["alternative"])==(a,b) and d["emitted"]==on["token_ids"][j]
                  and d["expected_minus_alternative"]["raw"]==tokens[a]["score"]-tokens[b]["score"]
                  and tokens[d["emitted"]]["rank"]==1 and d["winner_minus_runner_up"]["raw"]>=0,
                  "choice score or conditioning")


def layer_check(doc,p,s,stopped):
    rows=doc["cases"]
    check(doc["plan_sha256"]==p and doc["evidence_sha256"]==s and
          doc["complete"] is (not stopped) and doc["original_gate_unchanged"] is True and
          doc["assisted"] is doc["supplied_history"] is doc["eligible_for_unseen"] is False and
          doc["timing_eligible"] is doc["release_qualified"] is False and
          doc["documents_planned"]==2 and doc["questions_planned"]==4 and
          1<=len(rows)<=12 and doc["pending"]==list(range(len(rows),12)) and
          (stopped or len(rows)==12) and len(doc["failures"])==int(stopped) and
          doc["first_failure"]==(doc["failures"][0] if stopped else None),"layer scope")
    if stopped:
        a=doc["first_failure"]
        check(a["index"]==len(rows)-1 and a["codes"]==rows[-1]["failures"] and
              a["name"]==rows[-1]["name"] and a["mode"]==rows[-1]["mode"],"removed loss")
    study=runpy.run_path(str(SRC/"ProjectLayerHistory/review.py"))
    check(doc["k32_pin"]==study["O"]["OLD"] and doc["k32_evidence"]==study["O"]["EVIDENCE"] and
          doc["parent_pin"]==study["E"]["PIN"] and doc["parent_evidence"]==study["E"]["EVIDENCE"],
          "layer anchors")
    for i,r in enumerate(rows):
        name,mode=study["SCHEDULE"][i]
        check(r["index"]==i and r["name"]==name and r["mode"]==mode and
              bool(r["failures"]) is (stopped and i==len(rows)-1),"layer attempt")
        if "token_ids" not in r:
            check(r["failures"],"unrecorded output")
            continue
        z=r["state"]
        check(len(r["token_ids"])==64 and r["arm"]=="k32" and
              len(r["slots"])==8 and r["correct_positions"]==sum(t["official"] for t in r["slots"].values())
              and z["prompt_rows"]==32704 and z["final_rows"]==32767 and z["ledger"]==study["budget"](mode)
              and z["historical_attention_calls"]==(0 if mode=="reference" else 585)
              and z["anchor_match"] is (r["token_ids"]==study["anchor"](name)),"layer score or route")
        if r["failures"]:
            continue
        check(max(r["peak_bytes"],r["resident_bytes"],r["phys_footprint_peak_bytes"],
                  z["mlx_peak_bytes"])<12<<30 and r["swapouts"]==0,"layer memory")
        if mode!="bf16":
            check(z["anchor_match"] and r["correct_positions"]==(8,6,7,8)[i//3],"anchor coverage")
        if mode=="reference":
            continue
        ref=rows[i-i%3]
        comp=r["comparison"]
        check(not comp["state_holds"] and comp["same_64_ids"] is (r["token_ids"]==ref["token_ids"]),
              "state check mismatch")
        if mode=="rounded":
            check(comp["same_64_ids"] and all(z[key+"_sha256"]==ref["state"][key+"_sha256"] and
                  comp[key]["different_planes"]==0 for key in ("prefill","final")),"control drift")
        else:
            check(comp["first_seam_contrast"] and min(z["changed_key_words"],z["changed_value_words"])>0 and
                  r["exact"] and r["correct_positions"]==8 and r["visible_ids"]==55 and
                  r["stop"]==151645 and not r["quality"]["quality_holds"] and
                  all(slot[k] for slot in r["slots"].values() for k in ("official","raw_slot","anywhere")),
                  "incomplete layer recovery")
    expected=[]
    for i in range(0,len(rows),3):
        q=rows[i:i+3]
        expected.append(dict(name=q[0]["name"],indices=[r["index"] for r in q],
            accepted=len(q)==3 and not q[-1]["failures"],
            controls_match=len(q)>=2 and all(not r["failures"] for r in q[:2]),
            quality=q[-1].get("quality")))
    check(doc["triplets"]==expected,"lost control or quality evidence")


def early_check(doc,p,s,stopped):
    rows=doc["cases"]
    check(doc["plan_sha256"]==p and doc["evidence_sha256"]==s and
          doc["complete"] is (not stopped) and doc["original_gate_unchanged"] is True and
          doc["timing_eligible"] is doc["release_qualified"] is doc["eligible_for_unseen"] is False and
          doc["documents"]==1 and 1<=len(rows)<=9 and doc["pending"]==list(range(len(rows),9)) and
          (stopped or len(rows)==9) and bool(doc["failures"]) is stopped and
          doc["failures"]==[dict(index=i,codes=x["failures"]) for i,x in enumerate(rows) if x["failures"]],
          "early key result scope")
    questions=("sham","original","exchange")
    modes=("reference","shadow","bf16")
    seen=[]
    for i,r in enumerate(rows):
        case=questions[i//3]
        check((r["index"],r["name"],r["mode"],r["arm"])==(i,case,modes[i%3],"k32") and
              (not r["failures"] or i==len(rows)-1),"unexpected early key launch")
        if "token_ids" not in r:
            check(r["failures"],"missing trajectory")
            continue
        check(len(r["token_ids"])==64 and
              r["correct_positions"]==sum(slot["official"] for slot in r["slots"].values()),
              "early key trajectory or score")
        if i%3==1 and not r["failures"]:
            check(rows[i-1]["token_ids"]==r["token_ids"] and r["comparison"]["controls_match"] is True,
                  "shadow disagrees")
        if i%3!=2:
            continue
        a=rows[i-2]
        comp=r.get("comparison")
        if comp:
            diff=[j for j,(before,after) in enumerate(zip(a["token_ids"],r["token_ids"],strict=True))
                  if before!=after]
            check(comp["differing_indices"]==diff and comp["first_difference"]==(diff[0] if diff else None)
                  and comp["candidate_checked"] is comp["controls_match"] is True and
                  all(comp[f"same_prefix_to_{k}"] is (a["token_ids"][:k]==r["token_ids"][:k]) for k in (42,48)),
                  "early key divergence")
        if not r["failures"]:
            retained=all(not slot[key] or r["slots"][name][key] for name,slot in a["slots"].items()
                         for key in ("official","raw_slot","anywhere"))
            check(comp and not r["quality"]["quality_holds"] and retained and
                  r["visible"] and r["stop"]==a["stop"] and r["stop"] is not None and
                  r["shape"]=="plain" and not r["malformed_runs"] and r["numeric_runs"]>=a["numeric_runs"] and
                  (not a["format_ok"] or r["format_ok"]) and (not a["exact"] or r["exact"]) and
                  (case!="sham" or (r["slots"]["Birch"]["slot"]==7 and
                   all(r["slots"]["Birch"][k] and not a["slots"]["Birch"][k] for k in ("official","raw_slot")))) and
                  (r["exact"] if case=="exchange" else r["correct_positions"]>a["correct_positions"]),
                  "unverified key improvement")
        seen.append(dict(name=case,indices=[i-2,i-1,i],comparison=comp,
                         quality=r.get("quality"),accepted=not r["failures"]))
    check(doc["triplets"]==seen,"early key triplet status")


def value_check(doc,p,s,stopped):
    # Same order, stopping, scoring, prefix and shadow gates as the key probe.
    early_check(doc,p,s,stopped)
    cases=doc["cases"]
    comparable=(len(cases)>=3 and cases[2].get("comparison",{}).get("candidate_checked") is True and
                cases[2]["failures"]==cases[2]["quality"]["quality_holds"])
    check(doc["plane"]=="value" and "birch_not_recovered" in doc["key_sham_holds"] and
          doc["sham_comparable"] is comparable and doc["independently_qualified"] is False and
          (stopped or comparable) and HEX.fullmatch(doc["key_sham_ids_sha256"]) and
          all(c["value_tag"]==(0,0xb610,0xb611)[i%3] for i,c in enumerate(cases) if "token_ids" in c),
          "incorrect value witness, decision or parent")


def question_check(doc,p,s,stopped):
    # Extend the existing safeguards without changing how the original answers are scored.
    triplets=doc["triplets"]
    reduced=[{k:v for k,v in t.items() if k!="resource_observations"} for t in triplets]
    early_check(dict(doc,triplets=reduced),p,s,stopped)
    check(doc["independently_qualified"] is doc["assisted"] is doc["hardware_visits_measured"] is False
          and "birch_not_recovered" in doc["keys"]["holds"] and
          all(HEX.fullmatch(doc[k]) for k in ("parent_pin","parent_evidence","order_pin","order_evidence")),
          "question diagnostic scope")
    for t in triplets:
        rows=[doc["cases"][i] for i in t["indices"]]
        reads=[dict(mode=r["mode"],sampled_bytes=r["peak_bytes"],footprint_high_water=r["phys_footprint_peak_bytes"],
                    mlx_prefill_peak=r["state"]["mlx_prefill_peak_bytes"],carry_owned=r["state"]["owned_peak_bytes"],
                    boundary_mlx_active=r["state"]["boundary_mlx_active_bytes"]) for r in rows]
        check(reads==t["resource_observations"] and [x["carry_owned"] for x in reads]==[0,10321920,10321920],
              "incorrect precision accounting")
        if t["accepted"]:
            c=t["comparison"]
            layers=c["changed_attention_layers"]
            check(rows[2]["exact"] and rows[2]["correct_positions"]==8 and
                  layers==sorted(set(layers)) and layers and
                  0<=c["first_attention_difference"]==layers[0]<=layers[-1]<40 and
                  all(r["state"]["prefix_sha256"]==c["prefix_sha256"] for r in rows) and
                  all(max(x["sampled_bytes"],x["footprint_high_water"],x["mlx_prefill_peak"])<12<<30 and
                      x["boundary_mlx_active"]-reads[0]["boundary_mlx_active"]<4184064 for x in reads),
                  "unsubstantiated final query")


def history_parents(root,plan):
    check(plan["study"]=="generated-history" and plan["source_tokens"]=="own_previous_only" and
          plan["supplied_history"] is False and plan["first_eligible_prediction"]==2 and
          plan["sidecar_bytes"]==10321920 and plan["witness_bytes"]==10485760 and
          plan["required_exact"] is True and plan["required_stop_index"]==55 and
          plan["required_control_prefix"]=={"sham":42,"original":48,"exchange":56},
          "changed history registration")
    args=[]
    for key,kind in (("keys","early-keys"),("values","tail-values"),("question","question-precision")):
        item=plan[key]
        check("birch_not_recovered" in item["holds"],"require a scored negative")
        parent=prior(root,item["pin"],item["evidence"],(kind,),allow_stopped=True)
        check(parse(read(Path(parent[0]).parent/"index.json"))["study"]["stopped"] is True,
              "generated history requires three negative parents")
        args.extend(["--"+key,*parent])
    return args


def history_check(doc,p,s,stopped):
    plain=[{k:v for k,v in t.items() if k!="observations"} for t in doc["triplets"]]
    early_check(dict(doc,triplets=plain),p,s,stopped)
    check(doc["independently_qualified"] is doc["assisted"] is doc["supplied_history"] is False
          and all("birch_not_recovered" in doc[k]["holds"] for k in ("keys","values","question"))
          and (doc["parent_pin"],doc["parent_evidence"])==(doc["question"]["pin"],doc["question"]["evidence"]),
          "wrong history parents or scope")
    for t in doc["triplets"]:
        a,b,c=rows=[doc["cases"][i] for i in t["indices"]]
        obs=[dict(mode=r["mode"],first_difference=r["first_difference_from_order"],
                  stop_callback_ns=r["state"]["stop_callback_ns"],forced_callback_ns=r["state"]["last_callback_ns"],
                  sampled_bytes=r["peak_bytes"],footprint_high_water=r["phys_footprint_peak_bytes"],
                  mlx_prefill_peak=r["state"]["mlx_prefill_peak_bytes"],payload_bytes=r["state"]["sidecar_bytes"],
                  witness_bytes=r["state"]["witness_bytes"]) for r in rows]
        check(t["observations"]==obs and [x["payload_bytes"] for x in obs]==[0,10321920,10321920]
              and [x["witness_bytes"] for x in obs]==[0,10485760,10485760],"history accounting mismatch")
        if t["accepted"]:
            comp=t["comparison"]
            end={"sham":42,"original":48,"exchange":56}[t["name"]]
            check(c["exact"] and c["correct_positions"]==8 and c["state"]["stop_index"]==55 and
                  a["token_ids"][:end]==c["token_ids"][:end] and
                  all(r["state"]["prefill_sha256"]==comp["prefill_sha256"] for r in rows) and
                  all(comp["changed_samples"][k]>0 for k in ("changed_k","changed_v")) and
                  all(max(x["sampled_bytes"],x["footprint_high_water"],x["mlx_prefill_peak"])<12<<30 for x in obs),
                  "unsupported generated history improvement")


def recall_check(data,plan,doc,pin,stamp,stopped):
    return runpy.run_path(str(SRC/"ProjectRecallReadback/check.py"))["planes"](
        data,plan,doc,pin,stamp,stopped)


def older_values(root,plan,doc=None,meta=None):
    v=runpy.run_path(str(SRC/"ProjectOlderCheck/review.py"))
    flags=v["resolve"](root,plan,prior,older_parents,older_check,parse)
    if doc is not None:
        v["validate"](plan,doc,meta["pin"],meta["evidence"],meta["stopped"],older_check)
    return flags


def older_parents(root,plan):
    """Resolve each prerequisite using its data receipt, without taking paths from the plan."""
    study=runpy.run_path(str(SRC/KINDS["older-keys"]))
    v=study["R"]
    _,active=v["anchors"]()
    keys,values=plan["keys"],plan["values"]
    study["qualify"](keys,values,active)
    check(plan["study"]=="older-keys" and plan["stager"]==study["STAGER"] and
          plan["review"]==study["REVIEW"] and plan["stage"]==study["STAGE"] and
          plan["runner"]==receipt(read(SRC/KINDS["older-keys"])) and
          plan["swift"]==study["SWIFT"] and plan["reuse"]==[v["BASE"],study["QUESTION"]] and
          plan["choice_index"]==v["CHOICE"] and plan["order_index"]==v["V"]["INDEX"] and
          (plan["order_pin"],plan["order_evidence"])==(v["E"]["PIN"],v["E"]["EVIDENCE"]) and
          (plan["parent_pin"],plan["parent_evidence"])==(values["pin"],values["evidence"]) and
          plan["layers"]==v["LAYERS"] and plan["interval"]==[0,32640] and plan["cut"]==32746 and
          plan["visits"]==387072 and plan["first_difference"]==42 and plan["required_stop_index"]==55 and
          plan["require_exact"] is plan["halt_on_first_failure"] is True and
          plan["supplied_history"] is plan["assisted"] is False and
          plan["max_gpu_pct"]==15 and plan["cap_exclusive"]==12<<30 and
          plan["timing_eligible"] is plan["release_qualified"] is plan["eligible_for_unseen"] is False and
          len(plan["jobs"])==3,"older key registration")
    for i,job in enumerate(plan["jobs"]):
        check((job["index"],job["name"],job["mode"],job["group"],job["n"])==
              (i,"sham",v["SCHEDULE"][i][1],"k32",32704) and
              job["prompt_file_sha256"]==v["PROMPT"] and
              job["command"]==["probe","sham.ids.json","--kv-bits","4","--max-tokens","64"] and
              plan["budgets"][job["mode"]]==v["budget"](job["mode"]),"older key job")
    for name,kind,stamp in (("choice-01","choice-margin",v["CHOICE"]),("order-01","list-order",v["V"]["INDEX"])):
        raw=read(root/name/"index.json")
        check(receipt(raw)==stamp,"changed older key anchor")
        x=parse(raw)["study"]
        origin=prior(root,x["pin"],x["evidence"],(kind,))
        check(Path(origin[0])==root/name/"data","wrong older key anchor")
    args=[]
    for name,kind in (("keys","early-keys"),("values","tail-values")):
        link=plan[name]
        parent=prior(root,link["pin"],link["evidence"],(kind,),allow_stopped=True)
        path=Path(parent[0])
        source=parse(read(path/"plan.json"))
        check(parse(read(path.parent/"index.json"))["study"]["stopped"] is True and
              source["stage"]==link["stage"] and source["registered_cli"]["k32"]==link["binary"] and
              (path==root/"early-02/data" if name=="keys" else source["keys"]==keys),
              "wrong older key negative")
        args.extend(["--"+name,*parent])
    return args


def older_check(doc,p,s,stopped):
    v=runpy.run_path(str(SRC/"ProjectOlderKeys/review.py"))
    ids,active=v["anchors"]()
    rows=doc["cases"]
    issues=[dict(index=i,codes=r["failures"]) for i,r in enumerate(rows) if r["failures"]]
    check(doc["plan_sha256"]==p and doc["evidence_sha256"]==s and
          doc["complete"] is doc["within_document_review_only"] is (not stopped) and
          doc["assisted"] is doc["supplied_history"] is doc["timing_eligible"] is
          doc["release_qualified"] is doc["eligible_for_unseen"] is doc["independently_qualified"] is False
          and doc["original_gate_unchanged"] is True and doc["documents"]==1 and
          (doc["keys"]["pin"],doc["keys"]["evidence"])==v["KEY_PINS"] and
          doc["choice_index"]==v["CHOICE"] and (doc["order_pin"],doc["order_evidence"])==
          (v["E"]["PIN"],v["E"]["EVIDENCE"]) and
          1<=len(rows)<=3 and (stopped or len(rows)==3) and doc["pending"]==list(range(len(rows),3))
          and len(issues)==int(stopped) and doc["failures"]==issues and
          doc["first_failure"]==(issues[0] if issues else None),"older key scope")
    triplets=[]
    for i,r in enumerate(rows):
        mode=v["SCHEDULE"][i][1]
        check((r["index"],r["name"],r["arm"],r["mode"])==(i,"sham","k32",mode) and
              (not r["failures"] or i==len(rows)-1),"older key attempt")
        if "token_ids" not in r:
            check(r["failures"],"unrecorded older key attempt")
            continue
        stream,z=r["token_ids"],r["state"]
        stop=next((j for j,t in enumerate(stream) if t in (151643,151645)),None)
        changed=[j for j,(x,y) in enumerate(zip(ids,stream,strict=True)) if x!=y]
        check(v["O"]["lib"]["valid_ids"](stream,64) and
              r["predictions_sha256"]==z["predictions_sha256"]==v["O"]["stamp"](stream) and
              r["differences_vs_anchor"]==changed and z["stop_index"]==stop and
              z["stop_callback_ns"]==(r["callback_ns"][stop] if stop is not None else None) and
              r["visible_ids"]==(64 if stop is None else stop) and
              r["stop"]==(None if stop is None else stream[stop]) and len(r["slots"])==8 and
              r["correct_positions"]==sum(a["official"] for a in r["slots"].values()) and
              z["ledger"]==v["budget"](mode) and z["visits"]==(387072 if i else 0) and
              (z["prompt_rows"],z["final_rows"])==(32704,32767),"older key accounting")
        if i:
            comp=r["comparison"]
            diff=[j for j,(a,b) in enumerate(zip(rows[0]["token_ids"],stream,strict=True)) if a!=b]
            check(comp["first_difference"]==(diff[0] if diff else None) and
                  comp["same_consumed_63"] is (not any(k<63 for k in diff)) and
                  all(comp[f"same_first_{cut}_ids"] is (not any(k<cut for k in diff)) for cut in (42,48)) and
                  comp["comparable_cut"] is (comp["same_first_42_ids"] and "prefill_drift" not in comp["state_holds"]),
                  "older key first difference")
        if i==2:
            triplets.append(dict(name="sham",indices=[0,1,2],comparison=comp,quality=r["quality"],
                                 accepted=not r["failures"]))
        if r["failures"]:
            continue
        check(z["prefill_sha256"]==active["prefill"]["sha256"] and r["swapouts"]==0 and r["power"]=="AC Power" and
              max(r["peak_bytes"],r["resident_bytes"],r["phys_footprint_peak_bytes"],z["mlx_peak_bytes"])<12<<30
              and r["stop"]==151645,"older key controls or memory")
        if i<2:
            check(not changed and not r["exact"] and r["correct_positions"]==6 and stop==48 and
                  z["final_sha256"]==active["final"]["sha256"],"lost original sham miss")
        if i:
            check(not comp["state_holds"] and len(z["sampled_differences_to_predict_42"])==6 and
                  min(z["sampled_differences_to_predict_42"])>0,"older key operands")
        if i==1:
            check(comp["changed_cut_planes"]==comp["changed_final_planes"]==z["changed_samples"]==0 and
                  z["cut_sha256"]==rows[0]["state"]["cut_sha256"],"changed older key shadow")
        if i==2:
            b=rows[1]["state"]
            check(comp["first_difference"]==42 and comp["comparable_cut"] and
                  comp["changed_final_planes"]>=comp["changed_cut_planes"]>0 and
                  24<=comp["first_changed_cut_plane"]<240 and z["cut_sha256"]!=b["cut_sha256"] and
                  z["samples_sha256"]!=b["samples_sha256"] and
                  all(z[k]==b[k] for k in ("sidecar_sha256","inputs_sha256","sampled_differences",
                                             "sampled_differences_to_predict_42")) and
                  0<z["changed_samples"]==sum(z["sampled_differences"])<=387072 and
                  r["exact"] and r["format_ok"] and r["correct_positions"]==8 and stop==55 and
                  not r["quality"]["quality_holds"] and all(a[k] for a in r["slots"].values()
                  for k in ("official","raw_slot","anywhere")),"unsupported older key recovery")
    check(doc["triplets"]==triplets,"older key contrast drift")


def question_parents(root,plan):
    check(plan["history"]==[32640,32703] and plan["query_row"]==32703 and
          plan["required_exact"] is plan["required_attention_change"] is True,
          "unregistered query intervention")
    args=[]
    for name,kind in (("keys","early-keys"),("values","tail-values")):
        link=plan[name]
        check("birch_not_recovered" in link["holds"],"unresolved sham control")
        parent=prior(root,link["pin"],link["evidence"],(kind,),allow_stopped=True)
        check(parse(read(Path(parent[0]).parent/"index.json"))["study"]["stopped"] is True,
              "cleanly scored negative required")
        args.extend(["--"+name,*parent])
    return args


def admission_check(doc):
    """An observation never certifies headroom or authorizes a route."""
    rows,s=doc["runs"],doc["summary"]
    n=s["n"]
    check(n in (8192,32704) and len(rows)==s["processes"]==3 and s["profile"]=="observe" and
          s["complete"] is True and s["eligible"] is s["release_qualified"] is
          s["paired_p95_established"] is False and s["allocation_bound_bytes"] is None and
          s["standalone"]==1 and s["loaded"]==2 and s["matched_active_states"]==7,
          "invalid observation scope")
    obs=[r["observation"] for r in rows]
    for i,(r,o,(mode,arg)) in enumerate(zip(rows,obs,(("alone",0),("deadline",250),("decode",8)),strict=True)):
        check(r["command"]==["interactive",f"admission-{n}-{i:02}",mode,str(arg)] and
              r["mode"]==mode and r["arm"]=="two" and r["jobs"]==(3 if i else 1) and
              o["allocation_bound_bytes"] is None and o["samples"] in ((6,7) if i else (2,)) and
              type(o["route_observed"]) is bool and (not o["route_observed"] or o["samples"]==(7 if i else 2)) and
              o["kv_private_final_bytes"]==(5632 if i else 512)*46080 and
              o["private_delta_equal"] is (o["kv_private_final_bytes"]==o["final_active_delta_bytes"]) and
              o["mapped_span_bytes"]==obs[0]["mapped_span_bytes"]>0,"unexpected admission boundary")
    safety=all(max(r["lifetime_rss_bytes"],r["lifetime_footprint_bytes"],r["sampled_peak_bytes"])<12<<30 and
               r["sampled_below_12_gib"] and not r["missed_polls"] and not r["swapouts"] and
               r["all_visible"] and r["ticket_correct"] for r in rows)
    routes=all(o["route_observed"] for o in obs)
    aligned=all(o["private_delta_equal"] for o in obs)
    check(s["safety_checks"] is safety and s["requested_routes"] is routes and
          s["final_deltas_match_private_kv"] is aligned and s["clean_observation"] is (safety and routes and aligned)
          and s["samples"]==sum(o["samples"] for o in obs)
          and s["kv_required_max_bytes"]==max(o["kv_required_max_bytes"] for o in obs)
          and s["lifetime_footprint_max_bytes"]==max(r["lifetime_footprint_bytes"] for r in rows)
          and s["lifetime_rss_max_bytes"]==max(r["lifetime_rss_bytes"] for r in rows)
          and s["peak_gib"]==max(r["sampled_peak_bytes"] for r in rows)/2**30
          and s["delivered_ids"]==sum(r["tokens"] for r in rows)
          and s["all_correct"]==sum(r["exact"] for r in rows),"admission summary mismatch")


def cross_check(doc,pin,stamp,stopped):
    check(doc["plan_sha256"]==pin and doc["evidence_sha256"]==stamp and doc["documents"]==1 and
          doc["conditional_only"] is True and doc["partial"] is stopped and
          doc["complete"] is (not stopped) and bool(doc["failures"]) is stopped and
          doc["timing_eligible"] is doc["eligible_for_unseen"] is doc["release_qualified"] is False and
          0<=len(doc["rows"])==doc["processes"]<=doc["attempts"]<=7,"invalid history scope")
    if stopped:
        check(not doc["contrasts"],"premature cross")
        return
    k=runpy.run_path(str(SRC/"ProjectCrossHistory/study.py"))
    check(doc["attempts"]==doc["processes"]==7 and doc["prior"]==k["published"]()[0] and
          [r["checked_proposals"] for r in doc["rows"]]==[49,43,49,8,8,8,8] and
          all(r["matched_prior"] and not r["failures"] for r in doc["rows"]) and
          k["contrasts"](doc["rows"])==doc["contrasts"],"different own-history evidence")


def fit_check(doc,pin,stamp,stopped):
    """Never infer resident or time savings from a matched KV reservation."""
    n,terminal=doc["size"],doc["terminal"]
    count=terminal["verified"]
    check(n in (8192,32704) and doc["pin"]==pin==terminal["pin"] and doc["evidence"]==stamp and
          doc["complete"] is (not stopped) and bool(terminal["reason"]) is stopped and
          doc["status"]==("failed" if stopped else "complete") and
          doc["release_qualified"] is False and doc["timing_eligible"] is False and
          (doc["short"] is None)==(n==8192) and doc["verified_predictions"]==count*64 and
          doc["verified_active_caches"]==count==len(doc["processes"])==len(doc["rows"]) and 0<=count<=6,
          "invalid restore-fit scope")
    check(doc["sampled_peak_bytes"]==max((r["sampled_peak_bytes"] for r in doc["processes"]),default=None)
          and all(0<r["sampled_peak_bytes"]<12<<30 and r["quality"]["exact"] is True
                  and r["quality"]["stopped"] is True for r in doc["processes"]),"restore-fit parity")
    if stopped:
        return None
    check(count==6 and terminal["cleaned"] is True and set(doc["comparisons"])=={"edit_at","baseline"},
          "incomplete restore-fit controls")
    compare=runpy.run_path(str(SRC/"ProjectRestoreBudget/budget.py"))["compare"]
    budget=compare(doc,pin,stamp)["cross_check"]
    for case,i in (("edit_at",2),("baseline",4)):
        a,b=doc["rows"][i:i+2]
        pair=doc["comparisons"][case]
        check(a["allocated_bytes"]-b["allocated_bytes"]==pair["allocated_bytes_saved"]==
              budget[case]["charged_bytes_removed"] and
              b["archive_read_bytes"]-a["archive_read_bytes"]==pair["extra_read_bytes"]==
              budget[case]["extra_read_bytes"] and
              a["restored_tokens"]==b["restored_tokens"]==pair["restored_rows"] and
              b["fit_s"]==pair["fit_scan_in_restore_s"] and
              pair["stock_exit_s"]==doc["processes"][i]["elapsed_s"] and
              pair["fit_exit_s"]==doc["processes"][i+1]["elapsed_s"],"restore-fit comparison drift")
    return budget


def service_parents(root,plan,capped=False):
    args=[]
    check(plan["size"] in (8192,32704) and [f["size"] for f in plan["fit"]]==[8192,32704]
          and (plan["short"] is None) is (plan["size"]==8192),"required service controls")
    for flag,fit in zip(("--fit8","--fit32"),plan["fit"],strict=True):
        args.extend([flag,*prior(root,fit["pin"],fit["evidence"],("restore-fit",))])
    if plan["short"]:
        short=plan["short"]
        kind="restore-cap" if capped else "restore-service"
        args.extend(["--short",*prior(root,short["pin"],short["evidence"],(kind,))])
    return args


def service_check(doc,pin,evidence,stopped,capped=False):
    n=doc["size"]
    jobs,terminal=doc["jobs"],doc["terminal"]
    names=("fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat","save",
           "stock","fit","stock-edited","fit-edited")
    expected_profile="restore-service-phase-cap-v1" if capped else "compound-synthetic-restore-service-v1"
    check(n in (8192,32704) and doc["profile"]==expected_profile and
          doc["pin"]==pin==terminal["pin"] and doc["evidence"]==evidence and
          terminal["verified"]==len(jobs)<=10 and bool(terminal["reason"]) is stopped and
          doc["complete"] is (not stopped) and (doc["short"] is None) is (n==8192) and
          [f["size"] for f in doc["fit"]]==[8192,32704] and
          all(doc[k] is False for k in ("timing_eligible","release_qualified","chat_quality_assessed")),
          "invalid restore service scope")
    if capped:
        v=runpy.run_path(str(SRC/KINDS["restore-cap"]))
        base=10 if n==8192 else 6
        check(doc["preserved_index"]==v["PINS"][n] and doc["cap_bytes"]==192<<20 and
              doc["original_failure_retained"] is True and doc["live_admission"] is False and
              doc["verified_legacy"]==min(len(jobs),base) and
              doc["caps_applied"] is (not stopped and len(jobs)==10 and all(x["phase_summary"]["limit_changed"]
                                                            for x in jobs[6:])),"wrong cache scope")
        observation=terminal.get("failed_guard",{}).get("phases")
        if observation is not None:
            v["V"]["validate"](n,min(9,len(jobs)),observation,False,
                                terminal["failed_guard"]["sampled_peak_bytes"])
        check(doc["failed_observation"]==(v["V"]["summarize"](observation) if observation else None),
              "wrong stop observation")
        for i,w in enumerate(jobs):
            h=w["phase_summary"]
            check(w["historical_match"] is (True if i<base else None) and HEX.fullmatch(w["match_sha256"])
                  and h["count"]==len(v["V"]["sequence"](n,i)) and h["malformed"] is False and
                  h["peak_sample_bytes"]==w["sampled_peak_bytes"] and h["last"]=="restored" and
                  0<h["maximum_rss_high"]<12<<30 and (i>=6 or not h["limit_changed"]),
                  "incomplete cache observation")
    check(doc["forced_ids"]==sum(r["forced_ids"] for r in jobs) and
          doc["fresh_agent_quality"]=={r["action"]:r["scores"] for r in jobs[:4]} and
          doc["agent_quality_failures"]==[r["action"] for r in jobs[:4] if
                  not all(s["exact"] and s["stopped"] for s in r["scores"].values())],
          "changed agent scores")
    mib=2**20
    for i,r in enumerate(jobs):
        refused={8:["b"],9:["replace-a"]}.get(i,[]) if n==32704 else []
        rejected={8:[3060*mib],9:[3172*mib+mib//2]}.get(i,[]) if n==32704 else []
        check(r["action"]==names[i] and r["served"]==(1 if i<6 else 3-int(refused==["b"])) and
              0<r["sampled_peak_bytes"]<12<<30 and 0<r["peak_mlx_bytes"]<12<<30 and
              r["deferred_bytes"]==rejected and r["deferred"]==refused and
              0<r["max_accepted_bytes"]<=2560*mib,"restore service admission")
        if i>=6:
            peak={8192:(720,720,900,810),32704:(1800,1800,2205,2430)}[n][i-6]*mib
            first=2*int(i>=8)
            expected=dict(jobs[first]["scores"])
            if refused!=["b"]:
                expected.update(jobs[first+1]["scores"])
            check(r["max_accepted_bytes"]==peak and r["scores"]==expected,"served branch parity")
    if not stopped:
        check(terminal["cleaned"] is True and len(jobs)==10 and
              doc["forced_ids"]=={8192:2112,32704:2048}[n],"incomplete restore service")


def sustained_long_check(doc):
    rows=doc["runs"]
    s=doc["summary"]
    v=runpy.run_path(str(SRC/"ProjectSustainedLong/study.py"))
    control=dict(n=32704,profile="screen",
                 scores={k:dict(exact=k!="agent_a") for k in v["ROLES"]})
    check(len(rows)==3 and encode(s)==encode(v["SustainedLong"].outcome(rows,control))
          and s["complete"] and s["prior_32k_a_miss"] and s["matched_windows"] is None
          and s["functional_screen"] is s["paired_p95_established"] is s["release_qualified"] is False,
          "32K protocol or scoring drift")
    for i,row in enumerate(rows):
        idle=i==1
        check(len(row["windows"])==4 and row["wrong_agent_indices"]==([] if idle else [0,2])
              and row["completed_agents"]==(0 if idle else 4) and row["attempted"]==(4 if idle else 8)
              and row["correct"]==row["completed_chats"]+(0 if idle else 2)
              and row["committed"]==row["completed_chats"]+row["completed_agents"],
              "32K changed answers")
    if s["protocol_screen"]:
        check([r["callbacks"] for r in rows]==[123,28,126] and s["correct"]==15 and
              (s["incorrect"],s["cancelled"],s["attempted"])==(4,1,20) and
              s["final_kv_bytes"]==1575<<20 and len(s["descriptive_windows"])==4 and
              s["loaded_correct_tasks_per_minute"]==360_000_000_000/rows[2]["service_ns"],
              "32K attempt denominator drift")


def sustained_check(doc):
    rows=doc["runs"]
    s=doc["summary"]
    policy=runpy.run_path(str(SRC/"ProjectSustainedChat/study.py"))["Sustained"]
    check(s==policy.outcome(rows,dict(n=8192,profile="screen")) and s["complete"] and
          s["paired_p95_established"] is s["release_qualified"] is False,
          "unverified repeated service result")
    if not s["functional_screen"]:
        check(s["matched_windows"] is None,"no comparison on failed service")
        return
    for j,r in enumerate(rows):
        idle=j==1
        check(len(r["windows"])==4 and r["arm"]==("cancel","idle","loaded")[j] and
              (r["completed_chats"],r["completed_agents"],r["callbacks"],r["resumes"])==
              ((3,4,137,4),(4,0,28,0),(4,4,140,4))[j] and
              r["peak_required_kv_bytes"]==(23592960 if idle else 720<<20),
              "wrong sustained counts")
        for i,w in enumerate(r["windows"]):
            cancelled=j==0 and i==1
            check(w["index"]==i and w["status"]==("cancelled" if cancelled else "served") and
                  w["phase"]==("direct" if idle else "resumed") and
                  w["chat_callbacks"]==(4 if cancelled else 7) and w["agent_callbacks"]==(0 if idle else 28)
                  and w["retained_kv_bytes"]==(0 if idle else 401080320 if i==0 else 495<<20)
                  and w["peak_required_kv_bytes"]==(23592960 if idle else (495,607.5,720,720)[i]*2**20),
                  "cancellation or retirement drift")
    check(len(s["matched_windows"])==4 and s["final_kv_bytes"]==495<<20 and
          s["loaded_correct_tasks_per_minute"]==480_000_000_000/s["loaded_service_ns"],
          "wrong repeated service denominator")


def natural_check(doc,p,s,stopped):
    check(doc["pin"]==p and doc["evidence"]==s and
          all(HEX.fullmatch(doc[k]) for k in ("timed_pin","timed_evidence")) and
          doc["ranking_eligible"] is doc["release"] is doc["timing_eligible"] is doc["adaptive_authority"] is False
          and doc["complete"] is (not stopped) and bool(doc["failure"]) is stopped,
          "natural state scope")
    helper=runpy.run_path(str(SRC/KINDS["natural-state"]))
    rows=doc["rows"]
    count=doc["verified"]
    check(len(rows)==16 and type(count) is int and 0<=count<=16 and
          (count==16 if not stopped else count<16 and doc["failure"]["index"]==count and
           doc["failure"]["issues"]==rows[count]["issues"]), "natural terminal")
    expected={(8192,"dictionary"):(56,"correct_stop",8),(8192,"logbook"):(56,"wrong_stop",7),
              (32704,"dictionary"):(57,"wrong_stop",0),(32704,"logbook"):(64,"capped_wrong",4)}
    states={}
    for i,(r,name) in enumerate(zip(rows,helper["JOBS"],strict=True)):
        d,a,n,t=name.split("-")
        check((r["index"],r["archive"],r["document"],r["arm"],r["n"],r["repeat"])==
              (i,name,d,a,int(n),int(t)) and r["verified"] is (i<count) and
              (r["status"]=="deferred")== (i>count),"natural schedule")
        if i>=count:
            continue
        key=(int(n),d)
        check((r["received"],r["outcome"],r["correct_positions"])==expected[key] and
              (r["launch_to_correct_ns"] is not None)==(r["outcome"]=="correct_stop")
              and r["active_rows"]==int(n)+r["received"]-1 and r["active_bytes"]==r["active_rows"]*46080 and
              not r["issues"] and r["outer_returncode"]==0 and r["execution_ok"] is True,
              "natural delivery, cursor or state")
        pair=(r["prompt_after_sha256"],r["active_sha256"])
        check(states.setdefault(key,pair)==pair and len(set(states.values()))==len(states),
              "state changed across order or reused across documents")
    check(doc["groups"]==helper["summary"](rows),"natural cost or stopped outcome")


def state_check(doc,pin,evidence,stopped,*,tight=False,chunks=False):
    rows=doc["rows"]
    count=doc["verified"]
    check(doc["pin"]==pin and doc["evidence"]==evidence and doc["complete"] is (not stopped)
          and doc["timing_eligible"] is doc["release_qualified"] is doc["adaptive_authority"] is False
          and bool(doc["failure"]) is stopped and type(count) is int and 0<=count<=8
          and (count<8 if stopped else count==8) and count<=len(rows)<=min(8,count+int(stopped)),
          "timed state scope")
    if stopped:
        if len(rows)>count:
            check(rows[-1]["issues"] and doc["failure"]==dict(index=count,issues=rows[-1]["issues"]),
                  "missing timed state mismatch")
        else:
            check("phase" in doc["failure"],"missing terminal step")
    for i,r in enumerate(rows):
        n=8192 if i<4 and not chunks else 32704
        docname="dictionary" if i%4<2 else "logbook"
        arm="original" if not tight and i in (0,3,5,6) else "current"
        route="ref" if arm=="original" else "m5extended" if n==8192 else "m5attnl"
        proc=r["process"]
        assigned=(448266240 if n==8192 else 1557135360)
        if tight and r["tight_decision"]==1:
            assigned-=45<<20
        repeat=2 if chunks else 1+i//4
        check(r["index"]==i and r["job"]==f"{docname}-{arm}-{n}-{repeat}" and r["route"]==route and
              r["active_bytes"]==(n+63)*46080 and r["allocated_bytes"]==assigned
              and 0<r["first_ns"]<=r["visible_ns"]<=r["last_ns"] and r["audit_ns"]>0
              and proc["power"]=="AC Power" and proc["swapouts"]==0 and 0<proc["sampled_peak_bytes"]<12<<30
              and r["max_poll_gap_s"]<=1.5 and all(HEX.fullmatch(r[k]) for k in ("prompt_after_sha256","active_sha256")),
              "timed state geometry or clocks")
        if i<count:
            scores=(0,4,0,4) if chunks else (8,7,0,4)
            check(not r["issues"] and r["matched_ids"]==64 and r["correct_positions"]==scores[i//2],
                  "timed prediction drift")
            if i%2:
                check(all(rows[i-1][k]==r[k] for k in ("prompt_after_sha256","active_sha256","exact_answer")),
                      "timed cache or answer drift")
    return dict(predictions=count*64,pairs=count//2,verified=count,
                peak=max((r["process"]["sampled_peak_bytes"] for r in rows),default=None))


def chunk_check(doc,pin,evidence,stopped):
    count=state_check(doc,pin,evidence,stopped,tight=True,chunks=True)["verified"]
    check(doc["allocation_bound_bytes"] is None and doc["persistent_use"] is False,
          "late wait cannot grant memory")
    helper=runpy.run_path(str(SRC/KINDS["chunk-drain"]))
    refs=helper["history"]()
    rows=doc["rows"]
    expected=[0,1,1,0,2,0,0,2]
    for i,r in enumerate(rows):
        arm=expected[i]
        c=r["chunks"]
        check(r["cadence"]==arm and r["waits"]==(0,9,161)[arm] and len(c)==16 and
              r["wait_ns"]==sum(v["wait_ns"] for v in c) and
              [v["chunk"] for v in c]==list(range(1,17)) and 0<=r["wait_ns"]<r["first_ns"] and
              c[-1]["end_ns"]<r["first_ns"] and r["sampled_peak_bytes"]==r["process"]["sampled_peak_bytes"],
              "late wait schedule")
        if i>=count:
            continue
        ref=refs[r["job"]][1]
        check(r["tight_request"]==r["tight_decision"]==1 and r["pitch"]==32768 and
              r["aligned_planes"]==240 and r["projected_kv_bytes"]==1627914240 and
              max(r[k] for k in helper["HIGH"])<12<<30 and
              all(r[k]==ref[k] for k in ("prompt_after_sha256","active_sha256","exact_answer")),
              "late wait baseline")
    check(len(doc["pairs"])==count//2,"late wait pair coverage")
    for i in range(count//2):
        a,b=sorted(rows[2*i:2*i+2],key=lambda r:r["cadence"])
        check(encode(doc["pairs"][i])==encode(helper["compare"](a,b)),"late wait delta")
    passed=[n for n in (1,2) if not stopped and
            all(not p["holds"] for p in doc["pairs"] if p["cadence"]==n)]
    check(doc["first_passing_cadence"]==next(iter(passed),None),"late wait early adoption")


def fresh_memory_check(kind,doc,pin,evidence,stopped):
    check(kind in ("launch-footprint","tight-cache"),"unexpected memory study")
    tight=kind=="tight-cache"
    total=state_check(doc,pin,evidence,stopped,tight=tight)
    count=total["verified"]
    rows=doc["rows"]
    check(doc["allocation_bound_bytes"] is None,"observations cannot bound an allocation")
    if tight:
        pairs=doc["pairs"]
        check(doc["persistent_use"] is False and len(pairs)==count//2,"one-shot study")
        for i,r in enumerate(rows):
            expect=int(i%4 in (1,2))
            mode=r["tight_decision"]
            check(mode in (0,1,2) and (i>=count or mode==r["tight_request"]==expect)
                  and r["allocated_bytes"]==r["pitch"]*46080 and r["aligned_planes"]==240
                  and r["active_offset"]*46080==r["active_bytes"]
                  and r["protected_chat_bytes"]==117964800
                  and r["projected_kv_bytes"]==r["allocated_bytes"]+117964800<=2560<<20
                  and r["sampled_peak_bytes"]==r["process"]["sampled_peak_bytes"],"one-shot geometry")
        for i,p in enumerate(pairs):
            stock,variant=sorted(rows[i*2:i*2+2],key=lambda r:r["tight_decision"])
            check(p["archive"]==stock["job"]==variant["job"] and p["route"]==variant["route"] and
                  p["first_tight"] is bool(i%2) and p["aligned_planes_per_arm"]==240 and
                  p["matched_ids"]==64 and p["active_bytes"]==stock["active_bytes"] and
                  p["stock_pitch"]==stock["pitch"] and p["tight_pitch"]==variant["pitch"] and
                  p["stock_with_chat"]==stock["projected_kv_bytes"] and
                  p["tight_with_chat"]==variant["projected_kv_bytes"] and
                  p["saved_capacity_bytes"]==stock["allocated_bytes"]-variant["allocated_bytes"]==45<<20 and
                  p["tight_minus_stock_observed"]=={k:variant[k]-stock[k] for k in
                  ("sampled_peak_bytes","lifetime_rss","reported_footprint_peak")},"one-shot controls")
    else:
        check(doc["disposition"]=="NotBounded" and doc["model_ownership_attested"] is False
              and doc["linked_timed_state"] is None and doc["disjoint_scratch_bound_bytes"] is None
              and doc["process_cutoff_exclusive_bytes"]==12<<30 and len(doc["matched_pairs"])==count//2,
              "launch observations only")
        sites=set("entry setup tokenizer opened wrapped loaded ready reserved prepared prefilled drained "
                  "audited serialized scope_exit".split())
        for i,r in enumerate(rows):
            m=r["memory"]
            peak=m["peak_process_observation_bytes"]
            check(set(m["phase_counters"])==sites and len(m["intervals"])==13
                  and m["disjoint_scratch_bound_bytes"] is m["allocation_bound_bytes"] is None
                  and m["sampled_peak"]==r["process"]["sampled_peak_bytes"]<=peak
                  and m["under_process_cutoff"] is (peak<12<<30)
                  and (i>=count or m["under_process_cutoff"])
                  and m["process_margin_at_most_bytes"]==(12<<30)-1-peak,"launch memory observations")
        fields=("peak_process_observation_bytes","sampled_peak","wait4_peak_rss",
                "max_mlx_high_or_active_bytes","max_sampled_mlx_cache_bytes","max_metal_counter_bytes",
                "observed_prefill_mlx_above_ready_bytes")
        for i,p in enumerate(doc["matched_pairs"]):
            a,b=rows[2*i:2*i+2]
            label,first,n,repeat=a["job"].split("-")
            other="current" if first=="original" else "original"
            check(first in ("original","current") and b["job"]==f"{label}-{other}-{n}-{repeat}" and
                  (p["n"],p["first"],p["document"])==(int(n),first,label) and
                  p["active_bytes"]==a["active_bytes"]==b["active_bytes"] and
                  p["allocated_bytes"]==a["allocated_bytes"]==b["allocated_bytes"] and
                  p["paired_correct_fields"]==[a["correct_positions"],b["correct_positions"]],
                  "wrong footprint pair")
            ref,cur=(a,b) if first=="original" else (b,a)
            check(p["current_minus_original_bytes"]==
                  {k:cur["memory"][k]-ref["memory"][k] for k in fields},"wrong footprint delta")
    return total


def activation_check(doc,pin,evidence,stopped):
    rows=doc["rows"]
    check(doc["pin"]==pin and doc["evidence"]==evidence and doc["complete"] is (not stopped) and
          (doc["failure"] is not None) is stopped and
          all(doc[k] is False for k in ("reuse_authorized","timing_eligible","release_qualified")) and
          doc["verified"]==len(rows) and 0<=len(rows)<=2 and (len(rows)==2) is doc["complete"] and
          doc["retire_both"] is (doc["complete"] and all(r["below_three_pct"] for r in rows)),
          "invalid activation scope")
    if stopped:
        check(doc["failure"]["marker"]["index"]==len(rows) and doc["failure"]["phase"],
              "lost activation failure")
    for i,r in enumerate(rows):
        n=(8192,32704)[i]
        bound=r["upper_pct"]
        check(r["n"]==n and r["predictions"]==64 and r["active_bytes"]==n*46080 and
              r["correct_positions"]==(8,0)[i] and r["exact"] is (i==0) and
              r["reuse_authorized"] is False and r["rows"]==(624,2496)[i] and
              set(r["sites"])=={"1","5","7","9"} and
              all(t["sites"]==r["rows"]//4 and t["live_rows"]==39*(n-1) for t in r["sites"].values()) and
              r["process"]["sampled_below_12_gib"] and r["process"]["swapouts"]==0 and
              0<=bound["256"]<=bound["64"]<=100 and r["below_three_pct"] is (bound["64"]<3),
              "activation controls")


# Outer supervision receipts live beside the scoring code, apart from
# the immutable inner observer seal. Bind both before assigning credit.
CLOCK_LEDGER = {
    ("b553476feb8e8a3515749f00e35a396bc5bbc5fb056b0d9b7ddfcb6556882638",
     "ec738fb86d26f409c71b4ec2eea3127b171fd72d1b067680f86137faa2d4dbeb"):
        "c1d04e4011ce02dbc7fcf6eee5014ca5bc6bbbd3c394620dec22f568f6958b61",
}


def backend_check(doc,pin,evidence,stopped):
    check(doc["pin"]==pin and doc["evidence"]==evidence and doc["complete"] is (not stopped)
          and doc["release"] is doc["eligible_for_claims"] is False and
          doc["energy_j"] is doc["user_display_ns"] is None and
          (doc["terminal"] is not None) is stopped and
          doc["observed"]==(doc["terminal"]+1 if stopped else 48) and 1<=doc["observed"]<=48,
          "backend terminal disposition")
    score=runpy.run_path(str(SRC/"ProjectClockAccuracy/score.py"))["review"](doc,pin,evidence)
    check(score["eligible_for_claims"] is score["release"] is False and
          score["sustained_capacity"] is score["energy_j"] is None and
          len(score["groups"])==12 and sum(g["scheduled"] for g in score["groups"].values())==48 and
          not any(score["availability"]["32704/"+k]["three_way"] for k in ("forced","natural")),
          "budget or scoring scope")
    if not stopped:
        check(sum(g["valid"] for g in score["groups"].values())==40 and
              sum(g["excluded"] for g in score["groups"].values())==8 and
              all(score["availability"]["8192/"+k]["three_way"] for k in ("forced","natural")),
              "incomplete backend comparison")
    return score


def supervised_clocks(doc,pin,evidence,stopped):
    # Preserve the original scorecard byte for byte. This is a separate
    # display-time veto that can never add a successful inner observation.
    score=backend_check(doc,pin,evidence,stopped)
    helper=runpy.run_path(str(SRC/"ProjectClockLimit/limit.py"))
    ledger=dict(schema=1,pin=pin,entries=[])
    seal=helper["digest"](ledger)
    if (pin,evidence) in CLOCK_LEDGER:
        seal=CLOCK_LEDGER[(pin,evidence)]
        check(HEX.fullmatch(seal),"supervisor digest")
        raw=read(SRC/"ProjectClockLimit"/(seal+".json"))
        ledger=parse(raw)
        check(raw==helper["encode"](ledger),"noncanonical supervisor receipt")
    outer=helper["review"](doc,score,ledger,seal)
    for group in outer["groups"].values():
        group.pop("observation")
    score["supervision"]=outer
    return score


def warm_key_parents(root,plan):
    preflight=plan["profile"]=="contract"
    check(plan["profile"] in ("contract","screen","feedback") and (plan["control"] is None)==preflight,
          "unexpected warm K32 phase")
    links=[("parent","shared-k32"),("receiver","receiver")]
    if not preflight:
        links.append(("control","warm-keys"))
    if plan["profile"]=="feedback":
        check(plan["study"]=="late-warm" and plan["screen"]["pin"]!=plan["control"]["pin"],
              "same preflight and screen")
        links.append(("screen","warm-keys"))
    args=[]
    for name,kind in links:
        item=plan[name]
        args.extend(["--"+name,*prior(root,item["pin"],item["stamp"],(kind,))])
    return args


def late_warm_check(doc):
    s=doc["summary"]
    check(s["profile"]=="feedback" and s["n"]==32704 and
          s["complete"] is s["observed_active_states_match"] is s["resources_ok"] is True and
          s["release_qualified"] is s["paired_p95_established"] is s["timing_eligible"] is
          s["live_cancellation_tested"] is False and
          len(doc["runs"])==s["planned"]==s["loaded"]==s["processes"]==s["matched_preloads"]==2 and
          s["all_correct"]==s["matched_active_states"]==6 and s["correct_chats"]==2 and
          s["delivered_ids"]==126 and s["warmup_ids"]==14 and not s["pending_depths"] and
          s["missed_polls"]==s["swapouts"]==0 and 0<s["peak_required_kv_bytes"]<=2560<<20
          and 0<s["peak_gib"]<12,"late private scope")
    gap=s["coverage"]
    arms=["two","one"]
    missing=[k for k in arms if not gap["prior_after_feedback"][k]]
    check(missing and missing==gap["missing_depths"] and gap["edge"]["first_after_private_feedback"]==23
          and s["observations"]==[r["feedback"] for r in doc["runs"]],"late feedback parent")
    passes=[]
    resumes=0
    for i,(o,arm) in enumerate(zip(s["observations"],arms,strict=True)):
        check(o["ring"]==arm and o["index"]==i and o["signal"]==23 and
              gap["prior_after_feedback"][arm]==o["prior_after_feedback"] and
              type(o["private_digits_after_resume"]) is int and type(o["resumed_a"]) is bool,
              "wrong interruption")
        count=o["private_digits_after_resume"]
        if o["resumed_a"]:
            resumes+=1
            check(o["route"]=="agent_a" and o["private_feedback_at_drain"] is True and
                  23<=o["requested"]<=o["drained"]<=27 and o["drained"]==o["requested"]+(arm=="two") and
                  o["remaining_ids_including_stop"]==28-o["drained"]==count+1 and
                  o["result"]==("private_digit" if count else "stop_only"),"incorrect continuation")
            if count:
                passes.append(arm)
        else:
            check(count==0 and o["result"]==("terminal" if o["route"]=="agent_a" else "other_window"),
                  "unobserved continuation")
    check(s["late_feedback_verified"] is (passes==arms) and s["private_digit_depths"]==passes and
          s["missed_depths"]==[v for v in arms if v not in passes] and s["genuine_resumes"]==resumes,
          "late resume claim")


def warm_key_check(doc,preflight):
    s=doc["summary"]
    check(s["release_qualified"] is s["paired_p95_established"] is False and
          s["complete"] is True,"warm K32 scope")
    if preflight:
        check(len(doc["runs"])==1 and s["contract_verified"] is True and s["receiver"]=="agent_b" and
              s["timing_eligible"] is False and s["cancelled_prefix_ids"]==4 and
              s["matched_active_states"]==s["revoked_calls"]==3 and s["delivered_ids"]==63 and
              s["removals"]==1,"warm K32 preflight")
        return
    check(s["profile"]=="screen" and s["n"]==32704 and len(doc["runs"])==s["processes"]==16
          and s["loaded"]==12 and s["standalone"]==4 and s["all_correct"]==s["matched_active_states"]==40
          and s["correct_chats"]==16 and s["delivered_ids"]==784 and s["warmup_ids"]==112 and
          s["warmup_reused"]==s["missed_polls"]==s["swapouts"]==0 and s["eligible"] is True and
          0<s["peak_gib"]<12 and 0<s["peak_required_kv_bytes"]<=2560*2**20 and
          s["timing_descriptive_only"] is True,"warm K32 coverage")
    loaded=[r for r in doc["runs"] if r["mode"]!="alone"]
    check(len(loaded)==12 and all(type(r["on_time_service"]) is bool for r in loaded) and
          s["screen_pass"] is s["ordinary_delivered"] is all(r["on_time_service"] for r in loaded),
          "warm K32 service windows")


def follow_compile_check(doc,p,s):
    check(doc["pin"]==p and doc["evidence_sha256"]==s and
          doc["promotion"] is doc["aligned_pass"] is False and
          doc["purpose"]=="first_use_localization_only" and
          doc["order"]==["first_diagnostic","stock","last_diagnostic"] and
          doc["missing_gate_ns"]==124070542 and doc["target_exclusive_ns"]==300000000,
          "changed first-use scope")
    first,stock,last=doc["observations"]
    check([v["arm"] for v in (first,stock,last)]==["phase","stock","phase"],"diagnostic order")
    outer=[doc["first"],doc["last"]]
    for v,w in zip(outer,(first,last),strict=True):
        uncovered=v["creation_outside_gpu_ns"]
        check(v["visible_ns"]==round(1e6*w["visible_ms"]) and v["prediction_ns"]>0 and
              0<=v["creation_union_ns"]<=v["prediction_ns"] and
              0<=v["gpu_observed_union_ns"]<=v["prediction_ns"],"diagnostic interval")
        if v["incomplete_gpu"] or not v["gpu_observed_union_ns"]:
            check(uncovered is None,"missing GPU clocks")
        else:
            check(type(uncovered) is int and 0<=uncovered<=v["creation_union_ns"] and
                  v["neither_creation_nor_gpu_ns"]==v["prediction_ns"]-uncovered-v["gpu_observed_union_ns"]>=0,
                  "GPU overlap")
    a,b=outer
    visible=a["visible_ns"]-b["visible_ns"]
    span=[v["creation_outside_gpu_ns"] for v in outer]
    gap=None if None in span else span[0]-span[1]
    expected=None if gap is None or not all(v["expected_families"] for v in outer) else (
        a["visible_ns"]>=300000000>b["visible_ns"] and min(visible,gap)>=124070542)
    check(doc["visible_difference_ns"]==visible and doc["uncovered_difference_ns"]==gap and
          doc["threshold_crossed"] is expected,"changed diagnostic threshold")


def half_check(doc,p,s):
    check(doc["pin"]==p and doc["evidence_sha256"]==s and doc["synthetic_only"] is True
          and doc["eligible_for_release"] is doc["promotion"] is False and
          doc["environment_verified"] is True and doc["clock_missing"] is False and
          doc["incomplete_event_bytes"]==0 and doc["complete"] is (doc["failure"] is None),
          "synthetic half scope")
    audits=doc["audits"]
    blocks=[("proj5120",64,5120),("down17408",64,17408),("qk128",32,128),
            ("pv32",128,32),("qk_chain4096",32,4096),("pv_chain4096",128,4096)]
    expected=[(label,origin,8*n*k) for label,n,k in blocks
              for origin in ("cancellation","dyadic","mixed","shift_or_edge","bypass")]
    bad=[i for i,v in enumerate(audits) if v["bad32"] or v["bad16"] or v["bad_route"]]
    check(len(audits)<=30 and [(x["shape"],x["fixture"],x["words"]) for x in audits]==expected[:len(audits)]
          and doc["checked_trace_words"]==sum(x["words"] for x in audits),"arithmetic coverage")
    if bad:
        cause="route_rejected" if audits[-1]["bad_route"] else "arithmetic_rejected"
        check(bad==[len(audits)-1] and doc["failure"]==cause and doc["arithmetic_exact"] is False,
              "execution after difference")
    if not doc["arithmetic_exact"]:
        check(not doc["complete"] and doc["timing_commands_including_warmups"]==0,"timing before proof")
    else:
        check(len(audits)==30 and doc["checked_trace_words"]==84213760 and not bad,"missing arithmetic proof")
    if not doc["complete"]:
        check(not doc["results"] and not doc["sensitivity"],"partial rates")
        return
    check(doc["exit"]==0 and doc["timing_commands_including_warmups"]==144 and
          [r["shape"] for r in doc["results"]]==[blocks[i][0] for i in (0,1,4,5)],"incomplete timing")
    for v in doc["results"]:
        for mode in ("hot","charged"):
            row=v[mode]
            gate=(row["gpu_ns"][1]<row["gpu_ns"][0] and row["wins"]>=6 and
                  min(row["order_median_saved_ns"])>0)
            check(row["direction_pass"] is gate and 0<=row["wins"]<=8,"order or median")
    sensitivity=runpy.run_path(str(SRC/KINDS["half-exact"]))["sensitivity"]
    check(encode(doc["sensitivity"])==encode({str(n):sensitivity(n,doc["results"]) for n in (8192,32704)}),
          "changed projection")


def prefix_device_check(doc,p,s):
    want=dict(pin=p,evidence_sha256=s,verified=True,layouts=["g64","k32"],orders=2,
              successful_unmaps=4,mlx_finalizers=960,metal_finalizers=960,wrong_generation_refusals=4,
              duplicate_take_refusals=4,checked_bytes_per_api=96993280,no_unclaimed=True,grant_bytes=0,
              live_authority=False,timing_eligible=False,release_qualified=False,model=False)
    check(encode(doc)==encode(want),"incorrect physical mapping witness")


def receiver_driver():
    driver=SRC/KINDS["receiver-drain"]
    check(receipt(read(driver))=="c8a20712b22426bbd1c87243442a4795515dde139f179084277e3fc98b08f308"
          and receipt(read(driver.with_name("audit.py")))=="6ca0260d002f1501ba3f6a63c663b78cd340a46738ae30e418776f853786eb22",
          "changed receiver verifier")
    return runpy.run_path(str(driver))


def receiver_replay(folder,meta,bank,catalog=None,tokenizer=None):
    validate_meta(meta)
    check(meta["kind"]=="receiver-drain" and not meta["stopped"],"receiver requires a complete seal")
    u=receiver_driver()
    anchor=u["M"]["PARENT"]
    source=bank/anchor["name"]
    secure(source)
    secure(source/"data")
    if catalog is None:
        catalog=parse(read(bank.parent/"catalog.json"))["studies"]
    expected=dict(kind="combined",registration=anchor["plan"],stamp=anchor["package"],
                  measurements=45,stopped=False)
    check(encode(catalog.get(anchor["name"]))==encode(expected),"missing or wrong receiver parent registration")
    # The driver authenticates the fixed 42-process package. A separate report tree must
    # independently contain those same bytes, including the natural and forced controls.
    if source!=u["G"]["PARENT"]:
        u["M"]["parent"](folder=source)
    ctx=u["S"]["context"](u["ROOT"],tokenizer) if tokenizer is not None else None
    return u["replay"](folder,meta["pin"],meta["evidence"],ctx)


def receiver_summary(doc):
    check(doc["complete"] is True and doc["attempts"]==4 and len(doc["runs"])==4
          and doc["emitted"]==224 and doc["active_matches"]==12 and doc["wrong_a"]==4
          and doc["quality_passed"] is False and doc["release_qualified"] is False
          and [doc["score"][n]["exact"] for n in ("agent_a","agent_b","chat_long")]==[False,True,True],
          "unexpected receiver scope or answers")
    runs=doc["runs"]
    pair=receiver_driver()["M"]["pair"]
    pairs=[pair(runs[a],runs[b]) for a,b in ((0,1),(3,2))]
    check([r["index"] for r in runs]==list(range(4)) and encode(pairs)==encode(doc["pairs"]) and
          doc["mechanism_passed"] is all(p["passed"] for p in pairs),"receiver verdict drift")
    return dict(n=32704,**{k:v for k,v in doc.items() if k not in ("runs","score")})


def prefix_parent(bank,link,catalog=None):
    # The child can identify a parent, never choose its path or attest its completion.
    directory,pin,evidence=prior(bank,link["pin"],link["evidence"],("prefix-device",))
    package=Path(directory).parent
    if catalog is None:
        check((bank.parent/"catalog.json").is_file(),"missing prerequisite catalog")
        catalog=parse(read(bank.parent/"catalog.json"))["studies"]
    entry=catalog.get(package.name)
    check(type(entry) is dict and entry.get("kind")=="prefix-device" and
          entry.get("registration")==pin and entry.get("stopped") is False and
          entry.get("measurements")==3 and type(entry.get("stamp")) is str and HEX.fullmatch(entry["stamp"]),
          "missing or wrong cataloged PrefixDevice parent")
    check(receipt(read(package/"data/steps.json"))==evidence and
          read(package/"data/seal.sha256")==(evidence+"\n").encode(),"changed parent seal")
    # Recompute all three exported files from the parent's own sealed inputs.
    check(encode(verify(package,entry["stamp"],None))==encode(entry),"parent catalog mismatch")
    return directory,pin,evidence


def private_check_result(doc):
    peaks=doc["max_observed_bytes"]
    check(set(peaks)=={"task_resident_peak","task_footprint_peak","metal_max_observed","wait4_peak_rss"}
          and all(type(n) is int and 0<n<4<<30 for n in peaks.values()) and
          peaks["metal_max_observed"]>=15<<20,"private memory observations")
    receipts=("pin","evidence_sha256","device_pin","device_evidence","joint_pin","joint_evidence")
    parent={k:doc[k] for k in receipts}
    check(all(type(s) is str and HEX.fullmatch(s) for s in parent.values()) and
          len(set(parent.values()))==len(parent),"invalid private witness receipts")
    expected=dict(parent,attempts=6,retained_detaches=4,mutation_vetoes=2,public_unmaps=6,
                  private_mlx_callbacks=1440,private_metal_callbacks=1440,data_owners_expired=1440,
                  max_observed_bytes=peaks,grant_bytes=0,live_authority=False,release_qualified=False,
                  model=False,allocator_release_proven=False,timing_eligible=False,verified=True,
                  outstanding_rows={"retain":512,"mutate":33792})
    check(encode(doc)==encode(expected),"private ownership or authority drift")


def private_replay(folder,meta,bank,catalog=None):
    validate_meta(meta)
    check(meta["kind"]=="private-drain" and not meta["stopped"],"private witness incomplete")
    if catalog is None:
        catalog=parse(read(bank.parent/"catalog.json"))["studies"]
    items=entries(folder,meta["kind"])
    plan=parse(items["plan.json"])
    dev,dp,de=prefix_parent(bank,plan["device"],catalog)
    joint=plan["joint"]
    raw,jp,je=prior(bank,joint["pin"],joint["evidence"],("prefix-joint",))
    package=Path(raw).parent
    entry=catalog.get(package.name,{})
    check(entry.get("kind")=="prefix-joint" and entry.get("registration")==jp and
          entry.get("measurements")==3 and entry.get("stopped") is False and
          encode(verify(package,entry["stamp"],None))==encode(entry),"wrong joint witness")
    p,s=meta["pin"],meta["evidence"]
    replay=runpy.run_path(str(SRC/KINDS["private-drain"]))["replay"]
    doc=replay(folder,p,s,Path(dev),dp,de,Path(raw),jp,je)
    check((doc["pin"],doc["evidence_sha256"],doc["device_pin"],doc["device_evidence"],
           doc["joint_pin"],doc["joint_evidence"])==(p,s,dp,de,jp,je),"private parent drift")
    private_check_result(doc)
    return doc


def prefix_joint_check(doc,p,s,parent_pin,parent_evidence):
    peaks=doc["max_observed_bytes"]
    check(set(peaks)=={"task_resident_peak","task_footprint_peak","metal_max_observed","wait4_peak_rss"}
          and all(type(x) is int and 0<x<(4<<30) for x in peaks.values())
          and peaks["metal_max_observed"]>=(15<<20),"invalid joint memory observations")
    want=dict(pin=p,evidence_sha256=s,parent_pin=parent_pin,parent_evidence=parent_evidence,
              verified=True,attempts=4,unpublished_aborts=4,successful_unmaps=4,registry_takes=4,
              stale_cursor_refusals=4,duplicate_cursor_refusals=4,withheld_acks=4,synthetic_acks=4,
              mlx_finalizers=960,metal_finalizers=960,blits=960,no_unclaimed=True,
              active_bytes_per_api=5808230400,checked_bytes_per_api=5819596800,
              max_observed_bytes=peaks,grant_bytes=0,live_authority=False,model=False,
              timing_eligible=False,release_qualified=False)
    check(encode(doc)==encode(want),"incorrect joint mapping witness")


def performance_replay(folder,meta):
    validate_meta(meta)
    kind,p,s,stopped=(meta[k] for k in ("kind","pin","evidence","stopped"))
    check(kind in ("matrix-parity","matrix-plan","turn-window","pointwise"),"wrong performance study")
    files=entries(folder,kind)
    v=runpy.run_path(str(SRC/KINDS[kind]))
    if kind=="matrix-parity":
        doc=v["replay"](folder/"records",p,s)
        success=(doc["disposition"]=="identical_fixture_words" and doc["observed_on_ac"])
        check(doc["pin"]==p and doc["evidence"]==s and success is (not stopped)
              and len(files)==doc["compared"]+3 and doc["compared"]==len(doc["checked"])
              and doc["reader_eligible"] is doc["model_loaded"] is doc["timing_eligible"] is
              doc["dispatch"] is doc["release"] is False,"parity scope")
        if success:
            check(doc["words_per_arm"]==1433*512 and doc["compared"]==10,"parity completeness")
        return doc
    if kind=="pointwise":
        doc=v["replay"](folder/"records",p,s)
        check(doc["registration"]==p and doc["synthetic"] is True and
              doc["eligible_for_release"] is doc["eligible_for_dispatch"] is False and
              doc["arms"]==["rect","point"],"pointwise scope")
        if stopped:
            check(doc["exit"]!=0 and "orders" not in doc and doc["terminal"] and
                  doc["consider_real_packed_screen"] is False,"compiler or arithmetic refusal")
        else:
            check(doc["exit"]==0 and doc["dispatches"]==50 and doc["checked_words"]==262144000 and
                  set(doc["orders"])=={"pooled","AB","BA"},"pointwise completeness")
    elif kind=="turn-window":
        doc,hashes=v["review"](folder,p,s,partial=stopped)
        check(hashes=={k:receipt(z) for k,z in files.items()} and
              doc["original_gate_pass"] is doc["release_eligible"] is False and
              (doc["failure"] is not None)==stopped,"turn-window failure status")
        if not stopped:
            check(doc["correct_stops"]==30 and doc["verified"]==15 and doc["active_pairs"]==2 and
                  doc["verified_post_return_roots"]==30 and doc["longer_continuation_verified"],
                  "turn-window observations")
    else:
        doc=v["replay"](folder,p,s)
        check(doc["ttft_measured"] is doc["reader_test_authorized"] is doc["eligible_for_release"] is False
              and set(doc["lengths"])==(set() if stopped else {"8192","32704"}) and
              doc["disposition"]==("review_only" if not stopped and
                  all(z["screen_pass"] for z in doc["lengths"].values()) else "stop"),
              "operator estimates cannot authorize dispatch")
    check(doc["complete"] is (not stopped) and doc["evidence_sha256"]==s,"receipt scope")
    return doc


def fit_operand_replay(folder,meta):
    """Reconstruct synthetic operand words before interpreting the rounding rule."""
    validate_meta(meta)
    check(meta["kind"]=="fit-operand" and not meta["stopped"],"incomplete arithmetic probe")
    entries(folder,meta["kind"])
    raw=runpy.run_path(str(SRC/KINDS["fit-operand"]))
    doc=raw["replay"](folder,meta["pin"],meta["evidence"])
    check(doc["prefill_order"] in ("prefill_split_round","prefill_one_round")
          and doc["modes"]==["off","shadow","fit"] and doc["verified_synthetic_operands"] is True
          and doc["model_executed"] is doc["timing_eligible"] is doc["release_qualified"] is False
          and doc["accepted_groups"]==31 and doc["groups_per_mode"]==64
          and doc["compared_mlx_key_words"]==6144 and doc["compared_native_key_words"]==12288
          and doc["changed_shadow_coefficients"]==doc["changed_nibbles"]==0,
          "arithmetic scope or coverage changed")
    return doc


def recovery_check(folder,kind,doc,pin,evidence,stopped):
    plan=parse(read(folder/"plan.json"))
    if kind=="order-robustness":
        check(all(plan[a]==doc[b] for a,b in (("parent_pin","order_pin"),("parent_evidence","order_evidence"),
                  ("k32_pin","k32_pin"),("k32_evidence","k32_evidence"),("stage","stage"))),
              "decoding scale parent drift")
        return runpy.run_path(str(SRC/"ProjectOrderRobustness/check.py"))["validate"](kind,doc,pin,evidence,stopped)
    field="operand" if kind=="fit-trial" else "parents"
    check(encode(plan[field])==encode(doc[field]),"different quality probe control")
    if kind=="digit-choice":
        runpy.run_path(str(SRC/"ProjectDigitChoice/catalog_check.py"))["validate"](doc,pin,evidence,stopped)
        return runpy.run_path(str(SRC/"ProjectDigitAudit/review.py"))["audit"](folder,pin,evidence,doc)
    return runpy.run_path(str(SRC/"ProjectRecoveryPanels/check.py"))["validate"](kind,doc,pin,evidence,stopped)


def quality_sources(folder,meta,bank,catalog=None):
    """Use published parents. Only a split trial can use the stopped joint experiment."""
    k=meta["kind"]
    api=runpy.run_path(str(SRC/KINDS[k]))
    plan=parse(read(folder/"plan.json"))
    check(receipt(read(folder/"plan.json"))==meta["pin"],"quality plan identity")
    if k=="earlier-value":
        parent=prior(bank,plan["parent_pin"],plan["parent_evidence"],("history-split",))
        expected=bank/"hsv-01"
        index=read(expected/"index.json")
        check(plan["study"]==k and plan["prior_joint_failure"] is True and
              (plan["parent_pin"],plan["parent_evidence"])==(api["V"]["PIN"],api["V"]["EVIDENCE"]) and
              Path(parent[0])==expected/"data" and receipt(index)==
              "e95e955337dd74b4b32f26a61b13210b06f8d7f6c2434354afe1ea7d8183068f" and
              (catalog is None or catalog.get(expected.name,{}).get("stamp")==receipt(index)),
              "different earlier-value parent")
        return api,parent
    if k=="history-split":
        parent=prior(bank,plan["parent_pin"],plan["parent_evidence"],("layer-history",),allow_stopped=True)
        where=Path(parent[0]).parent
        index=read(where/"index.json")
        check(parse(index)["study"]["stopped"] is True and plan["prior_joint_failure"] is True and
              (catalog is None or catalog.get(where.name,{}).get("stamp")==receipt(index)),
              "missing failed joint sentinel")
        return api,parent
    check(k=="k32-completion" and plan["parent"]["indices"]==api["K"]["INDEX"],"completion parents")
    for name,stamp in api["K"]["INDEX"].items():
        check(receipt(read(bank/name/"index.json"))==stamp and
              (catalog is None or catalog.get(name,{}).get("stamp")==stamp),"unknown archive")
    return api,None


def session_parents(folder,meta,root,catalog=None):
    k=meta["kind"]
    api=runpy.run_path(str(SRC/KINDS[k]))
    plan=parse(read(folder/"plan.json"))
    parents={}
    for role,(kind,p,e) in api["requirements"](k,plan).items():
        location=prior(root,p,e,(kind,))
        if catalog is not None:
            parent=Path(location[0]).parent
            entry=catalog.get(parent.name,{})
            check(entry.get("kind")==kind and entry.get("stopped") is False and
                  entry.get("registration")==p and entry.get("stamp")==receipt(read(parent/"index.json")),
                  "unregistered session parent")
        parents[role]=location
    return api,parents


def replay(folder,meta,tokenizer):
    validate_meta(meta)
    k,p,s = meta["kind"],meta["pin"],meta["evidence"]
    if k=="paired-pilot":
        path=SRC/KINDS[k]
        primary=runpy.run_path(str(path))["replay"](folder,p,s,tokenizer)
        checked=runpy.run_path(str(path.with_name("panel.py")))["close"](folder,p,s,meta["stopped"])
        check(encode(checked)==encode(primary),"writer readback disagrees")
        return primary
    if k in ("restore-probe","restore-keys"):
        review=runpy.run_path(str(SRC/KINDS[k]))
        doc=review["replay"](folder,p,s,tokenizer)
        display=runpy.run_path(str((SRC/KINDS[k]).with_name("panel.py")))
        check(encode(display["display_replay"](folder,meta,EVIDENCE))==encode(doc),"probe mismatch")
        return doc
    if k in ("history-split","earlier-value","k32-completion"):
        api,parent=quality_sources(folder,meta,EVIDENCE)
        if k in ("history-split","earlier-value"):
            return api["replay"](folder,p,s,tokenizer,parent,meta["stopped"])
        doc=api["K"]["replay"](folder,p,s,tokenizer,bank=EVIDENCE)
        api["verified_view"](doc,p,s,meta["stopped"])
        return doc
    if k in ("turn-window","matrix-plan","pointwise","matrix-parity"):
        return performance_replay(folder,meta)
    if k in SESSIONS:
        api,linked_parents=session_parents(folder,meta,EVIDENCE)
        return api["replay"](k,folder,p,s,linked_parents,tokenizer,meta["stopped"])
    if k=="fit-operand":
        return fit_operand_replay(folder,meta)
    if k=="private-drain":
        return private_replay(folder,meta,EVIDENCE)
    if k=="receiver-drain":
        return receiver_replay(folder,meta,EVIDENCE,tokenizer=tokenizer)
    flags = ["--pin",p]
    if k in SEALED:
        flags = ["--stamp",s]
        if k in ("warm-keys","late-warm"):
            plan=parse(read(folder/"plan.json"))
            flags.extend(["--pin",p,*warm_key_parents(EVIDENCE,plan)])
    elif k in (*HOSTS,"shuffle-run","unrelated-repeat",*ATTEMPTS):
        flags += ["--stamp",s]
    elif k!="ac":
        flags += ["--evidence",s]
    # OlderValues has mutually exclusive partial and sealed replay modes.
    # Even a sealed stop must use its recorded evidence digest.
    if meta["stopped"] and k not in ("older-values","unrelated-repeat","dictionary","restore-fit","restore-service","restore-cap","activation-counts","timed-state","launch-footprint","tight-cache","chunk-drain","natural-state","backend-clocks",*ATTEMPTS):
        flags.append("--partial")
    if k=="sustained-long":
        ref=parse(read(folder/"plan.json"))["short"]
        flags.extend(["--parent",*prior(EVIDENCE,ref["pin"],ref["stamp"],("sustained-chat",))])
    if k=="prefix-joint":
        origin,device_pin,device_evidence=prefix_parent(EVIDENCE,parse(read(folder/"plan.json"))["parent"])
        flags+=["--parent",origin,"--parent-pin",device_pin,"--parent-evidence",device_evidence]
    if k=="natural-state":
        parent=parse(read(folder/"plan.json"))["timed"]
        flags.extend(["--timed",*prior(EVIDENCE,parent["pin"],parent["evidence"],("timed-state",))])
    if k in ("restore-service","restore-cap"):
        flags.extend(service_parents(EVIDENCE,parse(read(folder/"plan.json")),k=="restore-cap"))
    if k=="restore-fit":
        plan=parse(read(folder/"plan.json"))
        if plan["size"]==32704:
            parent=plan["short"]
            flags.extend(["--short",*prior(EVIDENCE,parent["pin"],parent["evidence"],("restore-fit",))])
    if k=="fit-trial":
        operand=parse(read(folder/"plan.json"))["operand"]
        flags.extend(["--operand",*prior(EVIDENCE,operand["pin"],operand["evidence"],("fit-operand",))])
    if k=="list-order":
        plan=parse(read(folder/"plan.json"))
        archive,_,_=prior(EVIDENCE,plan["parent_pin"],plan["parent_evidence"],("selective",))
        check(Path(archive)==EVIDENCE/"k32-02/data","different list-order parent")
    if k in ("layer-history","order-robustness","recall-groups"):
        plan=parse(read(folder/"plan.json"))
        archive,_,_=prior(EVIDENCE,plan["k32_pin"],plan["k32_evidence"],("selective",))
        check(Path(archive)==EVIDENCE/"k32-02/data","different precision anchor")
    if k in ("early-keys","choice-margin","layer-history","order-robustness","recall-groups"):
        plan=parse(read(folder/"plan.json"))
        archive,_,_=prior(EVIDENCE,plan["parent_pin"],plan["parent_evidence"],("list-order",))
        check(Path(archive)==EVIDENCE/"order-01/data","different early key parent")
    if k=="tail-values":
        plan=parse(read(folder/"plan.json"))
        parent=prior(EVIDENCE,plan["parent_pin"],plan["parent_evidence"],("early-keys",),allow_stopped=True)
        check(parse(read(Path(parent[0]).parent/"index.json"))["study"]["stopped"] is True,
              "value comparison requires a stopped key screen")
        order=prior(EVIDENCE,plan["order_pin"],plan["order_evidence"],("list-order",))
        check(Path(order[0])==EVIDENCE/"order-01/data","different value order control")
        flags.extend(["--keys",*parent])
    if k=="generated-history":
        plan=parse(read(folder/"plan.json"))
        flags.extend(history_parents(EVIDENCE,plan))
        order=prior(EVIDENCE,plan["order_pin"],plan["order_evidence"],("list-order",))
        check(Path(order[0])==EVIDENCE/"order-01/data","wrong history order parent")
    if k=="older-keys":
        plan=parse(read(folder/"plan.json"))
        flags.extend(older_parents(EVIDENCE,plan))
    if k=="older-values":
        plan=parse(read(folder/"plan.json"))
        flags.extend(older_values(EVIDENCE,plan))
    if k=="question-precision":
        plan=parse(read(folder/"plan.json"))
        flags.extend(question_parents(EVIDENCE,plan))
        order=prior(EVIDENCE,plan["order_pin"],plan["order_evidence"],("list-order",))
        check(Path(order[0])==EVIDENCE/"order-01/data","different original logbook")
    if k=="dictionary":
        plan = parse(read(folder/"plan.json"))
        fast,_,_ = prior(EVIDENCE,plan["parent_pin"],plan["parent_evidence"],("fast-k32",),allow_stopped=True)
        first,_,_ = prior(EVIDENCE,plan["control_pin"],plan["control_evidence"],("selective",))
        check(Path(fast)==EVIDENCE/"fast-k32-01/data" and Path(first)==EVIDENCE/"k32-02/data" and
              parse(read(Path(fast).parent/"index.json"))["study"]["stopped"] is True,
              "different dictionary audit parents")
    if k=="transfer-cancel":
        parent=parse(read(folder/"plan.json"))["parent"]
        origin,_,_=prior(EVIDENCE,parent["pin"],parent["evidence"],("transition",))
        check(Path(origin)==EVIDENCE/"t-edge-32704-02/data","wrong transfer parent")
    if k=="shared-packed":
        parent=parse(read(folder/"plan.json"))["parent"]
        flags.extend(packed_parents(EVIDENCE,parent))
    if k=="late-receiver":
        parent=parse(read(folder/"plan.json"))["parent"]
        shared=parent["shared"]
        flags.extend(["--shared",*prior(EVIDENCE,shared["pin"],shared["stamp"],("shared-k32",)),
                      "--receiver",*prior(EVIDENCE,parent["pin"],parent["stamp"],("receiver",))])
    if k in ("receiver","width-inventory"):
        parent=parse(read(folder/"plan.json"))["parent"]
        flags.extend(["--parent",*prior(EVIDENCE,parent["pin"],parent["stamp"],("shared-k32",))])
    if k=="distinct-chat":
        plan=parse(read(folder/"plan.json"))
        parent=plan["parent"]
        flags.extend(["--control",*prior(EVIDENCE,parent["pin"],parent["stamp"],("background",))])
        check([r["profile"] for r in plan["priors"]]==["layer","decode","cancel-chat","cancel-agent"],
              "missing or reordered parent")
        for record in plan["priors"]:
            flags.extend(["--prior",*prior(EVIDENCE,record["pin"],record["stamp"],("retained",))])
    if k=="retained":
        parent=parse(read(folder/"plan.json"))["parent"]
        flags.extend(["--control",*prior(EVIDENCE,parent["pin"],parent["stamp"],("background",))])
    if k in ("panel","repeat",*LINKED_SCREEN):
        flags.extend(parents(EVIDENCE,k,parse(read(folder/"plan.json"))))
    if k=="query":
        flags.extend(["--first",str(EVIDENCE/"first-01"/"data")])
    if k not in (*BLOCKS,"ac","unrelated-repeat","follow-up","follow-compile","prefix-device","prefix-joint","shuffle-run","activation-counts","timed-state","launch-footprint","tight-cache","chunk-drain"):
        flags.extend(["--tokenizer",str(tokenizer)])
    cmd = [sys.executable,"-I","-B",str(SRC/KINDS[k])]
    if k not in ("ac","shuffle-run"):
        cmd.append("replay")
    env = {name:os.environ[name] for name in ("PATH","TMPDIR","HOME","LANG") if name in os.environ}
    env.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    proc = subprocess.run([*cmd,str(folder),*flags],cwd=ROOT,env=env,stdout=subprocess.PIPE,timeout=180)
    doc = parse(proc.stdout)
    if k=="follow-compile":
        follow_compile_check(doc,p,s)
    if k=="prefix-device":
        prefix_device_check(doc,p,s)
    if k=="prefix-joint":
        prefix_joint_check(doc,p,s,device_pin,device_evidence)
    if k=="chunk-drain":
        plan=parse(read(folder/"plan.json"))
        path,_,_=prior(EVIDENCE,plan["parent_plan"],plan["parent_evidence"],("tight-cache",))
        check(Path(path)==EVIDENCE/"tight-01/data","tight anchor")
        chunk_check(doc,p,s,meta["stopped"])
    if k=="half-exact":
        half_check(doc,p,s)
    if k=="backend-clocks":
        check(proc.returncode==int(meta["stopped"]),"backend observer return code")
        doc["scorecard"]=backend_check(doc,p,s,meta["stopped"])
    if k=="g5":
        grouped_check(doc,p,s)
        check(proc.returncode==int(bool(doc["failed"]) or not doc["guarded"]),"grouped return code")
    if k=="rolling":
        rolling_check(doc,p,s)
    if k=="mixed-operands":
        operands_check(doc,p,s)
    if k in ("staggered-attention","slab-schedule"):
        check(proc.returncode==0,"staggered attention replay failed")
        stagger_check(doc,p,s,meta["stopped"],k)
    if k=="paired-panels":
        panel_attention_check(doc,p,s)
        check(proc.returncode==int(not doc["exact"] or not doc["mlx_active_below_cap"]),
              "paired panel return code")
    if k in ("launch-footprint","tight-cache"):
        fresh_memory_check(k,doc,p,s,meta["stopped"])
        check(proc.returncode==int(meta["stopped"]),"fresh memory return code")
    if k=="natural-state":
        natural_check(doc,p,s,meta["stopped"])
        check((doc["timed_pin"],doc["timed_evidence"])==(parent["pin"],parent["evidence"]),
              "natural parent changed")
    if k=="timed-state":
        state_check(doc,p,s,meta["stopped"])
        check(proc.returncode==int(meta["stopped"]),"timed state return code")
    if k=="activation-counts":
        activation_check(doc,p,s,meta["stopped"])
    if k in ("restore-service","restore-cap"):
        service_check(doc,p,s,meta["stopped"],k=="restore-cap")
    if k=="restore-fit":
        doc["budget_check"]=fit_check(doc,p,s,meta["stopped"])
    if k=="locality":
        tile_check(doc,p,s)
    if k=="unrelated-repeat":
        unrelated_check(doc,p,s,meta["stopped"])
    if k=="transfer-cancel":
        transfer_check(doc,p,s,meta["stopped"],parent)
    if k=="key-regions":
        regions_check(doc,p,s,meta["stopped"])
    if k in ("receiver","late-receiver"):
        receiver_check(doc,p,s,meta["stopped"],parent,late=k=="late-receiver")
    if k=="shared-packed":
        packed_service_check(doc,p,s,meta["stopped"],parent)
    if k=="width-inventory":
        inventory_check(doc,p,s,meta["stopped"],parent)
    if k=="sustained-chat":
        sustained_check(doc)
    if k=="sustained-long":
        sustained_long_check(doc)
    if k in ("private-service","prompt-polling"):
        private_check(k,doc)
    if k in ("yield","postnorm"):
        r=doc["summary"]
        check(r["processes"]==16 and r["loaded"]==r["standalone"]==8 and
              r["matched_active_states"]==32 and r["warmup_ids"]==112 and
              r["delivered_ids"]=={8192:560,32704:504}[r["n"]] and r["correct_chats"]==16 and
              r["release_qualified"] is r["paired_p95_established"] is False and
              r["by_arm"]["full"]["decode"]["completed_blocks"]==0,"yield scope")
        if k=="postnorm":
            reader=runpy.run_path(str(SRC/"ProjectInterruptionBudget/study.py"))
            again=reader["Budget"].outcome(doc["runs"],dict(n=8192,profile="screen"))
            check(again==r and r["n"]==8192 and len(r["pairs"])==4,"interruption clock drift")
    if k=="shared-k32":
        runpy.run_path(str(SRC/"ProjectSharedKeysCheck/link.py"))["verify"](folder,meta,doc)
    if k=="distinct-chat":
        check(doc["pin"]==p and doc["stamp"]==s and doc["timing_eligible"] is doc["release_qualified"] is False
              and doc["contract_verified"] is doc["complete"] is (not meta["stopped"])
              and bool(doc["failures"]) is meta["stopped"],"invalid distinct-chat status")
        if doc["complete"]:
            check(doc["controls_verified"] is True and doc["matched_ids"]==467 and not doc["pending"] and
                  [x["matched_ids"] for x in doc["cases"]]==[7,7,126,126,123,78] and
                  [x["final_private"] for x in doc["cases"]]==["chat_t0","chat_t1","chat_t1","chat_t1","chat_t0","chat_t1"] and
                  all(x["nested_peak_bytes"]==448266240 for x in doc["cases"][2:]),
                  "wrong private replacement outcome")
    if k=="retained":
        counts={"layer":183,"decode":183,"cancel-chat":180,"cancel-agent":135}
        check(doc["pin"]==p and doc["stamp"]==s and doc["release_qualified"] is False and
              doc["timing_eligible"] is False and doc["slot_checks"]==15 and
              doc["matched_ids"]==counts[doc["profile"]] and type(doc["contract_verified"]) is bool,
              "retained interruption scope")
    if k=="background":
        check(doc["pin"]==p and doc["stamp"]==s and doc["release_qualified"] is False and
              doc["timing_eligible"] is False and doc["slot_checks"]==18 and doc["matched_ids"]==98 and
              doc["exact_turns"]==5 and doc["fresh_seed_reused"]==0 and
              type(doc["contract_verified"]) is bool,"background release scope")
    if k=="short-rows":
        check(doc["pin"]==p and doc["evidence"]==s and doc["release_qualified"] is False and
              doc["shapes"]["42"]["advance_to_separate_trial"] is False,"short rows scope")
    if k=="mixed-issue":
        check(doc["pin"]==p and doc["evidence_sha256"]==s and
              doc["eligible_for_release"] is doc["promotion"] is False and doc["synthetic_only"] is True
              and doc["environment_verified"] is True and doc["clock_missing"] is False
              and doc["incomplete_event_bytes"]==0 and
              doc["complete"] is (doc["failure"] is None),"synthetic mixed-issue scope")
        check((doc["arithmetic_exact"] or not doc["timing_commands_including_warmups"]) and
              (not doc["complete"] or len(doc["checks"])==6 and len(doc["timing_results"])==2)
              and all(v["promotion"] is False for v in doc["sensitivity"].values()),
              "timing requires arithmetic agreement")
    if k=="contiguous":
        parent=EVIDENCE/"affine-01"
        check(receipt(read(parent/"index.json"))=="5bb794b214459c2727f99cabb80bd6e3674e44737d619439dbc2c1465bfa99ca",
              "changed alias control")
        index=parse(read(parent/"index.json"))
        saved=read(parent/"data/records/events.jsonl")
        check(receipt(saved)==index["files"]["records/events.jsonl"],"changed control rows")
        original=parse(saved.splitlines()[2])
        constants=runpy.run_path(str(SRC/KINDS[k]))["FIRST"]
        check(original["inputs"]+original["oracle"]==constants,"different packed comparator")
        check(doc["pin"]==p and doc["evidence_sha256"]==s and doc["release_qualified"] is False
              and doc["timing_study"] is False and len(doc["rows"])==8 and
              doc["all_shapes_exact"] is doc["complete"] is (doc["failure"] is None),
              "invalid contiguous diagnostic")
    if k=="affine":
        check(doc["pin"]==p and doc["evidence_sha256"]==s and doc["release_qualified"] is False
              and len(doc["rows"])==8 and doc["complete"] is (doc["failure"] is None)
              and (doc["complete"] or not any(v["advance"] for v in doc["lengths"].values())),
              "unsupported matrix advance")
    if k=="history-fragments":
        check(doc["registration"]==p and doc["evidence_sha256"]==s and doc["synthetic"] is True and
              doc["eligible_for_release"] is False and doc["shapes"]==18 and doc["pairs"]==144 and
              doc["inverse_words"]==doc["kv_words"]==602869760 and doc["aligned_planes"]==72 and
              doc["attention_words_per_pass"]==188426240 and doc["short_fallbacks"]==3 and
              doc["exact"] is (not doc["failures"]),"history fragment registration")
        passed=(doc["exact"] and doc["long_totals"]["at_least_ten_percent"] and
                all(t["faster"] for t in doc["long_by_order"].values()))
        check(doc["advance_to_first_reads"] is passed and (doc["proxy_if_proportional"] is None)==(not passed),
              "invalid fragment advancement")
    if k=="word-decode":
        check(doc["registration"]==p and doc["evidence_sha256"]==s and
              doc["eligible_for_release"] is False,"matrix scope")
    if k=="shuffle-run":
        check(doc["pin"]==p and doc["stamp"]==s and not doc["release_qualified"],"bad decoder proof")
    if k=="dictionary":
        check(doc["plan_sha256"]==p and doc["complete"] is (not meta["stopped"]) and
              doc["dictionary_pair_matched"] is doc["complete"] and
              bool(doc["failures"]) is meta["stopped"] and doc["original_failure_preserved"] is True and
              doc["timing_eligible"] is False and doc["release_qualified"] is False,
              "dictionary audit cannot qualify a route")
    if k=="control8k":
        archive,_,_=prior(EVIDENCE,doc["parent_pin"],doc["parent_evidence"],("selective",))
        check(Path(archive)==EVIDENCE/"k32-02/data" and doc["plan_sha256"]==p and
              doc["complete"] is (not meta["stopped"]) and doc["original_gate_unchanged"] is True and
              doc["timing_eligible"] is False and doc["release_qualified"] is False and
              doc["eligible_for_unseen"] is False and doc["documents"]==1 and
              (doc["timing_diagnostic"] is None) is meta["stopped"],"invalid 8K control scope")
    if k in QUALITY:
        check(doc.get("evidence_sha256")==s,"quality receipt")
        if k=="recall-groups":
            check(proc.returncode==int(meta["stopped"]),"recall trial exit status")
            recall_check(folder,plan,doc,p,s,meta["stopped"])
        if k in ("digit-choice","current-row","fit-trial","order-robustness"):
            recovery_check(folder,k,doc,p,s,meta["stopped"])
        if k=="cross-history":
            cross_check(doc,p,s,meta["stopped"])
        if k=="layer-history":
            check(all(plan[key]==doc[key] for key in
                      ("parent_pin","parent_evidence","k32_pin","k32_evidence","stage")),
                  "layer parent drift")
            layer_check(doc,p,s,meta["stopped"])
        if k=="choice-margin":
            check(doc["parent_pin"]==plan["parent_pin"] and doc["parent_evidence"]==plan["parent_evidence"],
                  "choice margin anchor drift")
            choice_check(doc,p,s,meta["stopped"])
        if k=="early-keys":
            check(doc["parent_pin"]==plan["parent_pin"] and doc["parent_evidence"]==plan["parent_evidence"],
                  "early key anchor drift")
            early_check(doc,p,s,meta["stopped"])
        if k=="tail-values":
            check(all(plan[key]==doc[key] for key in
                      ("order_pin","order_evidence","parent_pin","parent_evidence","plane")) and
                  plan["keys"]["key_ids"]==doc["key_sham_ids_sha256"] and
                  plan["keys"]["holds"]==doc["key_sham_holds"],"value comparison anchor drift")
            value_check(doc,p,s,meta["stopped"])
        if k=="generated-history":
            check(all(plan[key]==doc[key] for key in
                      ("order_pin","order_evidence","parent_pin","parent_evidence","keys","values","question")),
                  "history dependency mismatch")
            history_check(doc,p,s,meta["stopped"])
        if k=="older-keys":
            check(proc.returncode==int(meta["stopped"]) and all(plan[key]==doc[key] for key in
                  ("order_pin","order_evidence","parent_pin","parent_evidence","keys","choice_index","stage")),
                  "older key dependency or status mismatch")
            older_check(doc,p,s,meta["stopped"])
        if k=="older-values":
            check(proc.returncode==int(meta["stopped"]),"older value status")
            older_values(EVIDENCE,plan,doc,meta)
        if k=="question-precision":
            check(all(plan[key]==doc[key] for key in
                      ("order_pin","order_evidence","parent_pin","parent_evidence","keys")) and
                  plan["values"]["pin"]==doc["parent_pin"] and
                  plan["values"]["evidence"]==doc["parent_evidence"],"question dependency mismatch")
            question_check(doc,p,s,meta["stopped"])
        if k=="panel":
            panel_endpoint(doc,p,meta["stopped"])
        if k=="list-order":
            check(doc["plan_sha256"]==p and doc["complete"] is (not meta["stopped"]) and
                  doc["documents"]==1 and doc["eligible_for_unseen"] is False and
                  doc["release_qualified"] is False and doc["timing_eligible"] is False and
                  bool(doc["contrasts"]) is doc["complete"],"invalid list-order scope")
        if meta["stopped"]:
            check(doc["failures"] and (not doc.get("complete")),"only a recorded failure may close a partial run")
    if k in SEALED:
        check(doc["pin"]==p and (doc if k=="combined" else doc["summary"])["complete"],"sealed registration")
        if k=="admission":
            admission_check(doc)
        if k=="warm-keys":
            warm_key_check(doc,plan["profile"]=="contract")
        if k=="late-warm":
            check(plan["profile"]=="feedback" and plan["coverage"]==doc["summary"]["coverage"],
                  "changed late coverage")
            late_warm_check(doc)
    check(proc.returncode==0 or (k=="history-fragments" and proc.returncode==1 and not doc["exact"])
          or (k=="paired-panels" and proc.returncode==1 and not (doc["exact"] and doc["mlx_active_below_cap"]))
          or (k=="g5" and proc.returncode==1 and not doc["allow_engine_study"])
          or (k in ("timed-state","launch-footprint","tight-cache","chunk-drain","natural-state","backend-clocks","intervention","query","dictionary","list-order","early-keys","tail-values","question-precision","generated-history","older-keys","older-values","recall-groups","layer-history","choice-margin","digit-choice","current-row","fit-trial","order-robustness","control8k",*LINKED_SCREEN) and meta["stopped"] and proc.returncode==1),
          "replay failed "+k)
    if k in ("background","retained"):
        # Check the full receipt before the reader-facing summary omits its payload hashes.
        runpy.run_path(str(SRC/"ProjectReleaseReview/review.py"))["review"](folder,meta,doc)
    return doc


def derived(kind,result):
    if kind=="paired-pilot":
        return runpy.run_path(str(SRC/"ProjectPairedPilot/panel.py"))["summarize"](result)
    if kind=="k32-completion":
        return runpy.run_path(str(SRC/KINDS[kind]))["verified_view"](
            result,result["pin"],result["evidence"],not result["complete"])
    if kind in ("history-split","earlier-value"):
        return runpy.run_path(str(SRC/KINDS[kind]))["validate"](
            result,result["plan_sha256"],result["evidence_sha256"],not result["complete"])
    if kind=="turn-window":
        return {k:v for k,v in result.items() if k not in ("attempts","pairs")}
    if kind in SESSIONS:
        panel=result["session"]
        return runpy.run_path(str(SRC/KINDS[kind]))["validate"](
            kind,result,result["pin"],panel["evidence"],panel["stopped"])
    if kind=="fit-operand":
        return {k:v for k,v in result.items() if k not in ("stage","binary","pin","evidence")}
    if kind=="receiver-drain":
        return receiver_summary(result)
    if kind=="unrelated-repeat":
        return {k:v for k,v in result.items() if k not in ("runs","quality_per_triplet")}
    if kind in ("restore-service","restore-cap","restore-probe","restore-keys"):
        return {k:v for k,v in result.items() if k!="jobs"}
    if kind=="restore-fit":
        return {k:v for k,v in result.items() if k not in ("rows","processes")}
    if kind in ("follow-up","follow-compile"):
        return {k:v for k,v in result.items() if k!="observations"}
    if kind=="ac":
        with_effects = runpy.run_path(str(HERE/"paired.py"))["ac"](result)
        return dict(timings=with_effects,scenario=runpy.run_path(str(SRC/"ProjectAmdahl/budget.py"))["fresh"](result))
    if kind in SEALED and kind!="combined":
        return result["summary"]
    if kind=="combined":
        if result["profile"] in ("smoke","screen"):
            return runpy.run_path(str(HERE/"paired.py"))["combinations"](result)
        if result["profile"]!="safety":
            return runpy.run_path(str(HERE/"arrivals.py"))["arrivals"](result)
        return dict(summary=result["summary"],matches=result["matched_predictions"],
                    caches=result["matched_active_caches"])
    if kind in HOSTS:
        return {k:v for k,v in result.items() if k not in ("phases","trace_sha256","events_sha256")}
    if kind in ("staggered-attention","slab-schedule"):
        return {k:v for k,v in result.items() if k!="by_shape"}
    if kind in BLOCKS:
        return {k:v for k,v in result.items() if not isinstance(v,list)}
    return {k:v for k,v in result.items() if k not in ("rows","pairs","documents","cases","observations")}


def screen_for_warm(bank,n):
    candidates=[]
    for d in bank.iterdir():
        if not NAME.fullmatch(d.name) or not d.is_dir() or d.is_symlink() or not (d/"index.json").exists():
            continue
        other=parse(read(d/"index.json"))["study"]
        validate_meta(other)
        if other["kind"]!="warm":
            continue
        secure(d/"data")
        data=read(d/"data"/"plan.json")
        plan=parse(data)
        check(receipt(data)==other["pin"],"incorrect warm parent")
        if plan["n"]==n and plan["profile"]=="screen":
            candidates.append((d/"data",other))
    check(len(candidates)==1,"need exactly one registered warm screen at this length")
    return candidates[0]


def link_warm(folder,meta,tokenizer,obj):
    summary=obj["summary"]
    if summary["profile"]=="screen":
        return obj
    stage="prompt" if summary["profile"]=="prompt" else "generation"
    directory,parent=screen_for_warm(EVIDENCE,summary["n"])
    policy=runpy.run_path(str(SRC/"ProjectWarmEligibility/check.py"))
    link=policy["verify"]("replay",directory,folder,tokenizer=tokenizer,stage=stage,
                          screen_pin=parent["pin"],screen_stamp=parent["evidence"],
                          tail_pin=meta["pin"],tail_stamp=meta["evidence"])
    check(link["target_met"] is summary["target_met"] and link["complete"],"changed p95 result")
    review=runpy.run_path(str(SRC/"ProjectWarmReview/review.py"))["review"]
    detail=review(directory,folder,tokenizer=tokenizer,stage=stage,
                  screen_pin=parent["pin"],screen_stamp=parent["evidence"],
                  tail_pin=meta["pin"],tail_stamp=meta["evidence"])
    check(detail["eligibility"]==link and detail["target_met"] is summary["target_met"],
          "independent warm measurements disagree")
    return dict(obj,screen_link=link,latency_review=detail)


def observed_charges(records,meta,obj):
    admission_check(obj)
    if not obj["summary"]["clean_observation"]:
        return None
    bridge=runpy.run_path(str(SRC/"ProjectMemoryObservations/review.py"))
    check(meta["pin"]==obj["pin"] and meta["kind"]=="admission" and not meta["stopped"],
          "admission registration mismatch")
    return bridge["from_bytes"](records,meta["pin"],meta["evidence"])


def generate(folder,meta,tokenizer):
    records = entries(folder,meta["kind"])
    pin = "records/plan.json" if meta["kind"] in (*BLOCKS,"ac") else "plan.json"
    check(receipt(records[pin])==meta["pin"],"input plan differs")
    obj = replay(folder,meta,tokenizer)
    if meta["kind"]=="admission":
        obj=dict(obj,observed_charges=observed_charges(records,meta,obj))
    if meta["kind"]=="locality":
        review=runpy.run_path(str(SRC/"ProjectPanelLocality/allocations.py"))["review"]
        obj=dict(obj,allocation_review=review(records["records/samples.jsonl"]))
    if meta["kind"]=="warm":
        obj=link_warm(folder,meta,tokenizer,obj)
    current = entries(folder,meta["kind"])
    check(current==records,"records changed during replay")
    report = encode(obj)
    summary = encode(derived(meta["kind"],obj))
    index = encode(dict(schema=1,study=meta,files={k:receipt(v) for k,v in records.items()},
                        summary_sha256=receipt(summary),report_sha256=receipt(report)))
    return {"verified.json":report,"summary.json":summary,"index.json":index}


def verify(root,stamp,tokenizer):
    secure(root)
    check({x.name for x in root.iterdir()}=={"data","verified.json","summary.json","index.json"},"evidence layout")
    index = read(root/"index.json")
    check(receipt(index)==stamp,"wrong archive receipt for "+root.name)
    meta = parse(index)["study"]
    validate_meta(meta)
    out = generate(root/"data",meta,tokenizer)
    for path,raw in out.items():
        check(read(root/path)==raw,"mismatched "+path)
    return dict(stamp=stamp,kind=meta["kind"],measurements=len(parse(index)["files"]),
                stopped=meta["stopped"],registration=meta["pin"])


def add(bank,name,meta,src,tokenizer):
    validate_meta(meta)
    check(NAME.fullmatch(name),"invalid name")
    bank.mkdir(parents=True,mode=0o700,exist_ok=True)
    secure(bank)
    dst = bank/name
    check(not dst.exists() and not dst.is_symlink(),"existing study")
    files = entries(src,meta["kind"],True)
    with tempfile.TemporaryDirectory(dir=bank) as tmp:
        temp = Path(tmp)/name
        for filename,data in files.items():
            f = temp/"data"/filename
            f.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            with f.open("xb") as stream:
                stream.write(data)
        out = generate(temp/"data",meta,tokenizer)
        for filename,data in out.items():
            with (temp/filename).open("xb") as stream:
                stream.write(data)
        stamp = receipt(out["index.json"])
        verify(temp,stamp,tokenizer)
        temp.rename(dst)
    return stamp


def all_studies(bank,tokenizer,pin=None):
    secure(bank)
    expected = None
    if pin is not None:
        raw = read(bank.parent/"catalog.json")
        check(receipt(raw)==pin,"unrecognized catalog")
        expected = parse(raw)["studies"]
    checks = {}
    for d in sorted(bank.iterdir()):
        check(NAME.fullmatch(d.name),"invalid entry")
        check(expected is None or d.name in expected,"unregistered study")
        secure(d)
        stamp = expected[d.name]["stamp"] if expected is not None else receipt(read(d/"index.json"))
        checks[d.name] = verify(d,stamp,tokenizer)
        print(d.name,checks[d.name]["measurements"],stamp[:12],file=sys.stderr)
    check(len(checks)>0 and (expected is None or expected==checks),"incomplete catalog")
    data = encode(dict(schema=1,studies=checks))
    if pin is not None:
        check(receipt(data)==pin,"catalog mismatch")
    return data


if __name__=="__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer",type=Path,required=True)
    stages = parser.add_subparsers(dest="stage",required=True)
    a = stages.add_parser("add")
    a.add_argument("name")
    a.add_argument("kind",choices=sorted(KINDS))
    a.add_argument("source",type=Path)
    a.add_argument("--pin",required=True)
    a.add_argument("--evidence")
    a.add_argument("--stopped",action="store_true")
    stages.add_parser("catalog")
    stages.add_parser("verify").add_argument("--pin",required=True)
    args = parser.parse_args()
    tok = args.tokenizer.resolve(strict=True)
    if args.stage=="add":
        m = {key:getattr(args,key) for key in ("kind","pin","evidence","stopped")}
        print(add(EVIDENCE,args.name,m,args.source.absolute(),tok))
    else:
        content = all_studies(EVIDENCE,tok,args.pin if args.stage=="verify" else None)
        if args.stage=="catalog":
            target = EVIDENCE.parent/"catalog.json"
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                f = Path(folder)/"catalog.json"
                f.write_bytes(content)
                f.replace(target)
        print(receipt(content))
