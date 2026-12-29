"""One-sided device budget diagnostics for sealed warm admission panels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = HERE.parent/"ProjectAdmissionProbe"
LIMIT = (12 << 30) - 1  # Convert the strict study limit to an inclusive byte ceiling.
ROW = 46_080
NAMES = ("00.json","01.json","02.json")
FILES = set(NAMES) | {"plan.json","registry.json","verified.json"}
# Canonical hashes of the original warm plans after removing the eight probe-specific fields.
COMMON = {8192: "6890b65675a025b192420185d33318b2c73f8d09ba84ccabb6f56f97f64dd9df",
          32704: "39f3183ad1c4d48b9b85052660afa3b760accd30b02cabf3ff84104bb1148413"}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def pinned(path,pin):
    require(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,
            "changed accounting dependency "+path.name)
    return path


for file,pin in {
    "ProjectAdmissionMetrics/AdmissionMetrics.cpp":"87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
    "ProjectMemoryEnvelope/MemoryEnvelope.cpp":"4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
    "ProjectAdmissionProbe/check.py":"77e67c0fcf5c49125043cba7e65366799ebec0424980399886b32e8c58efb56d",
    "ProjectAdmissionProbe/study.py":"6c63c250da1ea43284a80aeae08370e7250d531ed9f5970e7cf18a25b0f35a82",
}.items():
    pinned(HERE.parent/file,pin)
P = runpy.run_path(str(PROBE/"study.py"))
REG = runpy.run_path(str(pinned(ROOT/"scripts/project/registration.py",
                    "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5")))
Q,Probe = P["Q"],P["Probe"]
encode,digest = P["L"]["encode"],P["L"]["digest"]


def authenticate(raw,pin,stamp):
    """Replay the exact bytes used for analysis. The external pin and seal are prerequisites."""
    require(all(type(h) is str and re.fullmatch("[a-f0-9]{64}",h) and h!="0"*64
                for h in (pin,stamp)), "explicit plan pin and seal required")
    Q["linked"](raw,pin,stamp)  # Includes originals 03–05, counter chronology and planner inputs.
    parsed = {k:REG["parse"](v) for k,v in raw.items()}
    require(all(encode(v)==raw[k] for k,v in parsed.items()),"noncanonical receipt")
    plan = parsed["plan.json"]
    n = plan["n"]
    cmds,arms = Probe.schedule(n,"observe")
    shard_sizes = Q["sizes"](plan["additional"]["shard_bytes"])
    special = dict(binary=plan["binary"],additional=dict(Probe.files(),shard_bytes=shard_sizes),
                   arms=arms,commands=cmds,profile="observe",purpose=Probe.purpose,
                   sources=Probe.source,study=Probe.name)
    REG["registration"](plan["binary"])
    require(digest(encode({k:v for k,v in plan.items() if k not in special}))==COMMON[n],
            "changed device, model, score or registered control")
    require(encode({k:plan[k] for k in special})==encode(special),"different probe configuration")
    rows = [parsed[k] for k in NAMES]
    # Use the real sender replay, including host samples and ACK. Scores are pinned above.
    report = P["Study"]([REG]).summarize(plan,pin,rows)
    require(encode(report)==raw["verified.json"],"changed sender or observation report")
    require(report["summary"]["clean_observation"] is True,"hold incomplete or off-route evidence")
    return plan,rows


def charge(sample,mapped,limit):
    """Count already-held KV once, and transfer the future ticket reserve on a private claim."""
    q,d = sample["input"],sample["decision"]
    held = q["prefix"]+q["private"]+q["flight"]
    extra = d["candidate"]+max(d["chunk"],d["tail"])
    reserve = 0 if q["work"]==3 else q["reserve"]
    required = held+extra+reserve
    require((held,extra,required)==(d["held"],d["extra"],d["required"]) and
            required<=q["limit"] and d["accepted"] is True,"inconsistent KV charge")
    floor = mapped+required
    # AdmissionMetrics requires a positive FIXED and ROUTE plus PAUSED or FOREGROUND
    # when applicable. Even one byte per required class must be representable.
    mandatory = ["fixed","route"]
    if q["flight"]:
        mandatory.append("paused")
    if reserve:
        mandatory.append("foreground")
    margin = limit-floor
    reason = ("below_known_charges" if margin<0 else
              "no_room_for_required_classes" if margin<len(mandatory) else "unknown")
    return dict(job=Q["MODULES"][sample["slot"]],held_kv_bytes=held,extra_kv_bytes=extra,
                future_chat_kv_bytes=reserve,required_kv_bytes=required,
                charge_floor_bytes=floor,remaining_for_all_unknowns_bytes=max(0,margin),
                known_shortfall_bytes=max(0,-margin),required_positive_classes=mandatory,status=reason)


def allocator_intervals(marker,limit):
    # A rising peak locates a new high somewhere between two counter reads.
    # A plateau alone supplies no local high. Do not add cached bytes.
    points = [(Q["MODULES"][s["slot"]]+"."+s["kind"],s["active_bytes"],s["peak_bytes"])
              for s in marker["metrics"]["samples"]]
    end = marker["after"]
    points.append(("audit",end["active_mlx_bytes"],end["peak_mlx_bytes"]))
    highs = []
    prev,peak = "reset",0
    for label,active,current in points:
        require(0<active<=current and peak<=current,"inconsistent allocator counter")
        if current>peak:
            highs.append(dict(between=[prev,label],peak_bytes=current))
        prev,peak = label,current
    used = {key:(a,h) for key,a,h in points}
    a,h = used["chat.admit"]
    b,k = used["chat.return"]
    # The active reads and peak reads are sequential. Bound the inclusive observation
    # window from the first active read through the second peak read, not just GPU work.
    lower = k if k>h else max(a,b)
    return dict(new_highs=highs,chat_window_min_peak_bytes=lower,chat_window_max_peak_bytes=k,
                peak_over_limit_bytes=max(0,peak-limit))


def analyze(item,limit):
    marker = item["marker"]
    metrics = marker["metrics"]
    mapped = sum(metrics["mapped_bytes"])
    admissions = [s for s in metrics["samples"] if s["kind"]=="admit"]
    charges = [charge(s,mapped,limit) for s in admissions]
    exchange = None
    if len(charges)==3:
        a,t,b = charges
        require([x["job"] for x in charges]==["agent_a","chat","agent_b"]
                and admissions[1]["input"]["flight"]==a["extra_kv_bytes"]
                and t["held_kv_bytes"]==a["extra_kv_bytes"] and b["held_kv_bytes"]==t["required_kv_bytes"],
                "missing parent reservation or retained chat")
        exchange = dict(released_reserve_less_ticket_bytes=a["required_kv_bytes"]-t["required_kv_bytes"],
                        b_over_chat_bytes=b["required_kv_bytes"]-t["required_kv_bytes"],
                        overcount_if_reserve_kept_on_claim_bytes=a["future_chat_kv_bytes"])
    last = marker["after"]
    return dict(mode=marker["mode"],charges=charges,exchange=exchange,
                mlx=allocator_intervals(marker,limit),
                rss_peak_over_limit_bytes=max(0,last["peak_resident_bytes"]-limit),
                footprint_peak_over_limit_bytes=max(0,last["peak_footprint_bytes"]-limit),
                sampled_estimate_over_limit_bytes=max(0,item["trace"]["sampled_peak_bytes"]-limit))


def from_bytes(raw,pin,stamp,ceiling_bytes=LIMIT):
    require(type(ceiling_bytes) is int and 0<ceiling_bytes<=LIMIT,"only a positive, tighter total ceiling")
    plan,items = authenticate(raw,pin,stamp)
    runs = [analyze(item,ceiling_bytes) for item in items]
    charges = [c for r in runs for c in r["charges"]]
    largest = max(charges,key=lambda c:c["charge_floor_bytes"])
    blocked = [c for c in charges if c["status"]!="unknown"]
    return dict(schema=1,n=plan["n"],pin=pin,stamp=stamp,ceiling_bytes=ceiling_bytes,
                mapped_model_charge_bytes=sum(items[0]["marker"]["metrics"]["mapped_bytes"]),
                tightest_job=largest["job"],charge_floor_bytes=largest["charge_floor_bytes"],
                accounting_status="insufficient" if blocked else "unresolved",
                first_blocked_job=blocked[0]["job"] if blocked else None,
                runs=runs,adapter_status="OSC_METRIC_MISSING",resident_non_kv_bound_bytes=None,
                other_reserved_bound_bytes=None,route_scratch_bound_bytes=None,
                authorized=False,eligible=False,prior_agent_a_incorrect=plan["n"]==32704)


def review(folder,pin,stamp,ceiling_bytes=LIMIT):
    root = Path(folder).absolute()
    require(root.resolve()==root and root.is_dir() and {p.name for p in root.iterdir()}==FILES,
            "only a complete sealed directory is supported")
    raw = {}
    for key in FILES:
        path = root/key
        require(path.is_file() and not path.is_symlink() and path.stat().st_size < 16<<20,"unsafe file")
        raw[key] = path.read_bytes()
    return from_bytes(raw,pin,stamp,ceiling_bytes)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--stamp",required=True)
    parser.add_argument("--ceiling-bytes",type=int,default=LIMIT)
    args = parser.parse_args()
    print(json.dumps(review(args.folder,args.pin,args.stamp,args.ceiling_bytes),sort_keys=True,indent=2))
