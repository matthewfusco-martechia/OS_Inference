"""Offline replay. Every accepted row must agree with the closed turn-window-02 control."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
READER="b425541f0a55241d0785b3addfac0874e45f3fa847ba85ef0ba92b77d23f94bf"
r=HERE/"reader.py"
if r.resolve()!=r or sha256(r.read_bytes()).hexdigest()!=READER:
    raise ValueError("changed reader")
B=runpy.run_path(str(r))
A,Q,D,R,S,P=(B[k] for k in ("A","Q","D","R","S","P"))
check,sha,enc,read,same,parse=(A[k] for k in ("check","sha","enc","read","same","parse"))
valid_hash=B["valid_hash"]
JOBS=Q["JOBS"]
STUDY="first-turn-ready-01"
FAILED="7881bd12c3ee7192e984379f577f48854f261a33377fe6e6b3877b150817f1dd"
SPENT="081b24f911b08566adec408334e636ea24a5a0d48b012069045da2b1e8e4f43d"
PHASES=A["PHASES"]+["prerequisite","worker"]


def parent(turn,turn_pin,turn_evidence):
    # The original reviewer has a fixed historical study label. Require both
    # externally supplied authorities. Reject the failed series and its start.
    check(valid_hash(turn_pin) and valid_hash(turn_evidence) and turn_evidence!=FAILED,
          "a new sealed turn-window-02 is required")
    path=Path(turn).absolute()
    report,hashes=A["review"](path,turn_pin,turn_evidence)
    check(report["complete"] and report["failure"] is None and report["expected"]==
          report["verified"]==len(report["attempts"])==15 and report["active_pairs"]==2 and
          report["longer_continuation_verified"] and report["correct_stops"]==
          report["verified_post_return_roots"]==30 and hashes["started.json"]!=SPENT,
          "prerequisite is incomplete")
    first=report["attempts"][0]
    roots=first["roots"]
    stops=[turn["stop_id"] for turn in first["times"]]
    for j,t in enumerate(report["attempts"]):
        same([j,roots,stops],[t["index"],t["roots"],[x["stop_id"] for x in t["times"]]],
             "parent changed active state or stop")
    doc=A["load"](path,turn_pin)
    closed=parse(read(path/"closed.json",hashes["closed.json"]))
    return dict(coordinator_series="turn-window-02",pin=turn_pin,evidence=turn_evidence,
                source=doc["build"]["stage"],binary=doc["build"]["binary"],
                started=hashes["started.json"],complete_ns=closed["end"]["unix_ns"],
                verified=15,control_roots=roots,stop_ids=stops,
                earlier_api_signal=report["service_signal"])


def plan(build,previous):
    B["validate"](build)
    check(build["binary"]!=previous["binary"],"same executable as parent")
    return dict(schema=1,study=STUDY,build=build,prerequisite=previous,proposal=Q["proposal"](),
                files={n:sha(read(HERE/n)) for n in ("reader.py","review.py","pilot.py")},
                release=R["HOST"],checkpoint=P["C"].MODEL,fixture=S["FIXTURE_PIN"],
                command=A["COMMAND"],ac_required=True,allowed_swapouts=0,idle_min=65,gpu_max=15,
                sample_s=.75,gap_s=1.5,min_samples=2,misses=0,launch_flags=list(P["FLAGS"]),
                exact_counted_dispatches=967,command_buffers=69,zero_dispatch_buffers=29,
                service_eligible=False,original_pass=False)


def load(path,pin,previous):
    path=Path(path).absolute()
    check(path.resolve()==path and path.is_dir() and valid_hash(pin),"trial root or authority")
    data=read(path/"plan.json",pin)
    doc=parse(data)
    check(data==enc(plan(doc["build"],previous)),"unregistered panel")
    return doc


def inspect(row,job,doc,start,prev,last):
    p=doc["prerequisite"]
    anchor=[p["control_roots"],p["stop_ids"]]
    info,actual=Q["event"](row,job,doc,start,prev,last,anchor)
    same(actual,anchor,"active words or EOS")
    t=row["result"]
    # Keep the full phase endpoints and process prices for each attempted join.
    info.update(first_native_ns=t["phase"]["elapsed_ns"]["native_return"],
                parent_peak_bytes=t["phys_footprint_peak_bytes"],
                follow_peak_bytes=t["warm"]["phys_footprint_peak_bytes"],
                snapshot_resident_bytes=row["resident"],polls=len(row["trace"]["samples"]),
                two_turn_id_count=len(t["token_ids"])+len(t["warm"]["token_ids"]))
    return info


def check_failure(f,pin,i,last):
    check(set(f)==set("pin previous index phase exit peak sample_count launched elapsed_ns row_sha256".split())
          and f["pin"]==pin and f["previous"]==last and type(f["index"]) is int and
          f["index"]==i and f["phase"] in PHASES and type(f["launched"]) is bool and
          all(type(f[k]) is int and f[k]>=0 for k in ("peak","sample_count","elapsed_ns")) and
          (f["exit"] is None or type(f["exit"]) is int and -255<=f["exit"]<=255) and
          (f["row_sha256"] is None or valid_hash(f["row_sha256"])),"failure record")
    if f["launched"]:
        check(i<len(JOBS) and f["elapsed_ns"]>0,"unbound launch")
    else:
        check(not (f["elapsed_ns"] or f["peak"] or f["sample_count"]) and
              f["exit"] is None and f["row_sha256"] is None,"unbound child")


def verify(folder,pin,prior,evidence=None,partial=False):
    """Internal validator for the collector, whose digest is not yet sealed."""
    root=Path(folder).absolute()
    doc=load(root,pin,prior)
    hashes={"plan.json":pin}
    def take(name):
        raw=read(root/name)
        parsed=parse(raw)
        check(raw==enc(parsed),"noncanonical")
        hashes[name]=sha(raw)
        return parsed
    start=take("started.json")
    A["clock"](start)
    check(start["unix_ns"]>prior["complete_ns"],"trial must follow prerequisite")
    prev,last=hashes["started.json"],start["monotonic_ns"]
    records,views=[],[]
    for job in JOBS:
        name="%02d.json"%job["index"]
        if not (root/name).exists():
            break
        row=take(name)
        views.append(inspect(row,job,doc,start,prev,last))
        records.append(row)
        prev,last=hashes[name],row["end"]["monotonic_ns"]
    done=(root/"closed.json").exists()
    failure=None
    if done:
        closed=take("closed.json")
        check(len(views)==len(JOBS) and set(closed)=={"pin","previous","end"} and
              closed["previous"]==prev and closed["pin"]==pin,"short close")
        A["clock"](closed["end"],start)
        check(closed["end"]["monotonic_ns"]>last,"early close")
    else:
        check(partial,"unsealed trial")
        if (root/"failure.json").exists():
            failure=take("failure.json")
            check_failure(failure,pin,len(records),prev)
        else:
            failure=dict(index=len(records),phase="unsealed interruption")
    check({p.name for p in root.iterdir()}==set(hashes),"unexpected evidence")
    stamp=sha(enc(hashes))
    check(evidence is None or evidence==stamp,"evidence mismatch")
    result=dict(pin=pin,evidence_sha256=stamp,prerequisite=prior,complete=done,
                expected=len(JOBS),verified=len(views),failure=failure,attempts=views,
                no_gpu_overlap_claim=True,causal_gain_ns=None,original_pass=False,
                dispatch=False,release=False,fresh_credit=False)
    if done:
        verdict=Q["evaluate"](records,doc,start)
        result.update(pairs=verdict["pairs"],covered_signal=verdict["covered_signal"],
                      direct_audit_jobs=2,verified_roots=12,exact_ids=30,correct_stops=12,
                      timed_visible_misses=[sum(t["ready"]==active and t["follow_text_ns"]>=Q["TARGET"]
                                                for t in views[:4]) for active in (False,True)])
    return result,hashes


def replay(folder,pin,evidence,turn,turn_pin,turn_evidence,partial=False):
    check(valid_hash(evidence),"external evidence required")
    return verify(folder,pin,parent(turn,turn_pin,turn_evidence),evidence,partial)[0]
