"""Additional job-06 checks. The caller authenticates both runs and retains the full parent replay."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PIN = "dd3ff30752c55c6cfa1bd6b0347f5146a3a009fb99eb4805762fa5fd9a4cb8c6"
SEAL = "84cb8cb93d7a6d824d5d987d26e605300ab581534a7db8eef88ff9c68b602d72"
SOURCE = HERE.parent/"ProjectRestoreCapCheck/study.py"
if SOURCE.resolve()!=SOURCE or sha256(SOURCE.read_bytes()).hexdigest()!="416394dd87d8f354a4ef5400070afdf88da7bd3aec0bb6ffd43a52638a1686d7":
    raise ValueError("changed cap verifier")
CAP = runpy.run_path(str(SOURCE))
C,V,encode = (CAP[k] for k in ("C","V","encode"))
estimate = CAP["A"]["api"]["estimate"]
ARMS = {"full":2048, "tail64":64}
HARD = 12<<30


def require(ok, why):
    if not ok:
        raise ValueError(why)


def clock(x):
    return type(x) is int and 0<x<1<<63


def service(row):
    """The stock-restore service contract, independent of the row's arm."""
    calls,disk,roles,boundary = C["expected"](32704,6)
    require(type(row) is dict and set(row)==set(
        "schema size run action plan fit entry_offset_ns done_ns peak_mlx_bytes disk boundary admissions turns snapshots".split()),
        "service fields")
    expected = dict(schema=1,size=32704,run="32704-service-06",action="stock",fit=False,
                    admissions=calls,disk=disk,boundary=boundary)
    require(encode({k:row[k] for k in expected})==encode(expected) and C["sha"](row["plan"]),
            "wrong service or admission")
    require(clock(row["entry_offset_ns"]) and clock(row["done_ns"]) and
            clock(row["peak_mlx_bytes"]) and row["peak_mlx_bytes"]<HARD,"service clocks or peak")
    turns = row["turns"]
    require(type(turns) is list and len(turns)==3,"expected 3 turns")
    active = {}
    snapshots = [{}]
    private,allocated = 0,calls[1]["held_prefix_bytes"]
    for t,role in zip(turns,roles):
        chat = role=="chat"
        n,limit,reused = (2048,256,0) if chat else (32704,64,30660)
        slot = C["SLOTS"][role]
        require(type(t) is dict and set(t)==set(
            "role slot length limit prompt_sha256 ids status start_ns first_ns last_ns end_ns usage".split()),
            "turn fields")
        fixed = dict(role=role,slot=slot,length=n,limit=limit,status="served")
        require(encode({k:t[k] for k in fixed})==encode(fixed) and C["sha"](t["prompt_sha256"]) and
                type(t["ids"]) is list and len(t["ids"])==limit and
                all(type(x) is int and 0<=x<151936 for x in t["ids"]),"turn identity or predictions")
        start,first,last,end = (t[k+"_ns"] for k in ("start","first","last","end"))
        require(all(clock(x) for x in (start,first,last,end)) and
                start<first<last<end<row["done_ns"],"turn clocks")
        u=t["usage"]
        require(type(u) is dict and C["sha"](u.get("cache_sha256")) and
                u["cache_sha256"] not in active.values(),"cache witness")
        active[str(slot)]=u["cache_sha256"]
        live=(n+limit-1-reused)*46080
        private+=live
        allocated+=C["pitch"](n+limit-reused)
        target=dict(cache_sha256=active[str(slot)],active_tokens=n+limit-1,reused=reused,
                    shared_tokens=30660,prefix_used=reused,private_bytes=private,
                    current_private_bytes=live,allocated_bytes=allocated)
        require(encode(u)==encode(target),"cache use")
        if not chat:
            snapshots.append(active.copy())
    ticket,a,b=turns
    require(encode(snapshots)==encode(row["snapshots"]) and
            a["start_ns"]<ticket["start_ns"]<ticket["end_ns"]<a["first_ns"] and
            a["end_ns"]<b["start_ns"],"service order or active snapshots")
    return ticket


def validate(mark,arm,chat):
    require(type(arm) is str and arm in ARMS and type(mark) is dict,"activation")
    rows=ARMS[arm]
    values=dict(arm=arm,slot=2,input_rows=2048,head_rows=rows,offset=2048-rows,
                vocab=151936,bf16_words=151936)
    require(set(mark)==set(values)|{"sha256","check_start_ns","check_end_ns"} and
            encode({k:mark[k] for k in values})==encode(values) and C["sha"](mark["sha256"]),
            "wrong vocabulary proof")
    start,end=mark["check_start_ns"],mark["check_end_ns"]
    require(clock(start) and clock(end) and chat["start_ns"]<start<end<chat["first_ns"],
            "word check must precede first callback in the ticket interval")


def strip_marks(row,n=32704,i=6,arm="full"):
    """Return a validated copy for the unmodified RestoreCap service verifier."""
    require(type(n) is type(i) is int and (n,i)==(32704,6) and type(row) is dict,"scope")
    clean=deepcopy(row)
    mark=clean.pop("tile",None)
    validate(mark,arm,service(clean))
    return clean


def analyze(rec,reference):
    """Supplement, never replace, the authenticated service and phase replays."""
    parent=reference["row"]
    service(parent)
    require(parent["plan"]==PIN,"wrong parent")
    mark=rec["row"].get("tile")
    require(type(mark) is dict,"missing witness")
    clean=strip_marks(rec["row"],arm=mark.get("arm"))
    require(clean["plan"]!=PIN and CAP["fingerprints"](clean)==CAP["fingerprints"](parent),
            "parent identity, predictions, or active state")
    for item in (reference,dict(rec,row=clean)):
        require(clock(item["elapsed_ns"]) and clock(item["trace"]["sampled_peak_bytes"]) and
                item["trace"]["sampled_peak_bytes"]<HARD,"process envelope")
        V["complete"](32704,6,item,estimate)
    chat=clean["turns"][0]
    start=chat["start_ns"]
    return dict(mark,check_ns=mark["check_end_ns"]-mark["check_start_ns"],
                chat_first_ns=chat["first_ns"]-start,chat_last_ns=chat["last_ns"]-start,
                chat_ns=chat["end_ns"]-start,done_ns=clean["done_ns"],elapsed_ns=rec["elapsed_ns"],
                peak_mlx_bytes=clean["peak_mlx_bytes"],sampled_peak_bytes=rec["trace"]["sampled_peak_bytes"],
                matched_parent=True,promotion=False)


def consensus(rows):
    """Given all analyzed rows in the registered schedule, require one row digest across both arms."""
    require(type(rows) is list and rows and
            all(type(r) is dict and r.get("matched_parent") is True and r.get("promotion") is False
                and C["sha"](r.get("sha256")) for r in rows),"missing checks")
    require({r.get("arm") for r in rows}==set(ARMS) and len({r["sha256"] for r in rows})==1,
            "missing arm or changed BF16 words")
    return rows[0]["sha256"]
