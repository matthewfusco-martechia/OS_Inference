"""A necessary MODEL charge for AC-02. Offline only, no allocator or grants."""
import difflib
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
RESEARCH, ROOT = HERE.parent, HERE.parents[1]
SEALED = ROOT / "docs/prefill/project-cycle2/evidence/admission-8192-02/data"
REGISTRATION = "f8ecf5a035b0a6fb73a146c7c2be39daa6b72731f1f9ab980777b6f9f52aa5bd"
STAMP = "52fb78bcea0e9740fac7d252fe8a65ebf3838c8454502390346dbf1268c54746"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
AC_PLAN = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
LAUNCH = "ProjectAdaptiveLaunch/launch.py"
LAUNCH_PIN = "d640bb43ffccbe69e3dd19fd9c1a5aa7610e919ebd8fbe015186c19d758ad61c"
POLICY = "ProjectAdaptiveDispatch/Policy.cpp"
NATIVE = "ProjectAdaptiveLaunch/native.py"
POLICY_PIN = "bc92e509bf2fdfd34eed8e8651197b0ce858478ea64607d0343491f9179fc017"
NATIVE_PIN = "b8aba89f8b3012c0a87edabafeef47f815d86c95876bd311537d57e590ee3f12"
ORIGINAL = {
    POLICY:POLICY_PIN, NATIVE:NATIVE_PIN, LAUNCH:LAUNCH_PIN,
    "ProjectRestoreAdmission/check.py":"46b448bac454b400e2722491311c5ea8fffb61300187cd2e0210975f83790a0e",
    "ProjectBoundedRoute/route.py":"d196d8f3ea1e7580a0621c2de9d7a9842aa363f6cdeab5489a6a74a396eff765",
    "ProjectColdAdmission/replay.py":"209e89270c16adc78364f198015a5bbb8be22ddb35d3a1940fe7d0121462b413",
    "ProjectColdAdmission/README.md":"1cbe5f8384f8ea3b8dd96586b5f1c81018945a291ce386f5784549bd1205c558",
}
PAGE, ROW = 16384, 46080
SHARDS = ["model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"]
FLOOR = 8307916800
ANCHOR = "    return {Disposition::Compare, Cause::PairedReplay, left, right, match};\n"
ADDITION = '''    // admission-8192-02 verified both rounded mappings for the AC-02 checkpoint.
    // sameLedger has matched both arms' MODEL charges. Scratch cannot cover them.
    if (p.checkpoint != "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754" ||
        p.plan != "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440")
        return {Disposition::ExistingPolicy, Cause::NoEvidence, left, right};
    uint64_t remaining = 5354389504ULL + 2953527296ULL;
    for (size_t i = 0; i < a.bounds->count && remaining; ++i) {
        const auto& item = a.bounds->charges[i];
        if (item.kind == OSC_METRIC_MODEL)
            remaining = item.bytes >= remaining ? 0 : remaining - item.bytes;
    }
    if (remaining)
        return {Disposition::Denied, Cause::InsufficientBound, left, right};
'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    require(path.resolve()==path and path.is_file() and path.stat().st_size < 16<<20,
            "expected ordinary source or record")
    return path.read_bytes()


def module(name, pin):
    path = RESEARCH / name
    require(digest(read(path)) == pin,"changed " + name)
    return runpy.run_path(str(path))


def versions(source=None):
    """Accept only the complete old or complete new chain. Restore the old SHA before use."""
    if source is None:
        source = {k:read(RESEARCH/k).decode() for k in ORIGINAL}
    require(set(source)==set(ORIGINAL), "source inventory")
    changes = {}
    state = set()
    for name,pin in ORIGINAL.items():
        src = source[name]
        if name==POLICY:
            old, new = ANCHOR, ADDITION+ANCHOR
        else:
            parent = {NATIVE:POLICY,LAUNCH:NATIVE,
                      "ProjectRestoreAdmission/check.py":POLICY}.get(name,LAUNCH)
            old, new = ORIGINAL[parent], digest(changes[parent][1].encode())
        base = src.replace(new,old)
        require(digest(base.encode())==pin and base.count(old)==1, "unapproved source: "+name)
        changes[name] = base,base.replace(old,new)
        require(src in changes[name], "unexpected edit")
        state.add(src==base)
    require(len(state)==1,"incomplete patch")
    return changes


def proposed():
    """Text patch only. Never change any policy or dependent."""
    changes = versions()
    return "".join("".join(difflib.unified_diff(
        a.splitlines(True),b.splitlines(True),"a/Research/"+name,"b/Research/"+name))
        for name,(a,b) in changes.items())


def match(reg, ac, plan, observations):
    """Length provenance only. The warm binary and its process observations cannot transfer."""
    other = reg["registration"](plan["binary"])
    require(ac["binary_sha256"] != other["binary_sha256"]
            and dict(other,binary_sha256=ac["binary_sha256"]) == ac
            and ac["checkpoint_sha256"] == plan["checkpoint"] == CHECKPOINT
            and ac["order"][-2:] == SHARDS, "checkpoint mismatch")
    sizes = plan["additional"]["shard_bytes"]
    require(type(sizes) is list and len(sizes)==2 and
            all(type(b) is int and 10<=b<=1<<33 for b in sizes), "unsupported size")
    pages = [(b+PAGE-1)//PAGE*PAGE for b in sizes]
    require(len(observations)==3 and pages==[5354389504,2953527296]
            and sum(pages)==FLOOR, "unverified model charge")
    for row in observations:
        m = row["marker"]["metrics"]
        require(m["page_bytes"]==PAGE and m["shard_bytes"]==sizes and m["mapped_bytes"]==pages
                and row["trace"]["binary_sha256"] == plan["binary"], "changed receipt")
    return dict(shard_bytes=sizes,mapped_bytes=pages,required_model_bytes=sum(pages),
                charged_rounding_bytes=sum(pages)-sum(sizes),matched_receipts=len(observations))


def evidence():
    review = module("ProjectMemoryObservations/review.py",
                    "e6a0f121a3ca186bec5c86b4b018566eff5f90a9a8fc186d49ba860b377ff456")
    require(SEALED.resolve()==SEALED and set(p.name for p in SEALED.iterdir())==review["FILES"],
            "admission inventory")
    raw = {k:read(SEALED/k) for k in review["FILES"]}
    plan,rows = review["authenticate"](raw,REGISTRATION,STAMP)
    versions()
    launch = runpy.run_path(str(RESEARCH/LAUNCH))
    data = launch["setup"]()
    ac = data["plan"]
    require(digest(read(ROOT/"docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json"))
            == AC_PLAN and all(p["plan"]==AC_PLAN for p in data["profiles"].values()), "AC-02 plan")
    proof = match(review["REG"],ac["checkpoint"],plan,rows)
    slots = {}
    for i,name in enumerate(ac["schedule"]):
        if name.startswith("audit-"):
            continue
        t = launch["prepare"](data,i)["ticket"]
        require(t["checkpoint"]==CHECKPOINT and t["page"]==PAGE and t["reused"]==0
                and t["out"]==64 and t["cache_group"]==64 and t["cache_bits"]==4, "ticket")
        kv = t["allocated"]
        slots[str(i)] = dict(n=t["n"],arm=t["target"],allocated_kv_bytes=kv,
                            mapping_plus_cli_kv_bytes=kv+FLOOR,
                            with_protected_chat_bytes=kv+FLOOR+2560*ROW)
    require(len(slots)==16,"incomplete AC-02 panel")
    return dict(schema=1,ac_plan=AC_PLAN,checkpoint=CHECKPOINT,admission=REGISTRATION,seal=STAMP,
                **proof,slots=slots,whole_device_bound_bytes=None,dispatch_allowed=False),data


if __name__ == "__main__":
    print(json.dumps(evidence()[0],sort_keys=True,indent=2))
