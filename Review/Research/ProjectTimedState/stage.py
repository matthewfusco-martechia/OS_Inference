"""Fresh G64 controls. Transform only the original source and copy pinned Release assets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROBE = HERE.parent/"ProjectActivationCounts/stage.py"
TEMPLATE = "954b923522d041e9b479628a37b0bd1bab5fcde05bf5eb1c4a665397a211942a"
AC = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
LONG = "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82"
LATENCY = "c7f64c51e95d3e8a07092cfe6f098f6bb2064090553b3719352160ed68a4fcff"
ORIGINAL = "66124e6a3bdb7df571d571ac6c60d9d0afc805d017c78a168af897bf2395c961"
SHORT = "9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142"
CMD = "oscilla/Command.swift"
COMMAND = "0ee4b689f7bbcac8e66f6dd6a2a64292f9228f6f68951f1d7443fa26b1e5a73f"
BUILD = {"ref":"3fd7516dc7e1b99aee5cae160c1e8399a5fd83d5158a5436f1545a9688bedaca",
         "m5extended":"6263cdae3d346321ca5d275e92360a64ea71cbc5026e0bae63fa5f9e8cb35cee",
         "m5attnl":"d562f1edcdfe348829e236f151195f0eb952a800faabee7bb1a332cc5d787b2e"}
NAMES = {"ref":"tsref","m5extended":"ts8","m5attnl":"ts32"}
SOURCE_PIN = "c41b48fca26d79f6c7469aab2a8d3511901ff6fcfc17201d9b56e975847da840"
STAGE_PIN = "4baab5ab0ec1eb368896f4e5f8e9a595b4b38161a43073310669e5f8a20a3464"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def enc(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def read(p,h):
    check(p.is_file() and p.resolve()==p,"source "+p.name)
    raw = p.read_bytes()
    check(digest(raw)==h,"changed "+p.name)
    return raw


def helper(path,pin):
    read(path,pin)
    return runpy.run_path(str(path))


A = helper(PROBE,"4c188cf475f04b65aba52b83fd174d98fc5f5a1d2bd1fd3390184340409c6045")
L = helper(HERE.parent/"ProjectCorrectLatency/latency.py",LATENCY)
once = A["once"]


def controls():
    args = L["inputs"]()
    L["analyze"](*args)
    plan,verified,observations = args[:3]
    check(verified["plan"]==AC,"wrong AC controls")
    return plan,observations


def reader(text):
    text=once(text,"final class PromptReader {","""final class PromptReader {
    private var timedDrain: TimedDrain?

    func timedDigest(_ ids: [UInt32], _ predicted: [UInt32]) throws -> (TimedDrain, String, String) {
        guard let d = timedDrain else { throw EngineError("Missing drain") }
        timedDrain = nil
        let sequence = ids + predicted
        guard predicted.count == 64, ids.count == d.n, d.pitch == capacity,
              allocatedBytes == d.allocated, cache.count == 40, kvBits == 4,
              osc_reusable(handle.value, sequence, sequence.count) == sequence.count - 1
        else { throw EngineError("Unexpected state cursor") }
        let tensors = cache.flatMap { $0.innerState() }
        let (prefix, full) = try withExtendedLifetime(tensors) { try d.hashes(tensors) }
        return (d, prefix, full)
    }
""")
    text=once(text,"        reserve(prompt.count + limit, keep: reused)","""        guard limit == 64, kvBits == 4, reused == 0, cache.isEmpty, capacity == 0,
              timedDrain == nil, c.yarn_factor == 4, c.kv_heads == 8, c.layers == 40
        else { throw EngineError("Expected one fresh G64 generation") }
        reserve(prompt.count + limit, keep: reused)""")
    return once(text,"        guard ok else { throw EngineError() }","""        let at = DispatchTime.now().uptimeNanoseconds
        guard ok else { throw EngineError() }
        timedDrain = try withExtendedLifetime(tensors) {
            try TimedDrain(at, prompt.count, capacity, buffers)
        }""")


def session(text):
    return once(text,"    package var kvAllocatedBytes:", """    package func timedState(_ request: TimedRequest, _ predicted: [UInt32], _ reused: Int,
                            entry: UInt64, setup: UInt64, ready: UInt64, start: UInt64,
                            first: Double?, visible: Double?, last: Double, returned: UInt64) throws {
        guard !busy else { throw EngineError("Unexpected state read") }
        try request.report(reader, predicted, reused, entry: entry, setup: setup, ready: ready,
                           start: start, first: first, visible: visible, last: last, returned: returned)
    }

    package var kvAllocatedBytes:""")


def command(text):
    text=once(text,"        var args = CommandLine.arguments", """        let entry = DispatchTime.now().uptimeNanoseconds
        var args = CommandLine.arguments""")
    text=once(text,"        let session = try await Oscilla", """        guard mode == "probe", limit == 64, kvBits == 4, follow == nil, !stopAtEOS else { throw Usage() }
        let request = try TimedRequest(input)
        let setup = DispatchTime.now().uptimeNanoseconds
        let session = try await Oscilla""")
    text=once(text,"        func stream(_ text:", """        let ready = DispatchTime.now().uptimeNanoseconds
        func stream(_ text:""")
    text=once(text,"""            let data = try Data(contentsOf: URL(fileURLWithPath: input))
            let ids = try JSONDecoder().decode([UInt32].self, from: data)""",
              "            let ids = request.ids")
    return once(text,"                let memory = ProcessMemorySnapshot.take()", """                let returned = DispatchTime.now().uptimeNanoseconds
                let memory = ProcessMemorySnapshot.take()
                try session.timedState(request, result.ids, result.reused, entry: entry, setup: setup,
                                       ready: ready, start: start, first: first, visible: visible,
                                       last: last, returned: returned)""")


def profile(variant,plan,entries):
    docs,mode = {},None
    for n in ("8192","32704"):
        for arm in ("original","current"):
            v = plan["variants"][n][arm]
            if v["build"]!=variant:
                continue
            check(mode is None or mode==v["settings"],"route")
            mode = v["settings"]
            for doc in ("dictionary","logbook"):
                docs[entries[f"{doc}-{arm}-{n}-1"]["row"]["prompt_sha256"]] = int(n)
    check(len(docs)==(4 if variant=="ref" else 2),"scope")
    def swift(table):
        return "["+json.dumps(table,sort_keys=True)[1:-1]+"]" if table else "[:]"
    text = read(HERE/"TimedState.swift.in",TEMPLATE).decode()
    for k,v in (("@ROUTE@",variant),("@PROMPTS@",swift(docs)),("@SETTINGS@",swift(mode))):
        text=once(text,k,v)
    return text.encode()


def sources(root):
    plan,entries = controls()
    prior=json.loads(read(ROOT/"docs/prefill/metal-core/holdout/plan.json",LONG))
    long={Path(k).name:v for k,v in prior["hashes"].items() if k.startswith("sourcem5attnl/")}
    check(len(long)==15,"long source set")
    short={k:long[k] for k in ("M5Packed.swift","M5PackedSource.swift","Oscilla.swift")}
    short["PromptReader.swift"]=SHORT
    base={"Oscilla.swift":long["Oscilla.swift"],"PromptReader.swift":ORIGINAL}
    create={CMD:command(read(root/CMD,COMMAND).decode()).encode()}
    scripts={}
    for parent,pins in (("ref",base),("m5extended",short),("m5attnl",long)):
        name=NAMES[parent]
        folder="OscillaSessionKit" if parent=="ref" else "source"+parent
        script="build.sh" if parent=="ref" else "build"+parent+".sh"
        scripts[name]=read(root/script,BUILD[parent]).decode()
        check(set(pins)=={p.name for p in (root/folder).glob("*.swift")},"source inventory")
        for k,h in pins.items():
            raw=read(root/folder/k,h)
            if k=="Oscilla.swift":
                raw=session(raw.decode()).encode()
            if k=="PromptReader.swift":
                raw=reader(raw.decode()).encode()
            create["source"+name+"/"+k]=raw
        create["source"+name+"/TimedState.swift"]=profile(parent,plan,entries)
    return create,scripts


def hashes(files):
    return {k:digest(v) for k,v in files.items()}


def build(parent,name,script,pins):
    lines=script.splitlines()[-4:-1]
    check(lines[0].startswith("opts=(-O") and all(k.startswith("swiftc ") for k in lines[1:]),"recipe")
    opts=once(lines[0],"opts=(",'opts=(-module-cache-path "$bin/modules" ')
    def names(prefix,suffix):
        return " ".join(sorted(k for k in pins if k.startswith(prefix) and k.endswith(suffix)))
    old="OscillaSessionKit" if parent=="ref" else "source"+parent
    swift=once(lines[1],old+"/*.swift",names("source"+name+"/",".swift"))
    link=once(lines[2],"lib/*.o",names("lib/",".o"))
    checks="\n".join(v+"  "+k for k,v in sorted(pins.items()))
    return ('''#!/bin/bash
set -euo pipefail
test "$#" = 0
test "$OS_CORE_QUEUE" = 1
test "$OS_LOCAL_M5_QUEUE" = 1
cd "$(dirname "$0")"
shasum -a 256 -c - >/dev/null <<'INPUTS'
'''+checks+'''
INPUTS
bin='''+name+'''
mkdir "$bin"
mkdir "$bin/modules"
cp -R resources/*.bundle "$bin/"
'''+"\n".join([opts,swift,link])+"\n").encode()


def prepare(root):
    create,scripts=sources(root)
    check(digest(enc(hashes(create)))==SOURCE_PIN,"generated source drift")
    paths,pins=A["parents"](root)
    old={k:v for k,v in paths.items() if k.startswith(("lib/","headers/","resources/"))}
    files={k:pins[k] for k in old}
    files.update(hashes(create))
    recipes={"build"+name+".sh":build(parent,name,scripts[name],files)
             for parent,name in NAMES.items()}
    files.update(hashes(recipes))
    create.update(recipes)
    raw=enc(dict(schema=1,ac=AC,inputs=A["INPUTS"],sources=SOURCE_PIN,template=TEMPLATE,
                 parents=BUILD,files=files))
    return old,create,raw


def inventory(root,slot,write=False):
    root=root.resolve(strict=True)
    check(slot.is_absolute() and slot.resolve()==slot and root not in slot.parents and
          slot!=root and slot.parent.is_dir(),"new absolute private slot outside pbench")
    old,new,manifest=prepare(root)
    check(digest(manifest)==STAGE_PIN,"stage pin")
    pins=json.loads(manifest)["files"]
    if write:
        slot.mkdir(mode=0o700)
        for k,h in pins.items():
            dest=slot/k
            dest.parent.mkdir(exist_ok=True,mode=0o700,parents=True)
            with dest.open("xb") as f:
                f.write(read(old[k],h) if k in old else new[k])
        with (slot/"manifest.json").open("xb") as f:
            f.write(manifest)
        return STAGE_PIN
    check(read(slot/"manifest.json",STAGE_PIN)==manifest,"manifest")
    live={}
    for part in slot.iterdir():
        if part.name!="manifest.json" and part.name not in NAMES.values():
            for f in (A["tree"](part) if part.is_dir() else [part]):
                live[str(f.relative_to(slot))]=digest(A["read"](f))
    check(live==pins,"different staged inventory")
    bundles={k[10:]:h for k,h in pins.items() if k.startswith("resources/")}
    binaries={}
    for key,bin in NAMES.items():
        loc=slot/bin
        check(loc.resolve()==loc and os.access(loc/"oscilla",os.X_OK),"unavailable probe")
        actual={str(p.relative_to(loc)):digest(A["read"](p)) for b in loc.glob("*.bundle") for p in A["tree"](b)}
        check(actual==bundles,"runtime resources")
        binaries[key]=digest(A["read"](loc/"oscilla"))
    return validate(dict(schema=1,stage=STAGE_PIN,inputs=A["INPUTS"],sources=SOURCE_PIN,binaries=binaries))


def validate(build):
    check(type(build) is dict and set(build)=={"schema","stage","inputs","sources","binaries"}
          and type(build["schema"]) is int and build["schema"]==1 and build["inputs"]==A["INPUTS"]
          and build["sources"]==SOURCE_PIN and build["stage"]==STAGE_PIN,"wrong build")
    pins=build["binaries"]
    old={v["binary"] for vs in controls()[0]["variants"].values() for v in vs.values()}
    check(set(pins)==set(NAMES) and len(set(pins.values()))==3 and
          all(type(h) is str and len(h)==64 and set(h)<=set("0123456789abcdef") and
              h!="0"*64 and h not in old for h in pins.values()),"unregistered binary")
    return build


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("pbench",type=Path)
    p.add_argument("slot",type=Path,nargs="?")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--check",action="store_true")
    g.add_argument("--sources",action="store_true")
    g.add_argument("--dry",action="store_true")
    a=p.parse_args()
    root=a.pbench.resolve(strict=True)
    if a.sources or a.dry:
        check(a.slot is None,"unexpected destination")
        print(digest(enc(hashes(sources(root)[0]))) if a.sources else digest(prepare(root)[2]))
    else:
        check(a.slot is not None,"supply absolute slot")
        result=inventory(root,a.slot,not a.check)
        print(enc(result).decode().strip() if a.check else result)
