"""Pinned source-only overlays. No compilation, downloads or launch."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
CLI = "Apps/BaselineBench/Sources/oscilla/Command.swift"
SESSION = "Apps/BaselineBench/Sources/OscillaSessionKit/Oscilla.swift"
MLX = "scripts/first_read/backend_mlx.py"
LLAMA = "scripts/first_read/backend_llama.cpp"
INPUTS = {CLI:"9d742e17f1f636cbe17f7caf71100dda67e7297b78ed3473e5de12a9444ad5e0",
          SESSION:"2b4ae838c396c11148a3ccd0fad929b8ed07cd40fc7d7ba2199d917d0eb386ce",
          MLX:"89a24871a291f81377447e27b9dc039fd4d0a8870135a3ca4c5b4f1a26fc7d3c",
          LLAMA:"9bf94b9fe5e19f2f42a2caba51ee63c0d0a1a138888dd3db11142c282d36af01"}


def once(text,anchor,replacement):
    if text.count(anchor)!=1:
        raise ValueError("overlay anchor drift")
    return text.replace(anchor,replacement)


def swift(cli,session,helper):
    a = "                          onToken: @escaping () -> Void = {},"
    session = once(session,a,"                          clock: ((UInt32) -> Void)? = nil,\n"+a)
    a = "        let sink = TokenSink { token in"
    session = once(session,a,a+"\n            clock?(token)")
    a = "            generated.append(token)"
    session = once(session,a,a+"\n            if clock != nil { return true } // Common parent renders text.")
    cli = "import CryptoKit\n"+cli
    a = "        let session = try await Oscilla("
    cli = once(cli,a,"""        let env = ProcessInfo.processInfo.environment
        let clocked = env["OS_BACKEND_CLOCKS"] != nil || env["OS_BACKEND_EVENT_FD"] != nil
        if clocked {
            guard env["OS_CORE_QUEUE"] == "1", env["OS_LOCAL_M5_QUEUE"] == "1",
                  mode == "probe", kvBits == 4, limit == 64, !stopAtEOS,
                  independentFiles.isEmpty, follow == nil, !densePrefill, splitPrefill == .off
            else { throw Usage("Clock options") }
        }
"""+a)
    a = "            func runTurn(independent:"
    cli = once(cli,a,"""            if clocked {
                try timedProbe(session, ids, env)
                return
            }
"""+a)
    return cli+"\n"+helper,session


def mlx(text,helper):
    a = "def measure(folder, ids, count, step):"
    text = once(text,a,helper+"\n\n"+a)
    a = "        start = perf_counter_ns()"
    text = once(text,a,"""        active = "OS_BACKEND_CLOCKS" in os.environ or "OS_BACKEND_EVENT_FD" in os.environ
        clock = Clock(ids,count,step) if active else None
"""+a)
    a = "                first = last"
    text = once(text,a,a+"""
            if clock and clock.emit(len(predictions)-1,predictions[-1],last-start):
                iterator.close()
                break
        if clock and clock.mode == "natural" and predictions and predictions[-1] in STOPS:
            count = len(predictions)""")
    a = "        mx.synchronize(generation_stream)"
    text = once(text,a,a+"\n        if clock:\n            drained = perf_counter_ns()-start")
    a = "    allocated = sum("
    text = once(text,a,"""    if clock:
        clock.finish(len(predictions),drained,offset)
        return {"clock_complete": True}
"""+a)
    a = "    folder = args.model_dir.resolve(strict=True)"
    text = once(text,a,"""    if "OS_BACKEND_CLOCKS" in os.environ or "OS_BACKEND_EVENT_FD" in os.environ:
        require(args.expected is None and args.reference is None and
                os.environ.get("OS_CORE_QUEUE")==os.environ.get("OS_LOCAL_M5_QUEUE")=="1",
                "Unexpected clock arguments")
"""+a)
    a = '    result = measure(folder, ids, args.count, args.step)'
    return once(text,a,a+"""
    if result.get("clock_complete"):
        return result""")


def llama(text,helper):
    a = "    const auto before_load = Clock::now();"
    text = once(text,a,"""    if (std::getenv("OS_BACKEND_CLOCKS") || std::getenv("OS_BACKEND_EVENT_FD")) {
        for (auto key : {"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE"})
            require(std::getenv(key) && std::string(std::getenv(key))=="1", "Queue required");
        require(!warmup && count==64 && ubatch==2048 && kv=="q4_0", "Clock configuration");
    }
"""+a)
    return ("#include <cstdlib>\n#include <map>\n#include <unistd.h>\n#include <CommonCrypto/CommonDigest.h>\n"+
            once(text,"    Tokens predictions;",helper+"\n    Tokens predictions;"))


def digest(data):
    return sha256(data).hexdigest()


def template(ext,allowed):
    raw = (HERE/("Clock."+ext+".in")).read_bytes()
    table = ",".join(('{"%s",%d}' if ext=="cpp" else '"%s":%d')%(h,n) for h,n in allowed)
    return once(raw.decode(),"@INPUTS@",table),digest(raw)


def render(root):
    root = Path(root).resolve(strict=True)
    files = {}
    for name,pin in INPUTS.items():
        f = root/name
        if f.resolve()!=f or not f.is_file() or f.stat().st_size>65536:
            raise ValueError("expected ordinary harness source")
        data = f.read_bytes()
        if digest(data)!=pin:
            raise ValueError("wrong harness parent")
        files[name] = data.decode()
    r = runpy.run_path(str(HERE/"wire.py"))
    allowed = sorted({(x["prompt_sha256"],x["n"]) for x in r["inventory"]().values()})
    sources = {name:digest((HERE/name).read_bytes()) for name in ("wire.py","stage.py")}
    def helper(ext):
        name = "Clock."+ext+".in"
        text,sources[name] = template(ext,allowed)
        return text
    files[CLI],files[SESSION] = swift(files[CLI],files[SESSION],helper("swift"))
    files[MLX] = mlx(files[MLX],helper("py"))
    files[LLAMA] = llama(files[LLAMA],helper("cpp"))
    output = {name:src.encode() for name,src in files.items()}
    return output,dict(schema=1,overlay="host-clocks",archive=r["BUNDLE"],source=INPUTS,generator=sources,
                       output={k:digest(v) for k,v in output.items()})


def stage(root,out=None):
    files,manifest = render(root)
    receipt = (json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n").encode()
    if out is not None:
        slot = Path(out).absolute()
        if slot.resolve()!=slot or ".build" not in slot.parent.parts or ".." in slot.parts:
            raise ValueError("new private destination below .build required")
        slot.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,raw in {**files,"stage.json":receipt}.items():
            p = slot/name
            p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with p.open("xb") as f:
                os.fchmod(f.fileno(),0o600)
                f.write(raw)
    return digest(receipt)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    print(stage(args.source,args.out))
