"""Compose the original K32 stage from pinned regular files. No Git, builds or model I/O."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from types import FunctionType


HERE = Path(__file__).resolve().parent
PINS = {
    "ProjectSelective/stage.py":"43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
    "ProjectActiveKV/stage.py":"3275f56aa4448b873abdd338f2ac11b0abfba39e74add1f5d9f1db19c06889a5",
    "ProjectActiveKV/ActiveKV.swift":"bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6",
    "ProjectListOrder/stage.py":"7e86c40670bb5095bab0576985112c3b4073053b10c70ff0ee8a9683891b2fce",
}
BASE = "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"
UNIFIED = "db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0"
MODES = ("reference","rounded","bf16")
DICT = "held_out_dictionary"  # Already scored K32-02, job 06.


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def read(p, pin=None):
    check(p.resolve()==p and p.is_file() and p.stat().st_size<4<<20,"source path")
    raw = p.read_bytes()
    check(not pin or digest(raw)==pin,"source drift")
    return raw


def bind(fn, **values):
    return FunctionType(fn.__code__, dict(fn.__globals__,**values),fn.__name__,fn.__defaults__)


for name,pin in PINS.items():
    read(HERE.parent/name,pin)
select,active,order = (runpy.run_path(str(HERE.parent/("Project"+name+"/stage.py")))
                       for name in ("Selective","ActiveKV","ListOrder"))
once = select["once"]


def original(source):
    host,metal = select["source"]()
    def stock():
        return {k:read(source/k,pin) for k,pin in host["STOCK"].items()}
    local = dict(host,render=bind(host["render"],stock=stock))
    files,receipt = bind(select["render"],source=lambda:(local,metal))("k32")
    check(digest(receipt)==BASE,"K32 source mismatch")
    return files,json.loads(receipt)


def blocks(source):
    text = read(source/"scripts/first_read/M5Unified.swift",UNIFIED).decode()
    section = text[text.index("    private enum Role"):text.index("    private struct Counts")]
    section = once(section,", _ directory: URL)",")")
    section = once(section,'guard Self.request == "on" || Self.request == "ffn",\n              ','guard ')
    start = section.index(",\n              let data = try? Data")
    return section[:start]+section[section.index(" else { return nil }",start):]


def reader(s):
    a = "final class NativeHandle {"
    s = once(s,a,a+"\n    private(set) var promptYarn: YarnRoPE?")
    a = "            guard let table = rope.innerState()"
    s = once(s,a,"            promptYarn = rope\n"+a)
    a = "final class PromptReader {"
    s = once(s,a,a+active["HEADER"]+"    private(set) var layerProof: [String: Any]?\n")
    start = s.index("        if reused == 0, let splitCount, !splitCount.layers.isEmpty")
    stop = s.index("            guard case .tokens(let tail)",start)
    s = s[:start]+"""        guard let mode = ProcessInfo.processInfo.environment["OS_LAYER_HISTORY"],
              prompt.count == 32704, total == 32703, capacity == 33792, limit == 64,
              width == 2044, freshKVAudit == nil, layerProof == nil
        else { throw ActiveKV.Failure.layout }
        let history: LayerHistory?
        if mode != "reference" {
            guard ["rounded","bf16"].contains(mode), let local = LayerHistory(model,handle)
            else { throw ActiveKV.Failure.layout }
            history = local
            rem = try local.prepare(input,promptCache,mode == "bf16")
        } else {
            history = nil
"""+s[stop:]
    a = "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {"
    s = once(s,a,"        let boundary = Int(Memory.activeMemory)\n"+a)
    before = once(active["BEFORE"],"        encoded.append(10)\n","").replace("@PROFILE@","k32")
    a = "        // Cache arrays own the borrowed pointers."
    s = once(s,a,once(before,"var encoded","let encoded")+a)
    a = "        guard ok else { throw EngineError() }\n"
    return once(s,a+"        priorChunks = nil",a+active["AFTER"]+"""
        layerProof = LayerHistory.receipt(history,mode,audit.promptSHA,boundary)
        priorChunks = nil""")


def render(source):
    source = Path(source).resolve(strict=True)
    files,base = original(source)
    cli = order["COMMAND"]
    kit = cli.split("oscilla/")[0]+"OscillaSessionKit/"
    prompt,session = kit+"PromptReader.swift",kit+"Oscilla.swift"
    template = read(HERE/"Layer.swift.in")
    overlay = once(template.decode(),"@BLOCKS@",blocks(source))
    files[prompt] = (reader(files[prompt].decode()).encode()+b"\n"+
                     read(HERE.parent/"ProjectActiveKV/ActiveKV.swift")+b"\n"+overlay.encode())
    s = files[session].decode()
    a = "    package var kvAllocatedBytes: Int"
    s = once(s,a,"""    package var freshKVAudit: [String: Any]? { reader.freshKVAudit }
    package var layerProof: [String: Any]? { reader.layerProof }
"""+a)
    a = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    files[session] = once(s,a,"""        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
"""+a).encode()
    key = "32704/"+DICT
    prompts = {key:base["prompts"][key],**{"32704/"+k:v for k,v in order["INPUTS"].items()}}
    table = order["table"]
    s = once(files[cli].decode(),table(base["prompts"]).decode(),table(prompts).decode())
    a = '        guard env["OS_CORE_QUEUE"]'
    s = once(s,a,"""        guard let mode = env["OS_LAYER_HISTORY"], ["reference","rounded","bf16"].contains(mode),
              env["OS_REQUIRE_POWER"] == "1"
        else { throw EngineError("Explicit layer history mode required") }
"""+a)
    a = "            let result = try session.generate("
    s = once(s,a,"            var callbacks = [UInt64]()\n"+a)
    s = once(s,"                last = elapsed()","""                let tick = DispatchTime.now().uptimeNanoseconds - start
                callbacks.append(tick)
                last = Double(tick) / 1e9""")
    a = '                "ttft_s": first as Any,'
    s = once(s,a,'                "callback_ns": callbacks,\n'+a)
    output = active["OUTPUT"].replace("@PROFILE@","k32")
    files[cli] = once(s,"        let output = try runTurn { ids }",output+"""        guard let mark = session.layerProof,
              mark["mode"] as? String == mode, mark["prompt_sha256"] as? String == sha256(data)
        else { throw ActiveKV.Failure.history }
        output["layer_history"] = mark""").encode()
    hashes = {k:digest(v) for k,v in files.items()}
    check({k for k in hashes if hashes[k]!=base["output"][k]}=={prompt,session,cli},"extra changes")
    receipt = dict(base,profile="layer-history",modes=MODES,prompts=prompts,output=hashes,k32_parent=BASE,
                   audit_format="oscilla-kv-v1",generator={**base["generator"],**PINS,
                   "scripts/first_read/M5Unified.swift":UNIFIED,"ProjectLayerHistory/Layer.swift.in":digest(template),
                   "ProjectLayerHistory/stage.py":digest(read(HERE/"stage.py"))})
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(source,out=None,verify=False):
    files,manifest = render(source)
    if out is not None:
        root = Path(out).absolute()
        check(root.resolve()==root and ".build" in root.parent.parts and
              Path(source).resolve() not in root.parents,"separate private destination required")
        if not verify:
            root.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,raw in {**files,"stage.json":manifest}.items():
            path = root/name
            if verify:
                check(read(path)==raw,"changed stage")
            else:
                path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with path.open("xb") as f:
                    os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                    f.write(raw)
    else:
        check(not verify,"--check requires --out")
    return digest(manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    print(stage(args.source,args.out,args.check))
