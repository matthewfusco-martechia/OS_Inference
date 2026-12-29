"""A separate natural-stop observer derived only from the frozen TimedState sources."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectTimedState/stage.py"
PREVIOUS = "7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d"
TEMPLATE = "a7fde60b0c0d2e8a591eb04becfd967137d0195865c438538838372769d26126"
SOURCE_PIN = "b9abeecfd154c9edb9be1432a26cd11cdfb0ecfe46018fe0bbc027cb85d22726"
STAGE_PIN = "056ad729363047517f10c9eca2ac9b74049f11677d0ea6d14c1ef0a93d18f87d"
NAMES = {"ref":"nsref","m5extended":"ns8","m5attnl":"ns32"}
if PARENT.resolve()!=PARENT or sha256(PARENT.read_bytes()).hexdigest()!=PREVIOUS:
    raise ValueError("changed stage parent")
T = runpy.run_path(str(PARENT))
check,digest,enc,read,hashes,once,AC,A = (T[k] for k in
    ("check","digest","enc","read","hashes","once","AC","A"))


def bind(f, **kw):
    return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)


def reader(text):
    # Generation remains identical. Inspect the 240 planes only after native completion.
    text = once(text,"predicted.count == 64","(1...64).contains(predicted.count)")
    text = once(text,"try d.hashes(tensors)","try d.hashes(tensors, sequence.count - 1)")
    a = "        let ok = withExtendedLifetime((tensors, sink))"
    return once(text,a,"""        guard let packed = cache as? [QuantizedKVCache], packed.count == 40,
              packed.allSatisfy({ $0.bits == 4 && $0.groupSize == 64 && $0.mode == .affine }),
              packed[0].offset == prompt.count
        else { throw EngineError("Expected 40 G64 layers") }
"""+a)


def session(text):
    i,j = text.index("    package func timedState("),text.index("    package var kvAllocatedBytes:")
    text = text[:i]+"""    package func runNatural(_ request: TimedRequest,
                            entry: UInt64, setup: UInt64, ready: UInt64) throws {
        guard !busy else { throw EngineError("Unexpected session state") }
        try request.natural(self, reader, entry: entry, setup: setup, ready: ready)
    }

"""+text[j:]
    a = "                          onText: @escaping (String) -> Void) throws -> (ids:"
    text = once(text,a,"                          clock: ((UInt32) -> Void)? = nil,\n"+a)
    a = "        let sink = TokenSink { token in"
    text = once(text,a,a+"\n            clock?(token)")
    a = "            generated.append(token)"
    return once(text,a,a+"\n            if clock != nil { return true }")


def instrument(text):
    text = once(text,'env["OS_TIMED_STATE"] == "1"','env["OS_NATURAL_STATE"] == "1"')
    text = once(text,"args.count == 7","args.count == 8")
    text = once(text,'args.suffix(4)) == ["--max-tokens", "64", "--kv-bits", "4"]',
                    'args.suffix(5)) == ["--max-tokens", "64", "--kv-bits", "4", "--stop-at-eos"]')
    i,j = text.index("    func report("),text.index("// Snapshot identities")
    text = text[:i]+read(HERE/"Natural.swift.in",TEMPLATE).decode()+"\n\n"+text[j:]
    text = once(text,"func hashes(_ tensors: [MLXArray])",
                     "func hashes(_ tensors: [MLXArray], _ activeRows: Int)")
    text = once(text,"try ensureState(tensors.count == 240",
                    "try ensureState((n...n+63).contains(activeRows) && tensors.count == 240")
    return once(text,"(n + 63) * row","activeRows * row")


def generate(files):
    check(digest(enc(hashes(files)))==T["SOURCE_PIN"],"parent source drift")
    cmd = T["CMD"]
    src = files[cmd].decode()
    src = once(src[:src.index("        func stream(_ text:")],"!stopAtEOS","stopAtEOS")
    src += """        try session.runNatural(request, entry: entry, setup: setup, ready: ready)
        let m = ProcessMemorySnapshot.take()
        let values: [String: Any] = ["resident": m.residentSize, "footprint": m.physFootprintPeak]
        let data = try JSONSerialization.data(withJSONObject: values, options: [.sortedKeys])
        FileHandle.standardOutput.write(data + Data([10]))
    }
}
"""
    new = {cmd:src.encode()}
    changes = {"Oscilla.swift":session,"PromptReader.swift":reader,"TimedState.swift":instrument}
    for route, label in NAMES.items():
        old = "source"+T["NAMES"][route]+"/"
        for path,raw in files.items():
            if path.startswith(old):
                name = path[len(old):]
                new["source"+label+"/"+name] = changes[name](raw.decode()).encode() if name in changes else raw
    check(len(new)==len(files),"staged count")
    return new


def prepare(root):
    old,generated,previous = T["prepare"](root)
    check(digest(previous)==T["STAGE_PIN"],"parent inventory")
    new = generate({k:v for k,v in generated.items() if k.endswith(".swift")})
    check(digest(enc(hashes(new)))==SOURCE_PIN,"natural source drift")
    pins = json.loads(previous)["files"]
    files = {k:pins[k] for k in old}
    files.update(hashes(new))
    recipes = {}
    for parent,name in NAMES.items():
        key = "build.sh" if parent=="ref" else "build"+parent+".sh"
        script = read(root/key,T["BUILD"][parent]).decode()
        recipes["build"+name+".sh"] = T["build"](parent,name,script,files)
    files.update(hashes(recipes))
    new.update(recipes)
    return old,new,enc(dict(schema=1,ac=AC,timed_stage=T["STAGE_PIN"],inputs=A["INPUTS"],
                            sources=SOURCE_PIN,template=TEMPLATE,files=files))


validate = bind(T["validate"],STAGE_PIN=STAGE_PIN,SOURCE_PIN=SOURCE_PIN,NAMES=NAMES)
inventory = bind(T["inventory"],prepare=prepare,validate=validate,STAGE_PIN=STAGE_PIN,
                 SOURCE_PIN=SOURCE_PIN,NAMES=NAMES)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("pbench",type=Path)
    p.add_argument("slot",type=Path,nargs="?")
    modes=p.add_mutually_exclusive_group()
    for name in ("check","dry","sources"):
        modes.add_argument("--"+name,action="store_true")
    a=p.parse_args()
    root=a.pbench.resolve(strict=True)
    if a.dry or a.sources:
        check(a.slot is None,"unexpected destination")
        h=digest(enc(hashes(generate(T["sources"](root)[0])))) if a.sources else digest(prepare(root)[2])
        print(h)
        check(h==(SOURCE_PIN if a.sources else STAGE_PIN),"unregistered stage")
    else:
        check(a.slot is not None,"new absolute slot required")
        result=inventory(root,a.slot,not a.check)
        print(enc(result).decode().strip() if a.check else result)
