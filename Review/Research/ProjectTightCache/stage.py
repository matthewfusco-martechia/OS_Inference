"""Isolated two-mode G64 builds. Only a validated, fresh TimedRequest arms the variant."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectTimedState"
PREVIOUS = "7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d"
TEMPLATE = "bd956c52309d564e471af8c7bfc6499c09b2965c618d66aa3eeb1ae264e23038"
NAMES = {"m5extended":"tc8","m5attnl":"tc32"}
SOURCE_PIN = "d840cc016436b8bb74eaf19c39f704d25b9095d5483fce9fc35694a904619f4f"
STAGE_PIN = "9c03754e973c720691d949a637a4daf40a357645471419d66c5d132b9d0476c2"
path = PARENT/"stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=PREVIOUS:
    raise ValueError("Unexpected stage parent")
T = runpy.run_path(str(path))
check,digest,enc,read,hashes,once,AC,A = (T[k] for k in
    ("check","digest","enc","read","hashes","once","AC","A"))


def bind(f, **kw):
    return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)


def reader(text):
    text = once(text,"    private var timedDrain:", "    let tightCache = TightCache()\n    private var timedDrain:")
    text = once(text,"private func reserve(_ total: Int, keep: Int)",
                "private func reserve(_ total: Int, keep: Int, tight: Bool = false)")
    stock = "            capacity = ((min(Int(c.context), total + 1024) + step - 1) / step) * step"
    text = once(text,stock,"""            if tight {
                capacity = ((total + step - 1) / step) * step
            } else {
    """+stock+"""
            }""")
    text = once(text,"        reserve(prompt.count + limit, keep: reused)","""        let tight = tightCache.claim(prompt, limit, kvBits, c, reused, capacity, cache.isEmpty)
        reserve(prompt.count + limit, keep: reused, tight: tight)""")
    anchor = "        let ok = withExtendedLifetime((tensors, sink))"
    text = once(text,anchor,"""        guard let packed = cache as? [QuantizedKVCache], packed.count == 40,
              packed.allSatisfy({ $0.bits == 4 && $0.groupSize == 64 && $0.mode == .affine })
        else { throw EngineError("Expected 40 G64 layers") }
        try tightCache.inspect(buffers, packed[0].offset, capacity)
"""+anchor)
    text = once(text,"try TimedDrain(at, prompt.count, capacity, buffers)",
                "try TimedDrain(at, prompt.count, capacity, buffers, tight)")
    text = once(text,"        let sequence = ids + predicted","""        let sequence = ids + predicted
        tightCache.cursor = osc_reusable(handle.value, sequence, sequence.count)""")
    return once(text,"osc_reusable(handle.value, sequence, sequence.count) == sequence.count - 1",
                "tightCache.cursor == sequence.count - 1")


def observer(text):
    text = once(text,"    private let route =", "    let route =")
    text = once(text,"_ buffers: [OscBuffer]) throws {","_ buffers: [OscBuffer], _ tight: Bool) throws {")
    text = once(text,"n == 8192 && pitch == 9728 || n == 32704 && pitch == 33792",
                "n == 8192 && pitch == (tight ? 8704 : 9728) || n == 32704 && pitch == (tight ? 32768 : 33792)")
    anchor = '            "key_group": 64,'
    return once(text,anchor,"""            "tight_request": reader.tightCache.request, "tight_decision": reader.tightCache.decision,
            "page_bytes": reader.tightCache.page, "aligned_planes": reader.tightCache.planes,
            "prompt_offset": reader.tightCache.promptOffset, "active_offset": reader.tightCache.cursor,
"""+anchor)


def generate(files):
    check(digest(enc(hashes(files)))==T["SOURCE_PIN"],"changed TimedState overlay")
    cmd = T["CMD"]
    anchor = "        let ready = DispatchTime.now().uptimeNanoseconds"
    new = {cmd:once(files[cmd].decode(),anchor,"        try session.armTightCache(request)\n"+anchor).encode()}
    for route,label in NAMES.items():
        old = "source"+T["NAMES"][route]+"/"
        dest = "source"+label+"/"
        new[dest+"TightCache.swift"] = read(HERE/"TightCache.swift.in",TEMPLATE)
        for path,raw in files.items():
            if not path.startswith(old):
                continue
            name = path[len(old):]
            if name=="Oscilla.swift":
                raw = once(raw.decode(),"    package func timedState(","""    package func armTightCache(_ request: TimedRequest) throws {
        try reader.tightCache.arm(request)
    }

    package func timedState(""").encode()
            if name=="PromptReader.swift":
                raw = reader(raw.decode()).encode()
            if name=="TimedState.swift":
                raw = observer(raw.decode()).encode()
            new[dest+name] = raw
    return new


def sources(root):
    return generate(T["sources"](root)[0])


def prepare(root):
    copied,old,manifest = T["prepare"](root)
    check(digest(manifest)==T["STAGE_PIN"],"parent inventory")
    files = generate({k:b for k,b in old.items() if k.endswith(".swift")})
    check(digest(enc(hashes(files)))==SOURCE_PIN,"source pin")
    pins = {k:v for k,v in json.loads(manifest)["files"].items() if k in copied}
    pins.update(hashes(files))
    recipes = {}
    for route,name in NAMES.items():
        recipe = read(root/("build"+route+".sh"),T["BUILD"][route]).decode()
        recipes["build"+name+".sh"] = T["build"](route,name,recipe,pins)
    files.update(recipes)
    pins.update(hashes(recipes))
    return copied,files,enc(dict(schema=1,ac=AC,parent=T["STAGE_PIN"],sources=SOURCE_PIN,
                                 inputs=A["INPUTS"],template=TEMPLATE,files=pins))


def validate(build):
    check(type(build) is dict and type(build.get("binaries")) is dict,"build")
    binaries = build["binaries"]
    old = {v["binary"] for vs in T["controls"]()[0]["variants"].values() for v in vs.values()}
    check(enc(build)==enc(dict(schema=1,stage=STAGE_PIN,sources=SOURCE_PIN,inputs=A["INPUTS"],binaries=binaries))
          and set(binaries)==set(NAMES) and all(type(x) is str and len(x)==64 and x!="0"*64 and
              set(x)<=set("0123456789abcdef") and x not in old for x in binaries.values())
          and len(set(binaries.values()))==2,"invalid tight-cache build")
    return build


inventory = bind(T["inventory"],NAMES=NAMES,prepare=prepare,validate=validate,
                 STAGE_PIN=STAGE_PIN,SOURCE_PIN=SOURCE_PIN)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pbench",type=Path)
    parser.add_argument("slot",type=Path,nargs="?")
    group = parser.add_mutually_exclusive_group()
    for key in ("check","dry","sources"):
        group.add_argument("--"+key,action="store_true")
    a = parser.parse_args()
    root = a.pbench.resolve(strict=True)
    if a.sources or a.dry:
        check(a.slot is None,"unexpected destination")
        result = digest(enc(hashes(sources(root)))) if a.sources else digest(prepare(root)[2])
        check(result==(SOURCE_PIN if a.sources else STAGE_PIN),"stage drift")
        print(result)
    else:
        check(a.slot is not None,"supply an absolute slot")
        result = inventory(root,a.slot,not a.check)
        print(enc(result).decode().strip() if a.check else result)
