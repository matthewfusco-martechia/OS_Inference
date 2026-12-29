"""Create only isolated copies of the three already-audited G64 readers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"ProjectTimedState"
PREVIOUS = "7f72be7e93be1342cca19ce8b46b56bd56ff4d138fed9a1cf7e7443ce6f8cc4d"
TEMPLATE = "05957a3d19a218ca167af521888c4fab73bbe40e45fab7980d06a444bb339b27"
SOURCE_PIN = "bcc198534f689884f6be4a6fb5bd1cc58118eeea243701b2ec9a5e42216dbaed"
STAGE_PIN = "9506292961cfa33309902b34cd8a159d15817a0446f6c16a08f31978b11c28c6"
if (PARENT/"stage.py").resolve()!=PARENT/"stage.py" or sha256((PARENT/"stage.py").read_bytes()).hexdigest()!=PREVIOUS:
    raise ValueError("Unregistered source parent")
T = runpy.run_path(str(PARENT/"stage.py"))
check,digest,enc,read,hashes,once,NAMES,AC,A = (T[k] for k in
    ("check","digest","enc","read","hashes","once","NAMES","AC","A"))
HOOK = "try LaunchFootprint.shared."


def bind(f, **kw):
    return FunctionType(f.__code__,dict(f.__globals__,**kw),f.__name__,f.__defaults__,f.__closure__)


def insert(src, anchor, call, after=False):
    pos = src.index(anchor)
    indent = src[src.rfind("\n",0,pos)+1:pos]
    check(not indent.strip(),"hook must be a statement")
    extra = indent+HOOK+call
    if after:
        return once(src,anchor,anchor+"\n"+extra)
    return once(src,anchor,HOOK+call+"\n"+indent+anchor)


def transform(name, raw):
    text = raw.decode()
    check("LaunchFootprint" not in text,"already instrumented")
    if name=="Command.swift":
        text = once(text,"do { try await run() }","do {\n            try await run()\n            "+HOOK+"finish()\n        }")
        text = insert(text,"let entry = DispatchTime.now().uptimeNanoseconds","begin(entry)",True)
        text = insert(text,"let setup = DispatchTime.now().uptimeNanoseconds",'point("setup")')
        text = insert(text,'FileHandle.standardOutput.write(json)\n            stream("\\n")','point("serialized")',True)
    elif name=="Oscilla.swift":
        text = insert(text,"reader = try await PromptReader(directory: directory, kvBits: kvBits)",'point("tokenizer")')
        text = insert(text,"reader = try await PromptReader(directory: directory, kvBits: kvBits)",
                      'sample("ready", mapped: reader.handle, capacity: reader.allocatedBytes, used: 0)',True)
        text = insert(text,"try request.report(reader, predicted, reused, entry: entry, setup: setup, ready: ready,\n"
                      "                           start: start, first: first, visible: visible, last: last, returned: returned)",
                      'sample("audited", mapped: reader.handle, capacity: reader.allocatedBytes, used: request.ids.count + predicted.count - 1)',True)
    elif name=="PromptReader.swift":
        for anchor,call,after in (
            ("let native = try NativeHandle(directory)",'sample("opened", mapped: native)',True),
            ("var views: [String: MLXArray] = [:]",'point("wrapped")',False),
            ("Memory.clearCache()",'point("loaded")',False),
            ("reserve(prompt.count + limit, keep: reused)",'sample("reserved", capacity: allocatedBytes, used: reused)',True),
            ("let output = withPreparedCache(",'sample("prepared", capacity: allocatedBytes, used: prompt.count - rem.tokens.size)',False),
            ("let ok = withExtendedLifetime((tensors, sink))", 'sample("prefilled", mapped: handle, capacity: allocatedBytes, used: prompt.count, kv: buffers)',False),
            ("success = true",'sample("drained", mapped: handle, capacity: allocatedBytes, used: prompt.count + limit - 1)',False),
        ):
            text = insert(text,anchor,call,after)
    else:
        raise ValueError("unexpected hook file")
    # Remove only added statements and recover the entire previous host byte for byte.
    before = "".join(line for line in text.splitlines(keepends=True) if HOOK not in line)
    if name=="Command.swift":
        before = once(before,"do {\n            try await run()\n        }","do { try await run() }")
    check(before.encode()==raw,"non-additive overlay")
    return text.encode()


def extend(old):
    check(digest(enc(hashes(old)))==T["SOURCE_PIN"],"parent source inventory")
    result = dict(old)
    for path,raw in old.items():
        name = Path(path).name
        if name in ("Command.swift","Oscilla.swift","PromptReader.swift"):
            result[path] = transform(name,raw)
    for label in NAMES.values():
        result["source"+label+"/LaunchFootprint.swift"] = read(HERE/"Footprint.swift.in",TEMPLATE)
    return result


def sources(root):
    originals,scripts = T["sources"](root)
    return extend(originals),scripts


def prepare(root):
    old,generated,manifest = T["prepare"](root)
    check(digest(manifest)==T["STAGE_PIN"],"unregistered parent inventory")
    previous = json.loads(manifest)["files"]
    new = extend({k:v for k,v in generated.items() if k.endswith(".swift")})
    check(digest(enc(hashes(new)))==SOURCE_PIN,"instrumented sources")
    files = {k:previous[k] for k in old}
    files.update(hashes(new))
    recipes = {}
    for parent,name in NAMES.items():
        key = "build"+name+".sh"
        # Preserve the existing flags and the exact set of linked objects.
        recipe = generated[key].decode()
        section = recipe.index("<<'INPUTS'\n")+len("<<'INPUTS'\n")
        end = recipe.index("\nINPUTS\n",section)
        recipe = recipe[:section]+"\n".join(v+"  "+k for k,v in sorted(files.items()))+recipe[end:]
        marker = "source"+name+"/Oscilla.swift"
        recipes[key] = once(recipe," "+marker+" "," source"+name+"/LaunchFootprint.swift "+marker+" ").encode()
    files.update(hashes(recipes))
    new.update(recipes)
    raw = enc(dict(schema=1,ac=AC,timed_stage=T["STAGE_PIN"],inputs=A["INPUTS"],
                   sources=SOURCE_PIN,template=TEMPLATE,files=files))
    return old,new,raw


validate = bind(T["validate"],STAGE_PIN=STAGE_PIN,SOURCE_PIN=SOURCE_PIN)
inventory = bind(T["inventory"],prepare=prepare,validate=validate,STAGE_PIN=STAGE_PIN,SOURCE_PIN=SOURCE_PIN)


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
        result = digest(enc(hashes(sources(root)[0]))) if a.sources else digest(prepare(root)[2])
        check(result==(SOURCE_PIN if a.sources else STAGE_PIN),"source or stage drift")
        print(result)
    else:
        check(a.slot is not None,"new absolute slot required")
        value = inventory(root,a.slot,not a.check)
        print(enc(value).decode().strip() if a.check else value)
