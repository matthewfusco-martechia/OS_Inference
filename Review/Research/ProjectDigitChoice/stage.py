"""A single post-reduction blit, in the two frozen 32K logbook source trees."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENTS = {
    "k32":"82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637",
    "g32":"8049fe44e282cd66c3397bf4b8007dbec3a8324e3c287dd1b847bcd2ba6e9332",
}
PROMPT = "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8"
PINS = {
    "ProjectSelective/stage.py":"43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
    "ProjectChoiceMargin/stage.py":"617d15e40b55919be5a9020afb260f394c2a2e3dd8b5648ced3f23c3938cc84e",
    "ProjectChoiceMargin/Margin.swift.in":"09c455651d01e64f35af91715f391313c68ca6b0c3cfc3d9e499948ce969b16e",
}


def digest(b):
    return sha256(b).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verified(name, pin):
    p = HERE.parent/name
    check(p.resolve()==p and digest(p.read_bytes())==pin, "helper drift")
    return p


def base(profile):
    check(profile in PARENTS, "unsupported profile")
    p = "ProjectSelective/stage.py"
    sel = runpy.run_path(str(verified(p,PINS[p])))
    host,_ = sel["source"]()
    if profile=="k32":
        files,raw = sel["render"]("k32")
    else:
        files,raw = host["render"](32,HERE.parent/"ProjectG32Metal/stage.py")
    check(digest(raw)==PARENTS[profile], "original source receipt")
    original = json.loads(raw)
    check(host["hashes"](files)==original["output"] and
          original["prompts"]["32704/archive_logbook"]==PROMPT, "original sources or input")
    return files,original


def render(profile):
    files,parent = base(profile)
    name = "ProjectChoiceMargin/stage.py"
    c = runpy.run_path(str(verified(name,PINS[name])))
    pins = {**PINS,**c["E"]["PINS"],"ProjectEarlyRetrieval/stage.py":c["EARLY"]}
    paths = {k:verified(k,pin) for k,pin in pins.items()}
    order = runpy.run_path(str(paths["ProjectListOrder/stage.py"]))
    active = runpy.run_path(str(paths["ProjectActiveKV/stage.py"]))
    engine,kit,cmd,once = (c["BASE"],c["KIT"],order["COMMAND"],c["once"])
    helper = paths["ProjectActiveKV/ActiveKV.swift"].read_text()
    # Same v1 plane headers and logical order. Narrow V planes carry 8-byte
    # scale and bias rows per head instead of 4. Do not reinterpret a V32 arm.
    if profile=="g32":
        helper = once(helper,'["k32", "v32"].contains(profile)','profile == "g32"')
        helper = once(helper,'k = profile == "k32" ? 32 : 64','k = 32')
        helper = once(helper,'v = profile == "k32" ? 64 : 32','v = 32')
        helper = once(helper,"active * 48640","active * 51200")
    margin = paths["ProjectChoiceMargin/Margin.swift.in"].read_text()
    margin = once(margin,"2 * Self.strideBytes","Self.strideBytes")
    margin = once(margin,"[42,48].enumerated()","[43].enumerated()")

    def edit(k,fn):
        files[k] = fn(files[k].decode()).encode()

    abi = "uint32_t first, uint32_t limit, OscEmit"
    for key in ("Engine.cpp","include/OscillaEngine.h"):
        edit(engine+key,lambda text:once(text,abi,"OscBuffer choices, "+abi))
    edit(engine+"Backend.hpp",lambda t:once(t,"bool packed) = 0;","bool packed, OscBuffer choices) = 0;"))
    edit(engine+"Engine.cpp",lambda t:once(t,"gpu.begin(kv, capacity, first, packed);",
        """require(count == 32704 && limit == 64 && packed, "Choice scope");
        gpu.begin(kv, capacity, first, packed, choices);"""))

    def metal(text):
        projection = text[text.index("        Ref input(tokens"):text.index("        commands[s] = cb;")]
        src = once(c["metal"](text),"choices.bytes == 622592","choices.bytes == 311296")
        src = once(src,"(step == 41 || step == 47)","step == 42")
        src = once(src,"(step == 41 ? 0 : 311296)","0")
        check(projection in src and src.index("dispatch(argmax") < src.index("[cb blitCommandEncoder]") <
              src.index("[b endEncoding]") < src.index("[cb commit]"), "observer ordering")
        return src

    def reader(text):
        t = c["reader"](text,active,helper+"\n"+margin)
        return once(t,'ActiveKV(profile: "k32"','ActiveKV(profile: "'+profile+'"')

    def command(text):
        old = order["table"](parent["prompts"]).decode()
        original = order["table"]({"32704/original":PROMPT}).decode()
        t = c["cli"](once(text,old,original),active)
        return once(t,'proof["profile"] as? String == "k32"','proof["profile"] as? String == "'+profile+'"')

    edit(engine+"Metal/MetalBackend.mm",metal)
    edit(kit+"PromptReader.swift",reader)
    edit(kit+"Oscilla.swift",c["session"])
    edit(cmd,command)
    changed = {engine+k for k in ("Backend.hpp","Engine.cpp","include/OscillaEngine.h","Metal/MetalBackend.mm")}
    changed.update((cmd,kit+"Oscilla.swift",kit+"PromptReader.swift"))
    hashes = {k:digest(v) for k,v in files.items()}
    check({k for k,h in hashes.items() if h!=parent["output"][k]}==changed,"unexpected source edits")
    receipt = dict(schema=1,profile="digit-"+profile,parent_stage=PARENTS[profile],output=hashes,
        generator={**pins,"ProjectDigitChoice/stage.py":digest(Path(__file__).read_bytes())},
        prompts={"32704/original":PROMPT},kv_group_size=parent["kv_group_size"],
        row_bytes=parent["row_bytes"],kv_bits=4,forced_predictions=64,audit_format="oscilla-kv-v1",
        modes=["off","on"],prediction_index=43,step=42,vocab=151936,rule_source=c["ARGMAX"],
        scratch_bytes=311296)
    return files,(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode()


def stage(profile,out=None):
    files,raw = render(profile)
    if out is not None:
        out = out.absolute()
        check(out.resolve()==out and ".build" in out.parent.parts, "new private .build directory required")
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,b in {**files,"stage.json":raw}.items():
            path = out/name
            path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with path.open("xb") as stream:
                os.fchmod(stream.fileno(),0o700 if name=="build.sh" else 0o600)
                stream.write(b)
    return digest(raw)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=PARENTS)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(stage(args.profile,args.out))
