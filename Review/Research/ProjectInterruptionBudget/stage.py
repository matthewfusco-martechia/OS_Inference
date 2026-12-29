"""Private observation-only stage. The last checkpoint precedes the vocabulary head."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"ProjectDecodeYield/stage.py"
OLD_GENERATOR="de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb"
OLD_SOURCE="7bc7fb3e5014fdb384096451e52fdc799346087967248e0ccd38d5c97f1a837d"
if OLD.resolve()!=OLD or sha256(OLD.read_bytes()).hexdigest()!=OLD_GENERATOR:
    raise ValueError("changed split stage")
Y=runpy.run_path(str(OLD))
check,digest,inventory=(Y[k] for k in ("CHECK","digest","inventory"))
S,C=Y["SRC"],Y["CORE"]
CONTROL=S+"VetoControl.swift"
GATE=C+"BeforeCommit.hpp"
METAL=C+"Metal/MetalBackend.mm"


def generate(base):
    files=Y["generate"](base)
    check(digest(files)==OLD_SOURCE,"unknown ten-layer control")
    def change(name,old,new):
        body=files[name].decode()
        check(body.count(old)==1,"invalid anchor in "+name)
        files[name]=body.replace(old,new).encode()

    # One actual layer number from the boundary callback per completed block.
    change(S+"WarmRing.h","uint64_t ready_ns, commit_ns, completed_ns;",
           "uint64_t ready_ns, commit_ns, completed_ns;\n    uint32_t through_layer;")
    change(S+"WarmRing.h","OscYieldBlock trace[3];","OscYieldBlock trace[2];")
    change(GATE,"record.blocks >= 3 || layer != (record.blocks + 1) * 10",
           "record.blocks >= 2 || layer != (record.blocks + 1) * 20")
    change(GATE,"block.ready_ns = at;","block.through_layer = layer;\n        block.ready_ns = at;")
    change(GATE,"(split && record.blocks != 3)","(split && record.blocks != 2)")
    # Layer 40 produces xf. The separate final command reads xf and alone
    # executes the output projection, greedy choice and token feedback.
    change(METAL,"if (check && check->split && !last && (i+1)%10 == 0)",
           "if (check && check->split && (i+1 == 20 || i+1 == 40))")
    change(CONTROL,"case full, quarters","case full, postnorm")
    change(CONTROL,'["8192","32704"].contains(args[2])',
           'args[2] == "8192", env["OS_PROJECT_INTERRUPTION_BUDGET"] == "1"')
    change(CONTROL,"arm == .quarters","arm == .postnorm")
    change(CONTROL,"s.blocks <= 3","s.blocks <= 2")
    change(CONTROL,"[s.trace.0, s.trace.1, s.trace.2]","[s.trace.0, s.trace.1]")
    change(CONTROL,'["ready_ns": block.ready_ns,','["through_layer": UInt64(block.through_layer), "ready_ns": block.ready_ns,')
    # A different build mode in this scratch tree must still get the original
    # immediate sender, without the study's intentional test deadlines.
    producer=S+"InteractiveProducer.swift"
    change(producer,'        if trigger == "token" {','#if OS_PROJECT_VETO\n        if trigger == "token" {')
    change(producer,'        if let due {','#endif\n        if let due {')
    change(S+"WarmControl.swift",'Data("PROJECT_YIELD ".utf8)','Data("PROJECT_INTERRUPT ".utf8)')
    return files


def stage(base,out=None,verify=False):
    data=generate(base)
    if out is None:
        check(not verify,"missing output slot")
    else:
        out=Path(out).absolute()
        check(out.resolve()==out,"unsafe destination")
        if not verify:
            out.mkdir(mode=0o700,parents=True,exist_ok=False)
            for key,raw in data.items():
                path=out/key
                path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with path.open("xb") as f:
                    f.write(raw)
        check(inventory(out)==data,"different stage")
    return digest(data)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    print(stage(a.base,a.out,a.check))
