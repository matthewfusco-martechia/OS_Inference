"""An isolated five-command cancellation overlay. No build or launch actions."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
GENERATOR = "79abb2ffbbbfa0b838d33a3f2e2c0e6f420441fe3f1649ac88c5a826223fa1e3"
PARENT = "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38"
path = HERE.parent / "ProjectSharedReceiver/stage.py"
if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != GENERATOR:
    raise ValueError("receiver generator drift")
R = runpy.run_path(str(path))
read, digest, encode, once, require = (R[k] for k in ("read","digest","encode","once","require"))
ORDINAL = 23


def commands():
    return [["combined", f"32704-late-{i:03d}", *cmd[2:]] for i,cmd in enumerate(R["commands"]())]


def overlay(source):
    text = once(source, R["_allowlist"](R["commands"]()), R["_allowlist"](commands()))
    for comparison in (">=", "<", "=="):
        text = once(text, f"ids.count {comparison} 4", f"ids.count {comparison} {ORDINAL}")
    return text


def compose(combined):
    files, parent = R["compose"](combined)
    hashes = R["G"]["hashes"]
    require(digest(encode(parent)) == PARENT and hashes(files) == parent["files"], "receiver stage drift")
    key = R["CONTRACT"]
    files[key] = overlay(files[key].decode()).encode()
    # The host sees output k+1 after consuming prediction k. One later
    # speculative step may drain before the reader checks cancellation.
    engine = files["Sources/OscillaEngine/Engine.cpp"]
    native = files["Sources/OscillaEngine/Metal/MetalBackend.mm"]
    require(all(s in engine for s in (b"gpu.submit(start + queued, queued)", b"queued < i + 2",
                                      b"uint32_t token = gpu.wait(i);", b"if (!emit(context, token)) break;",
                                      b"gpu.finish();")) and
            all(s in native for s in (b"p->next = (s+1) % ring;", b"Ref input(tokens, 4*s);",
                                      b"dispatch(argmax, {logits,Ref(results,4*s),PARAM(vocab),tokens,")),
            "decoder contract changed")
    return files, dict(parent, parent_stage=PARENT, parent_commands=list(range(5)), commands=commands(),
                       cancel_after=ORDINAL, files=hashes(files), helpers={
                           "ProjectSharedReceiver/stage.py":GENERATOR, "stage.py":digest(read(HERE/"stage.py"))})


def bind(fn, **values):
    return FunctionType(fn.__code__,dict(fn.__globals__, **values),fn.__name__,fn.__defaults__)


check = bind(R["check"], compose=compose)
stage = bind(R["stage"], compose=compose, check=check)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--combined",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    require(not args.check or args.out is not None, "missing output path")
    receipt = ((check if args.check else stage)(args.combined,args.out)
               if args.out else compose(args.combined)[1])
    print(digest(encode(receipt)))
