"""Build a source-only serial service overlay on the exact reviewed RestoreCap parent."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
CAP = HERE.parent/"ProjectRestoreCap/stage.py"
CAP_GENERATOR = "d03fa1390829bd87c9656d8845c54a41f07b864aca4a2c3420de61d301468b5e"
CAP_STAGE = "2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8"
CAP_SOURCE = "5ef151889194d43ed328a1002b77c819ea3dd5ddb5027b8066ff25bf281e8d8a"
PINS = "489b07d907c72c9bc80f42cef344ce88d8b56fc34e35fda4b257b9392c3a0f30"
PART = "d7183b79aba1a9d69d1e20015be0b0ef83979eb1c9f2973b071aae4b7760b986"
SOURCE = "86a6a9fbf280ba74ea5ed7276a8ab6267cb728b31a0ffb9616f1cf788aa81d06"
BASE = "parent-cap"
if CAP.resolve()!=CAP or sha256(CAP.read_bytes()).hexdigest()!=CAP_GENERATOR:
    raise ValueError("wrong RestoreCap generator")
C = runpy.run_path(str(CAP))
F,S,R,BIN,BUILD,HOST = (C[k] for k in ("F","S","R","BIN","BUILD","HOST"))
require,read,tree,digest,encode = (C[k] for k in ("require","read","tree","digest","encode"))
READER = F["READER"]


def deps():
    # Share only the source identities, never the earlier 128/160-token workload.
    raw = read(HERE.parent/"ProjectPrivateService/stage.py")
    require(digest(raw)==PINS,"dependency pins changed")
    item, = (node.value for node in ast.parse(raw).body if isinstance(node,ast.Assign)
             and any(isinstance(x,ast.Name) and x.id=="DEPS" for x in node.targets))
    result = ast.literal_eval(item)
    require(type(result) is dict and len(result)==7,"missing source pins")
    return result


def dependencies(xcode):
    root = Path(xcode).resolve(strict=True)/"SourcePackages/checkouts"
    for name,value in deps().items():
        require(digest(read(root/name))==value,"changed dependency "+name)


def proof():
    require(digest(read(CAP))==CAP_GENERATOR and digest(encode(C["receipt"]()))==CAP_STAGE
            and C["SOURCE"]==CAP_SOURCE,"changed cap stage")
    helper = read(HERE/"RestoreTile.swift.in")
    require(digest(helper)==PART,"changed projection helper")
    return helper


ORIGINAL = """        let output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)"""

SELECT = """        let output: LMOutput
        let prediction: MLXArray
        if agent == 2, let tile = restoreTile {
            guard foreground, serviceChat == nil, authorization != nil, audit, !reuse, !creating,
                  limit == 256, prompt.count == 2048, rem.tokens.size == 2048,
                  spec.width == 0, shared == 0, matched == 0, mapping == nil,
                  tail.capacity == 2560, reserved == 2560 * 46080, paused == 2560 * 46080
            else { throw EngineError("Wrong foreground ticket") }
            output = try withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
                try tile.project(rem[text: .newAxis], tail.layers, model, handle) {
                    model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
                }
            }
            let row = output.logits[0, -1]
            try tile.confirm(row)
            prediction = argMax(row, axis: -1)
        } else {
            output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths) {
                model.nextTokenLogits(rem[text: .newAxis], cache: tail.layers, state: nil)
            }
            prediction = argMax(output.logits[0, -1], axis: -1)
        }"""


def overlay(base):
    require(tree(base)==CAP_SOURCE,"wrong cap parent")
    files = dict(base)
    def patch(name,old,new):
        S["patch"](files,name,old.encode(),new.encode())
    patch(READER,"import MLXLLM\n","import MLXLLM\nimport MLXNN\nimport Metal\n")
    at="    private var project: ProjectMapping?"
    patch(READER,at,at+"\n    private var restoreTile: RestoreTile?")
    patch(READER,ORIGINAL,SELECT)
    files[READER]+=b"\n"+proof()
    at="        let edit = [2,3,8,9].contains(index)"
    patch(HOST,at,'        let tile = try RestoreTile.select(env["OS_RESTORE_TILE"], n: n, index: index, origin: boot.start)\n'+at)
    at="        if loaded { try phases.mark(3) }"
    patch(HOST,at,at+"\n        if let tile { try runner.armTile(tile, scope: scope) }")
    patch(HOST,'        return ["schema":1, "size":n,','        var report: Record = ["schema":1, "size":n,')
    at=' "snapshots":snapshots]'
    patch(HOST,at,at+'\n        if let tile { report["tile"] = try tile.witness() }\n        return report')
    at='dep="$xcode/SourcePackages/checkouts"'
    checks = [f'[[ "$(shasum -a 256 "$dep/{name}" | cut -d" " -f1)" == "{value}" ]] || exit 65'
              for name,value in deps().items()]
    patch(BUILD,at,"\n".join([at,*checks]))
    return files


def render(original):
    return overlay(C["render"](original))


def receipt():
    proof()
    return dict(schema=1,parent=F["REV"],source=SOURCE,cap_stage=CAP_STAGE,
                cap_generator=CAP_GENERATOR,generator=digest(read(HERE/"stage.py")),
                loaded_cache_limit_bytes=C["LIMIT"],projection=PART,dependencies=deps())


def check(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and root.is_dir(),"private build slot required")
    prior = root/BASE
    require(digest(encode(C["check"](parent,prior)))==CAP_STAGE,"wrong parent receipt")
    files = overlay(F["inventory"](prior,True))
    require(tree(files)==SOURCE and F["inventory"](root,True)==files,"source mismatch")
    info = receipt()
    require(read(root/"stage.json")==encode(info),"receipt mismatch")
    return info


def validate_build(obj):
    return R["validate"](obj,receipt())


def build_receipt(parent,out):
    # Exact six-object, binary and before/after Release verification, with
    # only the two callbacks rebound to this layer's source and receipt.
    f = C["build_receipt"]
    return FunctionType(f.__code__,dict(f.__globals__,check=check,validate_build=validate_build))(parent,out)


def stage(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and not root.exists(),"new private slot required")
    files = render(F["inventory"](parent))
    require(tree(files)==SOURCE,"unexpected projection sources")
    root.mkdir(mode=0o700,parents=True)
    require(digest(encode(C["stage"](parent,root/BASE)))==CAP_STAGE,"wrong cap receipt")
    files["stage.json"] = encode(receipt())
    for name,raw in files.items():
        item = root/name
        item.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with item.open("xb") as dest:
            dest.write(raw)
        item.chmod(0o700 if name==BUILD else 0o600)
    return check(parent,root)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--xcode",type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-build",action="store_true")
    args=cli.parse_args()
    if args.xcode:
        dependencies(args.xcode)
    if args.out is None:
        require(not args.check and not args.check_build,"need --out")
        require(tree(render(F["inventory"](args.parent)))==SOURCE,"changed sources")
        info=receipt()
    else:
        fn=build_receipt if args.check_build else check if args.check else stage
        info=fn(args.parent,args.out)
    print(encode(info).decode(),end="")
