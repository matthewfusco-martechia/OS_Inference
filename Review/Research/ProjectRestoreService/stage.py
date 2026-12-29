"""Generate only the isolated serial RestoreService host. No native execution."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
FIT = HERE.parent/"ProjectRestoreFit/stage.py"
PIN = "79a9ac6693f2ddf7dbce61f44093211b32c9ebc39320e9643341dcaa2f5276ca"
PARENT = "9f82f55a507137f002ad188cb8d3ae5be4d1bc362d9e93bdc2721270e622de76"
PART = "1ae155c640fa404acb1c7344059e74fc478ef115dff918884e1b3ebe12d7136c"
SOURCE = "d395401995658e911359b2f54150c6bc26dbe5c7bf7aeeb3172a5196648d8d73"
BIN = Path(".build/project/service")
if FIT.resolve()!=FIT or sha256(FIT.read_bytes()).hexdigest()!=PIN:
    raise ValueError("different fit generator")
F = runpy.run_path(str(FIT))
require, read, encode, digest, tree, R = (F[k] for k in ("require","read","encode","digest","tree","R"))
BUILD, HELPER, HOST, READER = (F[k] for k in ("BUILD","HELPER","HOST","READER"))


def patch(files, name, old, new):
    require(files[name].count(old)==1, "ambiguous source "+name)
    files[name] = files[name].replace(old,new)


def render(original):
    files = F["compose"](original)
    require(digest(encode(F["receipt"](files)))==PARENT, "wrong fit parent")
    patch(files,BUILD,b'"$2" == fit',b'"$2" == service')
    patch(files,HELPER,b'.build/project/fit',b'.build/project/service')
    # Record actual planner calls. No callback and no extra admission call.
    patch(files,READER,b'    private var project: ProjectMapping?',b'''    private(set) var serviceAdmissions = [(OscProjectBudgetInput, OscProjectBudget, Bool)]()
    private var project: ProjectMapping?''')
    patch(files,READER,b'        guard osc_project_budget(&input, &budget) else {',
          b'''        let accepted = osc_project_budget(&input, &budget)
        serviceAdmissions.append((input, budget, accepted))
        guard accepted else {''')
    host = files[HOST]
    # Keep the original input metadata, ephemeral stdin key and record writer.
    files[HOST] = (b"import OscillaEngine\nimport Darwin\n" +
                   host[:host.index(b"private final class Events")] +
                   host[host.index(b"private typealias Record"):host.index(b"@main private struct")]+
                   read(HERE/"Service.swift.in"))
    return files


def receipt():
    require(digest(read(HERE/"Service.swift.in"))==PART,"changed host")
    return dict(schema=1,parent=F["REV"],fit_stage=PARENT,source=SOURCE,
                generator=digest(read(HERE/"stage.py")),host=PART)


def check(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and root.is_dir(),"private build slot required")
    files = render(F["inventory"](parent))
    require(tree(files)==SOURCE and F["inventory"](root,True)==files,"source mismatch")
    info = receipt()
    require(read(root/"stage.json")==encode(info),"receipt mismatch")
    return info


def validate_build(obj):
    return R["validate"](obj,receipt())


def build_receipt(parent,out):
    check(parent,out)
    root = Path(out).absolute()
    raw = read(root/"build-inputs.json")
    obj = validate_build(json.loads(raw))
    require(raw==encode(obj),"noncanonical build")
    slot = root/BIN
    require(slot.resolve()==slot and {p.name for p in slot.glob("*.o")}==set(R["OBJECTS"]),"wrong objects")
    values = dict(obj["objects"],**{"project-probe":obj["binary"]})
    for name,expected in values.items():
        path = slot/name
        require(not path.is_symlink() and R["file_hash"](path)==expected,"changed output")
    require(read(slot/"release-before.json")==encode({k:obj[k] for k in ("stage_sha256","release")}),
            "release mismatch")
    return obj


def stage(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and not root.exists(),"new private slot required")
    files = render(F["inventory"](parent))
    require(tree(files)==SOURCE,"unexpected service sources")
    files["stage.json"] = encode(receipt())
    root.mkdir(mode=0o700,parents=True)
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
    cli.add_argument("--out",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-build",action="store_true")
    args=cli.parse_args()
    action=build_receipt if args.check_build else check if args.check else stage
    print(encode(action(args.parent,args.out)).decode(),end="")
