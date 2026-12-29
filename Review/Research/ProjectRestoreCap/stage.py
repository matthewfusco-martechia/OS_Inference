"""Isolated 192 MiB MLX cache comparison over the reviewed serial service. Never runs a probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent / "ProjectRestoreService/stage.py"
SERVICE_GENERATOR = "2de4f64b10a11859dcae5e9bbbdbae0f9d175e832e394be1ecd35552eaf607d0"
SERVICE_STAGE = "d6b9a12e56d25ca5e4dbaa1b8e3ccdda9bafb7125a43db7d86c28b76ba33d4c1"
SERVICE_TREE = "d395401995658e911359b2f54150c6bc26dbe5c7bf7aeeb3172a5196648d8d73"
PART = "6101c3ac3aa91a86a8a2934f7834e68cbe2cd36e473c2b54081040cb367022ac"
SOURCE = "5ef151889194d43ed328a1002b77c819ea3dd5ddb5027b8066ff25bf281e8d8a"
BASE = "parent-service"
LIMIT = 192 << 20

if SERVICE.resolve() != SERVICE or sha256(SERVICE.read_bytes()).hexdigest() != SERVICE_GENERATOR:
    raise ValueError("wrong serial service generator")
S = runpy.run_path(str(SERVICE))
F, R, BIN, HOST, BUILD = (S[k] for k in ("F","R","BIN","HOST","BUILD"))
require,read,tree,digest,encode = (S[k] for k in ("require","read","tree","digest","encode"))


def proof():
    require(digest(read(SERVICE)) == SERVICE_GENERATOR and
            digest(encode(S["receipt"]())) == SERVICE_STAGE and S["SOURCE"] == SERVICE_TREE,
            "changed serial service stage")
    helper = read(HERE/"Phases.swift.in")
    require(digest(helper) == PART, "changed phase witness")
    return helper


def overlay(base):
    require(tree(base) == SERVICE_TREE, "changed serial parent")
    files = dict(base)
    def patch(old,new):
        S["patch"](files,HOST,old.encode(),new.encode())
    patch("@main private struct ProjectProbe {",
          proof().decode()+"\n@main private struct ProjectProbe {")
    patch("        do { try await launch() }", """        do {
            let boot = Clock()
            let phases = try RestorePhases()
            defer { phases.restore() }
            let payload = try await launch(boot, phases)
            try phases.finish()
            try record(payload)
        }""")
    patch("""    static func launch() async throws {
        let boot = Clock(), argv = CommandLine.arguments, env = ProcessInfo.processInfo.environment""",
          """    static func launch(_ boot: Clock, _ phases: RestorePhases) async throws -> Record {
        let argv = CommandLine.arguments, env = ProcessInfo.processInfo.environment""")
    patch("        let identity = try lease.identity()", """        try phases.start(loaded: loaded)
        let identity = try lease.identity()""")
    patch("        if loaded, let folder, let key {", """        if loaded, let folder, let key {
            try phases.mark(2)""")
    patch("        var turns = [Record]()", """        if loaded { try phases.mark(3) }
        var turns = [Record]()""")
    patch("                offered = now()", """                phases.observe(5)
                guard !phases.failed else { return nil }
                offered = now()""")
    patch("completion: { replies.append($0); replied = now() })",
          "completion: { replies.append($0); replied = now(); phases.observe(6) })")
    patch("            let start = now()", """            let before = refusal && slot == 0 ? 10 : [4,8,5][slot]
            let after = before == 4 ? 7 : before + 1
            try phases.mark(before)
            let start = now()""")
    patch("                                        serviceChat: interrupt ? offer : nil, onToken: d.emit)",
          """                                        cancelled: { phases.failed },
                                        serviceChat: interrupt ? offer : nil, onToken: d.emit)""")
    patch("                try receipt(role, slot, prompt, d, start, now(), nil)",
          """                let end = now()
                try phases.mark(after)
                try receipt(role, slot, prompt, d, start, end, nil)""")
    patch('            try check(!refusal, "Expected a refusal")',
          """            try phases.mark(after)
            try check(!refusal, "Expected a refusal")""")
    # Keep all payload values and the service clock in the original scope.
    patch('        try record(["schema":1, "size":n,', '        return ["schema":1, "size":n,')
    patch(' "snapshots":snapshots])',' "snapshots":snapshots]')
    return files


def render(original):
    return overlay(S["render"](original))


def receipt():
    proof()
    return dict(schema=1, parent=F["REV"], fit_stage=S["PARENT"], source=SOURCE,
                service_stage=SERVICE_STAGE, service_generator=SERVICE_GENERATOR,
                generator=digest(read(HERE/"stage.py")), host=S["PART"], phases=PART,
                loaded_cache_limit_bytes=LIMIT)


def check(parent,out):
    root = Path(out).absolute()
    require(root.resolve()==root and root.is_dir(),"private build slot required")
    prior = root/BASE
    require(digest(encode(S["check"](parent,prior))) == SERVICE_STAGE,"wrong serial parent")
    files = overlay(F["inventory"](prior,True))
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
    expected = render(F["inventory"](parent))
    require(tree(expected)==SOURCE,"unexpected cap sources")
    root.mkdir(mode=0o700,parents=True)
    require(digest(encode(S["stage"](parent,root/BASE)))==SERVICE_STAGE,"wrong parent receipt")
    expected["stage.json"] = encode(receipt())
    for name,raw in expected.items():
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
    fn = build_receipt if args.check_build else check if args.check else stage
    print(encode(fn(args.parent,args.out)).decode(),end="")
