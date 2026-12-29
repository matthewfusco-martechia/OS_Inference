"""Render a reviewed serial restore probe with one gated history converter. Never launch it."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
CAP = HERE.parent / "ProjectRestoreCap/stage.py"
CAP_GENERATOR = "d03fa1390829bd87c9656d8845c54a41f07b864aca4a2c3420de61d301468b5e"
CAP_STAGE = "2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8"
CAP_TREE = "5ef151889194d43ed328a1002b77c819ea3dd5ddb5027b8066ff25bf281e8d8a"
PART = "d179502a4063b94902639582cdc401d5d2327733ac44a92100765597471ba1df"
SOURCE = "15773fa528f0a59150f76c9d6e38017afc7eded79f0696bb3e3e17675f093afd"
BASE = "parent-cap"
FLAG = "OS_PROJECT_RESTORE_HISTORY"
ARMS = ("control", "audit", "history")

if CAP.resolve() != CAP or sha256(CAP.read_bytes()).hexdigest() != CAP_GENERATOR:
    raise ValueError("different cap generator")
C = runpy.run_path(str(CAP))
R,F,BIN,HOST,BUILD = (C[k] for k in ("R","F","BIN","HOST","BUILD"))
READER = F["READER"]
require,read,tree,digest,encode = (C[k] for k in ("require","read","tree","digest","encode"))


def proof():
    require(digest(read(CAP)) == CAP_GENERATOR and digest(encode(C["receipt"]())) == CAP_STAGE
            and C["SOURCE"] == CAP_TREE, "different cap stage")
    helper = read(HERE/"History.swift.in")
    require(digest(helper) == PART, "changed history adapter")
    return helper


def overlay(base):
    require(tree(base) == CAP_TREE, "different cap source")
    files = dict(base)
    def patch(k,a,b):
        C["S"]["patch"](files,k,a.encode(),b.encode())
    def reader(a,b):
        patch(READER,a,b)
    def host(a,b):
        patch(HOST,a,b)

    reader("import MLX\n","import MLX\nimport Metal\n")
    reader("    private var project: ProjectMapping?", """    private var history: RestoreHistory?
    private var project: ProjectMapping?""")
    reader("    init(layer: Int, project: ProjectMapping?, shared: Int, capacity: Int) throws {",
           """    private let index: Int
    private let history: RestoreHistory?
    init(layer: Int, project: ProjectMapping?, shared: Int, capacity: Int,
         history: RestoreHistory?) throws {
        self.index = layer
        self.history = history""")
    reader("        return (attention(k, keys, 0), attention(v, values, 3))", """        if let history, start == shared {
            return history.first(index, prefix, keys, values, start, offset, packed.groupSize, packed.bits) {
                (attention(k, keys, 0), attention(v, values, 3))
            }
        }
        return (attention(k, keys, 0), attention(v, values, 3))""")
    reader("rows: Int, ordinary: Bool = false) throws {",
           "rows: Int, ordinary: Bool = false, history: RestoreHistory? = nil) throws {")
    reader("try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch)",
           "try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch, history: history)")
    reader("        let tail = try ProjectTail(project: mapping,", """        let trial = agent == 1 ? history : nil
        if let trial {
            guard reuse, !creating, matched > 0, matched == shared, paused == 0,
                  serviceChat == nil, audit, authorization != nil else { throw ProjectAccessError.mismatched }
            try trial.begin(mapping, shared, prompt.count, limit)
        }
        let tail = try ProjectTail(project: mapping,""")
    reader("ordinary: prompt.count <= prefill.resolvedStepSize())",
           "ordinary: prompt.count <= prefill.resolvedStepSize(), history: trial)")
    reader("                Memory.clearCache()\n                try boundary(range.upperBound)",
           """                trial?.endChunk()
                Memory.clearCache()
                try trial?.check()
                try boundary(range.upperBound)""")
    files[READER] += b"\n" + proof()

    host("        let loaded = index >= 6, saving = index == 5",
         """        let loaded = index >= 6, saving = index == 5
        let historyArm = env["OS_PROJECT_RESTORE_HISTORY"]
        if let historyArm {
            try check(loaded && ["control", "audit", "history"].contains(historyArm), "Wrong history arm")
        }""")
    host('            try run("b",1,agentB,refusal:', '''            if let historyArm {
                try runner.armHistory(historyArm, scope: scope, length: n, index: index, origin: boot.start)
            }
            try run("b",1,agentB,refusal:''')
    host('        return ["schema":1, "size":n,', '''        let witness = try historyArm.map { _ in
            try runner.historyReceipt(scope: scope)
        }
        var result: Record = ["schema":1, "size":n,''')
    host(' "snapshots":snapshots]', ''' "snapshots":snapshots]
        if let witness { result["history"] = witness }
        return result''')
    return files


def render(original):
    return overlay(C["render"](original))


def receipt():
    proof()
    return dict(schema=1, parent=F["REV"], source=SOURCE, cap_stage=CAP_STAGE, cap_source=CAP_TREE,
                cap_generator=CAP_GENERATOR, generator=digest(read(HERE/"stage.py")),
                history=PART, switch=FLAG, arms=list(ARMS), loaded_cache_limit_bytes=C["LIMIT"])


def validate_build(obj):
    return R["validate"](obj,receipt())


# Reuse the exact staging, nested source and Release object checks. Only the
# immediate parent, names and pins in their private globals are different.
def inherit(fn, **kw):
    return FunctionType(fn.__code__, dict(fn.__globals__,**kw), fn.__name__, fn.__defaults__, fn.__closure__)


check = inherit(C["check"], S=C, BASE=BASE, SERVICE_STAGE=CAP_STAGE, overlay=overlay,
                SOURCE=SOURCE, receipt=receipt)
stage = inherit(C["stage"], S=C, BASE=BASE, SERVICE_STAGE=CAP_STAGE, render=render,
                SOURCE=SOURCE, receipt=receipt, check=check)
build_receipt = inherit(C["build_receipt"], check=check, validate_build=validate_build)


def expected(n,i,arm):
    """Graph declarations are not evidence of measured GPU allocation or dispatch."""
    require(type(n) is type(i) is int and n in (8192,32704) and 6<=i<=9 and arm in ARMS,
            "invalid overlap command")
    cap,width = (6144,2048) if n == 8192 else (30660,2044)
    prior = cap if i < 8 else n//2
    pitch = ((prior if i==9 else cap)+511)//512*512
    live = min(width, n-1-prior)
    sites = 0 if (n,i)==(32704,8) else 40
    return dict(schema=1, arm=arm, slot=1, prefix_rows=prior, prefix_capacity=pitch,
                chunk_rows=live, sites=sites, candidate_graphs=0 if arm=="control" else sites,
                compared_bytes=sites*(prior+live)*4096 if arm=="audit" else 0)


def strip_history(row,n,i,arm):
    """Verify one extra field before submitting the original fields to the unchanged checks."""
    witness = expected(n,i,arm)
    action = ("stock","fit","stock-edited","fit-edited")[i-6]
    require(type(row) is dict and row.get("size")==n and row.get("action")==action
            and row.get("run")==f"{n}-service-{i:02}" and row.get("fit") is (i in (7,9))
            and type(row.get("history")) is dict, "mismatched history proof")
    data = dict(row["history"])
    marks = data.pop("marks",None)
    require(encode(data)==encode(witness) and type(marks) is list and
            len(marks)==(2 if witness["sites"] else 0), "mismatched history fields")
    turns = [t for t in row["turns"] if t["role"]=="b"]
    require(len(turns)==1 and turns[0]["slot"]==1 and
            turns[0]["status"]==("served" if marks else "deferred"),"missing B")
    last, peak = turns[0]["start_ns"], 0
    for point in marks:
        require(type(point) is list and len(point)==4 and
                all(type(v) is int and 0<=v<1<<63 for v in point),"mark shape")
        t,active,cache,high = point
        require(last<t<turns[0]["first_ns"] and 0<active<=high and
                0<=cache<=1<<40 and peak<=high<=row["peak_mlx_bytes"]<12<<30,"mark bounds")
        last, peak = t, high
    return {k:v for k,v in row.items() if k!="history"}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--check-build",action="store_true")
    args=cli.parse_args()
    if args.out is None:
        require(not (args.check or args.check_build) and tree(render(F["inventory"](args.parent)))==SOURCE,
                "source check failed")
        result = receipt()
    else:
        fn = build_receipt if args.check_build else check if args.check else stage
        result = fn(args.parent,args.out)
    print(encode(result).decode(),end="")
