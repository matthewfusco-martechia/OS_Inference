"""Offline overlay. One receiver, unchanged process guards, no command launcher."""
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
PART = "9dcd238d9d0a6931d83659704d0369feb4ce3e8b221c87a866cf1875cc9a4d97"
SOURCE = "f1943ad9b684b5b9fe67ca823867c3921fde354403060e416fe6a5a653b54f47"
FLAG = "OS_PROJECT_RESTORE_CHUNK_MARKS"
BASE = "parent-cap"

if CAP.resolve() != CAP or sha256(CAP.read_bytes()).hexdigest() != CAP_GENERATOR:
    raise ValueError("changed parent generator")
C = runpy.run_path(str(CAP))
R, F, BIN, HOST, BUILD, LIMIT = (C[k] for k in ("R", "F", "BIN", "HOST", "BUILD", "LIMIT"))
READER = F["READER"]
require, read, tree, digest, encode = (C[k] for k in ("require", "read", "tree", "digest", "encode"))


def proof():
    require(digest(read(CAP)) == CAP_GENERATOR and digest(encode(C["receipt"]())) == CAP_STAGE
            and C["SOURCE"] == CAP_TREE, "wrong cap parent")
    helper = read(HERE / "ChunkMarks.swift.in")
    require(digest(helper) == PART, "changed chunk observer")
    return helper


def overlay(base):
    require(tree(base) == CAP_TREE, "unexpected cap source tree")
    files = dict(base)

    def patch(name, old, new):
        C["S"]["patch"](files, name, old.encode(), new.encode())

    patch(READER, "    private var project: ProjectMapping?",
          """    private var receiverMarks: RestoreChunkMarks?
    private var project: ProjectMapping?""")
    patch(READER, "        let tail = try ProjectTail(project: mapping,",
          """        let marks = agent == 1 ? receiverMarks : nil
        if let marks {
            guard matched == 16352, shared == matched, prompt.count == 32704,
                  spec.authorized == 30660, spec.width == 2044, spec.consumed == 32703,
                  paused == 0, limit == 64, reuse, audit, !creating, serviceChat == nil,
                  authorization != nil, serviceAdmissions.count == 4,
                  serviceAdmissions[3].2, serviceAdmissions[3].1.required_bytes == 2548039680
            else { throw ProjectAccessError.mismatched }
            try marks.begin(mapping)
        }
        let tail = try ProjectTail(project: mapping,""")
    patch(READER, "                        eval(tail.layers)",
          """                        marks?.sample(range, after: false)
                        eval(tail.layers)
                        marks?.sample(range, after: true)""")
    patch(READER, "            rem = input.text[spec.consumed...]",
          """            try marks?.complete()
            rem = input.text[spec.consumed...]""")
    files[READER] += b"\n" + proof()

    patch(HOST, "        let loaded = index >= 6, saving = index == 5",
          """        let loaded = index >= 6, saving = index == 5
        let markChunks = env["OS_PROJECT_RESTORE_CHUNK_MARKS"]
        if let markChunks {
            try check(markChunks == "1" && n == 32704 && index == 9 && fit && edit,
                      "Unexpected chunk observer")
        }""")
    patch(HOST, '            try run("b",1,agentB,refusal:',
          '''            if markChunks != nil {
                try runner.armChunkMarks(scope: scope, origin: boot.start)
            }
            try run("b",1,agentB,refusal:''')
    patch(HOST, '        return ["schema":1, "size":n,',
          '''        let witness = try markChunks.map { _ in try runner.chunkReceipt(scope: scope) }
        var result: Record = ["schema":1, "size":n,''')
    patch(HOST, ' "snapshots":snapshots]',
          ''' "snapshots":snapshots]
        if let witness { result["chunk_marks"] = witness }
        return result''')
    return files


def render(original):
    return overlay(C["render"](original))


def receipt():
    proof()
    return dict(schema=1, parent=F["REV"], source=SOURCE,
                cap_stage=CAP_STAGE, cap_source=CAP_TREE, cap_generator=CAP_GENERATOR,
                generator=digest(read(HERE / "stage.py")), observer=PART,
                switch=FLAG, loaded_cache_limit_bytes=LIMIT)


def validate_build(obj):
    return R["validate"](obj, receipt())


# Use the original source, private-slot and linked Release inventory checks.
def inherit(fn, **changed):
    return FunctionType(fn.__code__, dict(fn.__globals__, **changed),
                        fn.__name__, fn.__defaults__, fn.__closure__)


check = inherit(C["check"], S=C, BASE=BASE, SERVICE_STAGE=CAP_STAGE, overlay=overlay,
                SOURCE=SOURCE, receipt=receipt)
stage = inherit(C["stage"], S=C, BASE=BASE, SERVICE_STAGE=CAP_STAGE, render=render,
                SOURCE=SOURCE, receipt=receipt, check=check)
build_receipt = inherit(C["build_receipt"], check=check, validate_build=validate_build)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--check-build", action="store_true")
    args = cli.parse_args()
    if args.out is None:
        require(not (args.check or args.check_build) and tree(render(F["inventory"](args.parent))) == SOURCE,
                "changed source")
        result = receipt()
    else:
        fn = build_receipt if args.check_build else check if args.check else stage
        result = fn(args.parent, args.out)
    print(encode(result).decode(), end="")
