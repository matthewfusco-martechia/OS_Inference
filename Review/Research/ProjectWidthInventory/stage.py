"""Stage only an observation copy of the pinned K32 project reader."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
GENERATOR="5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26"
PARENT="cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
TEMPLATE="5744f03ea2b473bc3b5589399804c655bb81049c5c1861093517afe1413ca962"
INDICES=(3,4,5,8,12)
path=HERE.parent/"ProjectSharedKeys/stage.py"
if path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=GENERATOR:
    raise ValueError("unknown K32 generator")
K=runpy.run_path(str(path))
G,require,read,digest,encode,once=(K[k] for k in ("G","require","read","digest","encode","once"))
READER,CONTRACT=G["READER"],G["CONTRACT"]


def commands():
    parent=K["commands"]()
    return [["combined",f"32704-inventory-{i:03d}",*parent[j][2:]] for i,j in enumerate(INDICES)]


def compose(combined):
    files,manifest=K["compose"](combined)
    require(digest(encode(manifest))==PARENT,"K32 stage drift")
    source=read(HERE/"Inventory.swift.in")
    require(digest(source)==TEMPLATE,"observation source drift")
    def patch(name,old,new):
        files[name]=once(files[name].decode(),old,new).encode()

    patch("build.sh","set -- \"$xroot\" sharedkeys combined","set -- \"$xroot\" inventory combined")
    patch("build.sh","swiftflags+=(-DOS_PROJECT_COMBINED ",
          "swiftflags+=(-DOS_PROJECT_WIDTH_INVENTORY -DOS_PROJECT_COMBINED ")
    allow=lambda rows:",\n        ".join(json.dumps(c) for c in rows)
    patch(CONTRACT,allow(manifest["commands"]),allow(commands()))
    patch(CONTRACT,'env["OS_REQUIRE_POWER"] == "1",',
          'env["OS_REQUIRE_POWER"] == "1",\n          env["OS_PROJECT_WIDTH_INVENTORY"] == "1",')
    patch(CONTRACT,"    try trial.report(emit)",'''    let inventory = try reader.widthReceipt()
    var attach = true
    try trial.report { row in
        var event = row
        if attach { event["inventory"] = inventory; attach = false }
        try emit(event)
    }''')
    patch(READER,"    private let handle: NativeHandle",
          "    private let widthInventory = WidthInventory()\n    private let handle: NativeHandle")
    patch(READER,"candidate: Int = 0, paused: UInt64 = 0) throws -> UInt64",
          "candidate: Int = 0, paused: UInt64 = 0, slot: Int = -1) throws -> UInt64")
    patch(READER,"candidate: creating ? spec.authorized : 0, paused: paused)",
          "candidate: creating ? spec.authorized : 0, paused: paused, slot: agent)")
    patch(READER,"        guard osc_project_budget(&input, &budget) else {",
          '''        let admitted = osc_project_budget(&input, &budget)
        widthInventory.record("admit", slot: slot, mapping: project, branches: branches,
                              plan: (input, budget, admitted))
        guard admitted else {''')
    patch(READER,"func pollLayers(_ part: ProjectTail, job: CombinedOffer) throws",
          "func pollLayers(_ part: ProjectTail, job: CombinedOffer, candidate: ProjectMapping? = nil) throws")
    patch(READER,"try pollLayers(part, job: job)","try pollLayers(part, job: job, candidate: p)")
    patch(READER,"                if let chat = job.offer(layer, reserved) {",
          '''                if let chat = job.offer(layer, reserved) {
                    widthInventory.pause(part, layer: layer, candidate: candidate)
                    defer { widthInventory.resume() }''')
    patch(READER,"        let buffers = try tail.buffers(tensors)",
          '''        let buffers = try tail.buffers(tensors)
        widthInventory.record("ready", slot: agent, mapping: project, branches: branches,
                              staged: (mapping, buffers, tail.capacity, prompt.count, shared))''')
    patch(READER,"        branches[agent] = branch",
          '''        branches[agent] = branch
        widthInventory.record("commit", slot: agent, mapping: project, branches: branches)''')
    files[READER]+=b"\n"+source
    return files,dict(schema=1,revision=manifest["revision"],source_sha256=manifest["source_sha256"],
        parent_stage=PARENT,parent_generator=GENERATOR,parent_commands=list(INDICES),commands=commands(),
        execution=manifest["execution"],cache=manifest["cache"],template=TEMPLATE,
        generator=digest(read(HERE/"stage.py")),files=G["hashes"](files))


def check(combined,out):
    files,manifest=compose(combined)
    out=Path(out).absolute()
    require(out.resolve()==out and read(out/"stage.json")==encode(manifest) and
            read(out/"build.sh")==files["build.sh"] and
            G["inventory"](out)=={k:v for k,v in files.items() if k!="build.sh"},"different stage")
    return manifest


def stage(combined,out):
    files,manifest=compose(combined)
    out=Path(out).absolute()
    require(out.resolve()==out and ".build" in out.parent.parts,"fresh private slot required")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,raw in {**files,"stage.json":encode(manifest)}.items():
        dst=out/name
        dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with dst.open("xb") as h:
            h.write(raw)
        dst.chmod(0o700 if name=="build.sh" else 0o600)
    return check(combined,out)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--combined",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    os.umask(0o077)
    if args.check:
        require(args.out is not None,"missing slot")
        result=check(args.combined,args.out)
    elif args.out:
        result=stage(args.combined,args.out)
    else:
        result=compose(args.combined)[1]
    print(digest(encode(result)))
