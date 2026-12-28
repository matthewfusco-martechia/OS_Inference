"""Write a model-free Swift script to stdout for an operator-run interpreter check."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import sys


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))


def render(combined):
    files,_ = S["compose"](combined)
    storage = files[S["G"]["KIT"]+"/ProjectStorage.swift"].decode()
    r = files[S["READER"]].decode()
    def cut(start,end):
        S["require"](r.count(start)==1 and r.count(end)==1 and r.index(start)<r.index(end),
                     "ambiguous fixture extraction")
        return r[r.index(start):r.index(end)]
    client = S["read"](HERE/"Fixture.swift").decode()
    captures = {
        "CHAT":cut("package struct ProjectChat", "private let layerBytes ="),
        "SYNC":cut("    private let authorization:", "    private let prefill ="),
        "FIELDS":cut("    #if OS_PROJECT_BACKGROUND_RELEASE\n    private var retainedReady",
                     "    package init(directory:"),
        "OPERATIONS":cut("    private func claimLane(", "    package func auditBranch("),
        "CHECKPOINT":cut("        func checkpoint() throws {","        try checkpoint()\n        let spec ="),
        "SERVICE":cut("        func serve(_ chat: ProjectChat, job: CombinedOffer) throws {",
                      "        func pollLayers(_ part: ProjectTail, job: CombinedOffer) throws {"),
        "RELEASE AND RETAINED":r[r.index("// Appended in the isolated reader experiment only."):],
    }
    for name,code in captures.items():
        client = S["once"](client,"// INJECT "+name,code.rstrip())
    src = storage+"\n"+client
    S["require"](not any(x in src for x in ["// INJECT","import MLX","osc_generate","NativeHandle",
                                            "CheckpointLease","OSCILLA_MODEL_DIR","import OscillaEngine"]),
                 "non-inert dependency")
    return src


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--combined",type=Path,required=True)
    sys.stdout.write(render(ap.parse_args().combined))
