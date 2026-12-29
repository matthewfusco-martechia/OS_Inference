"""Return an opt-in reader source overlay. No checkout or build output is written."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy


HERE=Path(__file__).resolve().parent
PARENT="cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"


def load(path,pin):
    src=HERE.parent/path
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed input "+path)
    return src


K=runpy.run_path(str(load("ProjectSharedKeys/stage.py","5e42a80996409007bb910dc275fc6fe23817df9026a6da34ea6d2285585aec26")))
G=K["G"]
R=runpy.run_path(str(load("ProjectBackgroundRelease/check.py",G["GENERATOR"])))
load("ProjectBackgroundRelease/Release.swift",G["EXTENSION"])


def overlay(source):
    def edit(prev,new):
        nonlocal source
        source=K["once"](source,prev,new)
    edit("private final class ProjectMapping {","private final class ProjectMapping {\n    var liveID: UInt64 = 0")
    edit("private struct ProjectBranch {","private struct ProjectBranch {\n    var liveID: UInt64 = 0")
    edit("    private let handle: NativeHandle",
         "    private let liveGate: OpaquePointer\n    private let handle: NativeHandle")
    edit("        let native = try NativeHandle(directory)",'''        guard let trusted = authorization as? any ProjectAdmissionAuthority else {
            throw ProjectAccessError.mismatched
        }
        let gate = try trusted.bindLiveAdmission(owner: scope)
        guard osc_live_bind(gate, UInt64(tokenBytes), cacheBudget, UInt32(getpagesize())) else {
            throw ProjectAccessError.mismatched
        }
        self.liveGate = gate
        let native = try NativeHandle(directory)''')
    edit("            authorization?.revoke()","            osc_live_revoke(liveGate)\n            authorization?.revoke()")
    edit("\n        branches.removeAll()\n        project = nil",
         "\n        try liveDetach(15)\n        branches.removeAll()\n        project = nil")
    edit("        branches[agent] = nil","        try liveDetach(UInt32(1) << agent)\n        branches[agent] = nil")
    edit("        // Nothing below can fail or invoke a host approval callback.",
         "        try liveDetach(11)\n        // Nothing below can fail or invoke a host approval callback.")
    edit("candidate: Int = 0, paused: UInt64 = 0) throws -> UInt64 {",
         """candidate: Int = 0, paused: UInt64 = 0) throws -> (OscProjectBudgetInput, OscProjectBudget) {
        guard work != OSC_KV_RESTORE else { throw ProjectAccessError.mismatched }""")
    edit("        return budget.extra_bytes","        return (input, budget)")
    edit("        func checkpoint() throws {","        var ticket = OscLiveTicket()\n        func checkpoint() throws {")
    lease="            try self.authorization?.requireActive(owner: self.owner)"
    edit(lease,lease+'''
            if ticket.serial != 0 && !osc_live_current(self.liveGate, ticket) {
                throw ProjectAccessError.mismatched
            }''')
    allocation="        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))"
    edit(allocation+"\n","")
    edit("        let reserved = try admit(work,", "        let charge = try admit(work,")
    edit("        var mapping = matched > 0 ? project : nil",'''        let reserved = charge.1.extra_bytes
        var request = OscLiveRequest(held: liveHeld(mapping: project), input: charge.0,
                                     budget: charge.1, slot: UInt32(agent))
        try checkpoint()
        let verdict = prompt.withUnsafeBufferPointer {
            osc_live_begin(liveGate, &request, $0.baseAddress, $0.count, &ticket)
        }
        guard verdict == Int32(OSC_LIVE_BEGIN) else {
            if verdict == Int32(OSC_LIVE_DEFER) { throw ProjectAccessError.deferForMemory }
            throw ProjectAccessError.mismatched
        }
        var published = false
        defer {
            if !published && !osc_live_abort(liveGate, ticket) { osc_live_revoke(liveGate) }
        }
        try checkpoint()
'''+allocation+'''
        var mapping = matched > 0 ? project : nil''')
    edit("            for range in spec.ranges where range.upperBound <= spec.authorized {",
         """            p.liveID = ticket.prefix
            for range in spec.ranges where range.upperBound <= spec.authorized {""")
    edit("        let branch = ProjectBranch(history:","        var branch = ProjectBranch(history:")
    edit("        let digest = audit ? try branch.digest(mapping) : nil",
         """        branch.liveID = ticket.tail
        let digest = audit ? try branch.digest(mapping) : nil""")
    edit("        if project == nil { project = mapping }",'''        var next = liveHeld(mapping: project ?? mapping, replacing: agent, with: branch)
        guard osc_live_publish(liveGate, ticket, &next) else { throw ProjectAccessError.mismatched }
        published = true
        if project == nil { project = mapping }''')
    return source+"\n"+(HERE/"Reader.swift.in").read_text()


def render(combined,layout):
    K["require"](layout in ("g64","k32"),"unsupported reader")
    files,manifest=K["compose"](Path(combined))
    K["require"](K["digest"](K["encode"](manifest))==PARENT,"K32 layout or combined source drift")
    kind,_,release,proof=R["render"](Path(combined))
    K["require"](kind=="combined" and proof["experiment"]==G["EXTENSION"],"unexpected owner release")
    stock=K["read"](Path(combined)/G["READER"])
    if layout=="k32":
        release=K["reader"](release)
        stock=files[G["READER"]]
    changed=overlay(release)
    original=stock.decode()
    K["require"](original.endswith("\n"),"reader layout changed")
    # A build without the switch sees the exact original reader. This does
    # not modify a frozen build script or provide a synthetic authority.
    return ('''#if OS_PROJECT_LIVE_ADMISSION
#if !OS_PROJECT_COMBINED || !OS_PROJECT_BACKGROUND_RELEASE || OS_PROJECT_LIVE
#error("Expected the unbound, authorized combined reader with scoped background release")
#endif
'''+changed+"\n#else\n"+original+"#endif\n").encode()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--layout",choices=["g64","k32"],required=True)
    a=p.parse_args()
    print(sha256(render(a.combined,a.layout)).hexdigest())
