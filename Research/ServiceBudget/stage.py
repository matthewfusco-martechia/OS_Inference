"""Pinned in-memory source comparison only. No output folder, queue or device entry point."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPER = ROOT / "Research/ChatTailControl/stage.py"
NATIVE = "348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
OUTPUT = "cf09fcbf9719762f49a8c75f5a254e45c66eb3d152086d787d64955c853acdc7"
HOST = "Research/ProjectSession/"
ENGINE = "Sources/OscillaEngine/"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


require(HELPER.resolve() == HELPER and sha256(HELPER.read_bytes()).hexdigest() ==
        "931847453eb79f878ff5c245a7f0671bcfbd69b4a2bfa923d915cbea9907baf7", "wrong inventory helper")
# Reuse only the reader and hash format. Do not include the semaphore experiment.
original = runpy.run_path(str(HELPER))
inventory = original["inventory"]


def transform(base):
    require(inventory(base) == NATIVE, "native source changed")
    files = dict(base)

    def edit(file, old, new):
        src = files[file].decode()
        require(src.count(old) == 1, "ambiguous anchor " + file)
        files[file] = src.replace(old, new).encode()

    edit("scripts/project/build.sh", "umask 077", '''umask 077
[[ "$#" == 3 && "$2" == service-budget && "$3" == veto ]] || exit 64''')
    edit(HOST + "VetoControl.swift", "enum VetoArm:",
         '''let serviceVariant = ProcessInfo.processInfo.environment["OS_CHAT_SERVICE_BUDGET"] ?? ""

enum VetoArm:''')
    edit(HOST + "Probe.swift", "        _ = try VetoArm.selected.get()",
         '''        let serviceCheck = try VetoArm.selected.get()
        guard CommandLine.arguments[2] == "32704",
              ["baseline", "moved", "bounded"].contains(serviceVariant),
              (serviceVariant == "baseline") == (serviceCheck == .old)
        else { throw LiveError.boundary }''')

    # Keep the seed poll, invalid depth guard, terminal poll, and all B checks
    # from the ordinary warm implementation. Never double poll a prediction.
    edit(READER, "            defer { trace.ring.finish(context) }", """            #if OS_PROJECT_VETO
            if job.slot != 0 { context.pointee.recheck = 0 }
            #endif
            defer { trace.ring.finish(context) }""")
    edit(ENGINE + "BeforeCommit.hpp", "const bool recheck = initial && trace.recheck;",
         "const bool recheck = initial && trace.recheck && ordinal > 1;")
    edit(ENGINE + "DynamicDecode.hpp",
         "if (initial && !requested && emitted < limit && pending(emitted))",
         """if (initial && !requested && emitted < limit &&
#ifdef OS_PROJECT_VETO
                    !trace.recheck &&
#endif
                    pending(emitted))""")
    edit(READER, "                pass.inbox.pendingForDrain(job) && trace.request(ordinal)",
         """                trace.ring.recordHint(ordinal)
                return pass.inbox.pendingForDrain(job) && trace.request(ordinal)""")
    trace = HOST + "WarmTrace.swift"
    edit(trace, "    private let veto = VetoLog()", """    private let veto = VetoLog()
    private var hints = 0, contiguous = true
    func recordHint(_ ordinal: Int) {
        hints += 1
        if ordinal != hints { contiguous = false }
    }""")
    edit(trace, '        measured["veto"] = try veto.evidence()', '''        guard contiguous else { throw LiveError.boundary }
        measured["hints"] = hints
        measured["veto"] = try veto.evidence()''')

    host = HOST + "InteractiveContract.swift"
    template = HERE / "Receiver.swift.in"
    require(template.resolve() == template, "receiver alias")
    anchor = "    private func observe(_ job: LiveJob, _ event: LivePass.Event) throws {"
    edit(host, anchor, template.read_text() + "\n" + anchor + """
        if job.slot == 1, !receiverMarks.isEmpty, case .polled(let p) = event,
           p.layer == 30 || p.layer == 39 { markBudget(p.layer) }""")
    edit(host, "        try agent(1)\n        guard let answer",
         "        try receiver(early, prior)\n        guard let answer")
    edit(host, "decoders: decoders)",
         "decoders: decoders, receiverMarks: receiverMarks, joined: producerJoinedBeforeB)")
    warm = HOST + "WarmControl.swift"
    edit(warm, "first: LivePass?, decoders: [Evidence]) throws -> Data {",
         "first: LivePass?, decoders: [Evidence], receiverMarks: [[String: Int]], joined: Bool) throws -> Data {")
    edit(warm, 'var line = Data("PROJECT_VETO ".utf8)',
         '''measured["variant"] = serviceVariant
        measured["joined_before_b"] = joined
        measured["receiver"] = receiverMarks
        var line = Data("PROJECT_SERVICE_BUDGET ".utf8)''')
    return files


def render():
    files = transform(original["read"](ROOT))
    require(inventory(files) == OUTPUT, "variant drift")
    return files


if __name__ == "__main__":
    print(json.dumps(dict(input=NATIVE, output=inventory(render()), dispatch=False), sort_keys=True))
