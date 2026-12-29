"""Dry source only. The proposed observer cannot publish A or dispatch a continuation."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/("EditedAdmission" if HERE.name=="ResumeObserver" else "edited_admission")
BIND="f661519b4087f15484d2f74b60ceeceb4675b3e862f77c762524ed02bc376dfe"
ORIGINAL="98b7244657cc8eb55d8b408d456ba6fe2359cb4f6da7ee13b8e2ce15b6fbece9"
TEMPLATES={
    "Observe.swift.in":"978816ac686ce5f8a3db3b9d1892b80f6abaf90c67c9a9451370e98a07ec1d9c",
    "Hooks.swift.in":"5bada52217d5ddf7e494a765bdc9e40f09de72536934bd729abf96cd609465ba",
    "Boundary.swift.in":"6b27e35eef730fe9d609d952deaf4f7eafb44b23f0df30afe61a5c53730dbb6d",
}
READER="Review/Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
HEADER="Review/Sources/OscillaEngine/include/OscillaEngine.h"


def check(value,why):
    if not value:
        raise ValueError(why)


def pinned(path,pin):
    check(path.resolve(strict=True)==path and path.is_file() and path.stat().st_size<1<<20,"bad source")
    data=path.read_bytes()
    check(sha256(data).hexdigest()==pin,"drift "+path.name)
    return data.decode()


def inventory(files):
    hashes={k:sha256(s.encode()).hexdigest() for k,s in files.items()}
    return sha256((json.dumps(hashes,sort_keys=True,separators=(",",":"))+"\n").encode()).hexdigest()


def base():
    driver=PARENT/"binding.py"
    pinned(driver,BIND)
    files,digest=runpy.run_path(str(driver))["compose"]()
    check(digest==inventory(files)==ORIGINAL,"parent mismatch")
    return files


def overlay(original):
    check(inventory(original)==ORIGINAL,"unexpected edited source")
    files=dict(original)
    obs,hooks,boundary=(pinned(HERE/name,pin) for name,pin in TEMPLATES.items())

    def patch(old,new,path=READER):
        check(files[path].count(old)==1,"unexpected anchor")
        files[path]=files[path].replace(old,new)

    # Private C importer sees only the non-C++ portion. A future build must
    # supply the exact two metric include directories and private objects.
    patch('#include "OscillaProjectBudget.h"','#include "OscillaProjectBudget.h"\n#include "AdmissionMetrics.h"',HEADER)
    patch('import CryptoKit','import CryptoKit\nimport Darwin\nimport Dispatch')
    patch("private struct PausedA {",obs+"\nprivate struct PausedA {")
    patch("    private let edited: any EditedLease","    private let edited: any EditedLease\n    private let probe: ResumeJournal")
    patch("        edited = trusted",'''        guard let source = trusted as? any ResumeSource else { throw ProbeStop.unarmed }
        let journal = try source.takeJournal()
        guard !journal.claimed, !journal.restored, journal.terminal == nil,
              journal.samples.isEmpty, journal.observed.isEmpty else { throw ProbeStop.unarmed }
        journal.claimed = true
        probe = journal
        var initialized = false
        defer { if !initialized { journal.stop(ProbeStop.failed) } }
        edited = trusted''')
    patch("    }\n\n    package func decode(_ tokens:", "        initialized = true\n    }\n\n    package func decode(_ tokens:")
    patch("    private func admit(_ work:",hooks+"\n    private func admit(_ work:")
    patch("paused: UInt64 = 0, pitch: UInt32 = 0) throws -> UInt64",
          """paused: UInt64 = 0, pitch: UInt32 = 0,
                       point: ProbePoint = .restore, loan: PausedA? = nil) throws -> UInt64""")
    patch("        let admitted = osc_project_budget(&input, &budget)",
          """        let admitted = osc_project_budget(&input, &budget)
        try observe(point, input, budget, admitted, loan)""")
    patch("        guard branches.isEmpty, project == nil else { throw ProjectAccessError.nonempty }",
          """        guard probe.terminal == nil, !probe.restored, probe.observed.isEmpty else { throw ProbeStop.unexpected }
        do {
            let restored = try restoreObserved(prompt, scope: scope, shareable: shareable, from: records)
            guard restored == 16352 else { throw ProbeStop.unexpected }
            probe.restored = true
            return restored
        } catch {
            probe.stop(error)
            throw error
        }
    }

    private func restoreObserved(_ prompt: [UInt32], scope: String, shareable: Int,
                                 from records: any ProjectRecords) throws -> Int {
        guard branches.isEmpty, project == nil else { throw ProjectAccessError.nonempty }""")
    patch("""        return try generateLocked(prompt, scope: scope, agent: agent, shareable: shareable,
                                  limit: limit, reuse: reuse, audit: audit, cancelled: cancelled,
                                  serviceChat: serviceChat, onToken: onToken)""",
          """        guard probe.terminal == nil, probe.restored, probe.samples.count == 1
        else { throw ProbeStop.unexpected }
        do {
            guard agent == 0, serviceChat != nil else { throw ProbeStop.denied }
            _ = try generateLocked(prompt, scope: scope, agent: agent, shareable: shareable,
                                   limit: limit, reuse: reuse, audit: audit, cancelled: cancelled,
                                   serviceChat: serviceChat, onToken: onToken)
            throw ProbeStop.unexpected
        } catch {
            probe.aCommitted = branches[0] != nil
            probe.ticketCommitted = branches[2] != nil
            probe.stop(error)
            throw error
        }""")
    patch("candidate: creating ? spec.authorized : 0, paused: paused, pitch: pitch)",
          """candidate: creating ? spec.authorized : 0, paused: paused, pitch: pitch,
                                 point: agent == 2 ? .chat : .a, loan: pausedA)""")
    body=files[READER]
    pos=body.index("        func boundary(_ completed:")
    lo=body.index("            try checkpoint()",pos)
    hi=body.index("\n        }\n\n        #if OS_PROJECT_LAYER_CHAT",lo)
    patch(body[lo:hi],boundary.rstrip())
    patch("        let output = withPreparedCache(tail.layers,",
          """        guard agent == 2 else { throw ProbeStop.unexpected }
        let output = withPreparedCache(tail.layers,""")
    patch("            generated.append(token)","            self.probe.callbackCount += 1\n            generated.append(token)")
    patch("        let branch = ProjectBranch(roots: roots,", """        guard agent == 2, generated.count == 256, probe.callbackCount == 256,
              pausedA != nil, shared == 0, branches.isEmpty else { throw ProbeStop.unexpected }
        let branch = ProjectBranch(roots: roots,""")
    return files


def render(*,observe=False):
    check(type(observe) is bool,"explicit boolean")
    files=base()
    return overlay(files) if observe else files


if __name__=="__main__":
    files=render(observe=True)
    print(json.dumps(dict(parent=ORIGINAL,observer=inventory(files),
                          changed=[HEADER,READER],authority=False,launch=False),sort_keys=True))
