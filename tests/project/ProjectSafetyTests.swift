// Host authorization and allocation tests with synthetic metadata only.
// Run with bash tests/project/check_safety.sh. No checkpoint, archive or GPU.
import Foundation

private enum Failure: Error { case unexpected, changedInput }
private enum Rejection { case mismatch, revoked, cancelled, changedInput }

private func require(_ ok: Bool, line: Int = #line) throws {
    if !ok {
        print("Unexpected project safety result at line \(line)")
        throw Failure.unexpected
    }
}

private func rejects(_ expected: Rejection, line: Int = #line, _ operation: () throws -> Void) throws {
    do { try operation() }
    catch ProjectAccessError.mismatched where expected == .mismatch { return }
    catch ProjectAccessError.revoked where expected == .revoked { return }
    catch Failure.changedInput where expected == .changedInput { return }
    catch is CancellationError where expected == .cancelled { return }
    try require(false, line: line)
}

private final class Lease: ProjectAuthorization {
    var scope = "fixture"
    let directory = URL(fileURLWithPath: ".")
    let shards: [ProjectSource] = []
    var active = true, changed = false
    var binding = Data(repeating: 5, count: 32)
    var onBind: (() -> Void)?
    var checks = 0

    func validate() throws {
        checks += 1
        guard active else { throw ProjectAccessError.revoked }
        guard !changed else { throw Failure.changedInput }
    }
    func archiveBinding() throws -> Data {
        onBind?()
        return binding
    }
    func revoke() { active = false }
}

private final class Records: ProjectRecords {
    var recordScope = "fixture"
    var recordBinding = Data(repeating: 5, count: 32)
    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data? { throw Failure.unexpected }
    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ bytes: Data) throws { throw Failure.unexpected }
}

private func authorization() throws {
    let lease = Lease(), records = Records()
    func check() throws { try lease.authorize(records, owner: "fixture") }
    try check()
    records.recordScope = "foreign"
    try rejects(.mismatch, check)
    records.recordScope = "fixture"
    records.recordBinding[0] = 4
    try rejects(.mismatch, check)
    records.recordBinding = Data()
    lease.binding = Data()
    try rejects(.mismatch, check)
    lease.binding = Data(repeating: 5, count: 32)
    records.recordBinding = lease.binding
    // Swift strings compare equal under canonical equivalence, scope bytes do not.
    lease.scope = "Caf\u{e9}"
    try rejects(.mismatch) { try lease.requireActive(owner: "Cafe\u{301}") }
    lease.scope = "fixture"
    try check()
    lease.changed = true
    try rejects(.changedInput) { try lease.requireActive(owner: "fixture") }
    try rejects(.changedInput, check)
    lease.changed = false
    // A binding resolution may take time. Revalidate before handing over data.
    lease.onBind = { [weak lease] in lease?.revoke() }
    try rejects(.revoked, check)
    try rejects(.revoked) { try lease.requireActive(owner: "fixture") }
}

private func removalRetry() throws {
    let removal = ProjectRemoval()
    var calls: [String] = []
    func revoke() { calls.append(removal.revoked ? "revoked" : "still active") }
    try require(!removal.revoked)
    // Failed file removal, then failed key removal. Revocation is permanent.
    for value in ["file", "key"] {
        try rejects(.changedInput) {
            try removal.forget(revoke: revoke, remove: {
                try require(removal.revoked)
                calls.append(value)
                throw Failure.changedInput
            })
        }
        try require(removal.revoked)
    }
    try removal.forget(revoke: revoke, remove: {
        try require(removal.revoked)
        calls.append("erased")
    })
    // A stale reader must not delete a new project created under the same scope.
    removal.forget(revoke: revoke, remove: { calls.append("repeated") })
    try require(removal.revoked && calls == ["revoked", "file", "key", "erased"])
}

private func cancellation() async throws {
    try await Task {
        let lease = Lease(), records = Records()
        try lease.authorize(records, owner: "fixture")
        // Cancellation after the last transfer must still prevent publication.
        withUnsafeCurrentTask { $0?.cancel() }
        let before = lease.checks
        try rejects(.cancelled) { try lease.authorize(records, owner: "fixture") }
        try require(lease.checks == before)
    }.value
    try await Task {
        let lease = Lease(), records = Records()
        lease.onBind = { withUnsafeCurrentTask { $0?.cancel() } }
        try rejects(.cancelled) { try lease.authorize(records, owner: "fixture") }
    }.value
}

private func partialRestore() throws {
    let mib: UInt64 = 1 << 20, row: UInt64 = 46080
    var r = OscProjectBudgetInput(), b = OscProjectBudget()
    r.work = OSC_KV_RESTORE
    r.page_bytes = 16384
    r.ceiling_bytes = 2560 * mib
    r.chat_reserve_bytes = 2560 * row
    r.prompt_tokens = 32704
    r.candidate_rows = 30660
    try require(osc_project_budget(&r, &b) && b.candidate_bytes == 30720 * row)
    // Only the first complete chunk matched. Retaining a shorter active
    // prefix does not reduce the size of the allocated mapping.
    r.held_prefix_bytes = b.candidate_bytes
    r.work = OSC_KV_RUN
    r.shared_rows = 2044
    r.candidate_rows = 0
    r.output_limit = 64
    try require(!osc_project_budget(&r, &b))
    try require(b.tail_bytes == 31232 * row && b.required_bytes == 2835 * mib)
    r.shared_rows = 0
    try require(!osc_project_budget(&r, &b) && b.required_bytes > r.ceiling_bytes)
    // A host may start over only after releasing the previous mapping and
    // authorizing the new request. The admission ceiling stays unchanged.
    r.held_prefix_bytes = 0
    try require(osc_project_budget(&r, &b) && b.tail_bytes == 32768 * row)
}

@main private struct ProjectSafetyTests {
    static func main() async throws {
        try authorization()
        try removalRetry()
        try await cancellation()
        try partialRestore()
        print("PASS project scope, input drift, revocation, deletion retry, cancellation and partial-restore admission")
    }
}
