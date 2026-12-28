// Compiled by check.py with exact methods from the registered reader and storage.
private struct EngineError: Error { init(_ message: String) {} }
private enum LiveError: Error { case unbound }
private final class LiveInbox { func close() {} }
private final class Payload {}
private final class Witness {
    weak var value: Payload?
    init(_ payload: Payload?) { value = payload }
}
private typealias ProjectMapping = Payload
private struct ProjectBranch {
    let prefixUsed: Int
    let payload = Payload()
}

private final class Authority: BackgroundReleaseAuthority {
    let scope = "caf\u{e9}"
    let directory = URL(fileURLWithPath: "/")
    let shards: [ProjectSource] = []
    var active = true
    var allow = false
    var during: (() throws -> Void)?
    var validations = 0
    var approvals = 0
    var expected: BackgroundBatch?
    var expectPrefix = true
    func validate() throws {
        validations += 1
        if !active { throw ProjectAccessError.revoked }
    }
    func archiveBinding() throws -> Data { Data([1]) }
    func revoke() { active = false }
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        approvals += 1
        try during?()
        return allow && expected == batch && hasPrefix == expectPrefix
    }
}

package final class ProjectReader {
    private let owner: String
    // INJECT SYNC
    // INJECT FIELDS
    #if OS_PROJECT_LIVE
    private var liveInbox: LiveInbox?
    fileprivate func bind() { liveInbox = LiveInbox() }
    #endif

    fileprivate init(_ auth: Authority?) {
        authorization = auth
        owner = auth?.scope ?? "caf\u{e9}"
    }

    // INJECT OPERATIONS

    // The data-free host drives the same stored properties as a real publication.
    fileprivate func install(_ slot: Int, shared: Int = 0) {
        if shared > 0 && project == nil { project = Payload() }
        branches[slot] = ProjectBranch(prefixUsed: shared)
    }
    fileprivate func replaceMapping() { project = Payload() }
    fileprivate func mapping() -> Payload? { project }
    fileprivate func slot(_ i: Int) -> Payload? { branches[i]?.payload }
    fileprivate var occupied: [Int] { branches.keys.sorted() }
}

private func refuses(_ operation: () throws -> Void) {
    do {
        try operation()
        fatalError("unexpectedly permitted")
    } catch { }
}

private func batch(_ grant: UInt64 = 1, _ number: UInt64 = 9,
                   _ a: UInt64? = 3, _ b: UInt64? = 7) throws -> BackgroundBatch {
    try BackgroundBatch(grant: grant, batch: number, a: a, b: b)
}

private func runFixture() throws {
    refuses { _ = try batch(0) }
    refuses { _ = try batch(1, 0) }
    refuses { _ = try batch(1, 9, 0, nil) }
    refuses { _ = try batch(1, 9, nil, nil) }
    refuses { _ = try batch(1, 9, 2, 2) }

    let auth = Authority(), pair = try batch()
    let scope = auth.scope
    let reader = ProjectReader(auth)
    auth.expected = pair
    let other = ProjectReader(auth)
    let wrong = "cafe\u{301}"
    precondition(scope == wrong && !scope.utf8.elementsEqual(wrong.utf8))
    func prepare() throws -> BackgroundRelease {
        try reader.prepareRelease(scope: scope, batch: pair)
    }
    func release(_ ticket: BackgroundRelease) throws {
        try reader.releaseBackground(scope: scope, batch: pair, ticket: ticket)
    }
    refuses { _ = try prepare() }
    reader.install(0, shared: 8)
    refuses { _ = try prepare() }
    reader.install(1, shared: 8)
    reader.install(2)
    other.install(0, shared: 8)
    other.install(1, shared: 8)
    let unowned = ProjectReader(nil)
    unowned.install(0)
    unowned.install(1)
    refuses { _ = try unowned.prepareRelease(scope: scope, batch: pair) }
    refuses { _ = try reader.prepareRelease(scope: wrong, batch: pair) }
    let ticket = try prepare()
    let oldMap = Witness(reader.mapping())
    let a = Witness(reader.slot(0))
    let b = Witness(reader.slot(1))
    let chat = Witness(reader.slot(2))
    precondition(oldMap.value != nil && a.value != nil && b.value != nil && chat.value != nil)
    refuses { try release(ticket) }  // owner has not agreed
    precondition(auth.approvals == 1)
    auth.allow = true
    refuses { try other.releaseBackground(scope: scope, batch: pair, ticket: ticket) }
    refuses { try reader.releaseBackground(scope: wrong, batch: pair, ticket: ticket) }
    for changed in [try batch(2), try batch(1, 17), try batch(1, 9, 7, 3)] {
        refuses { try reader.releaseBackground(scope: scope, batch: changed, ticket: ticket) }
    }
    precondition(auth.approvals == 1)
    auth.expected = try batch(2)
    refuses { try release(ticket) }  // authority now reports a different grant
    auth.expected = pair
    auth.expectPrefix = false
    refuses { try release(ticket) }
    auth.expectPrefix = true
    auth.during = { throw CancellationError() }
    refuses { try release(ticket) }
    precondition(a.value != nil && b.value != nil && oldMap.value != nil && chat.value != nil)
    // No second writer or recursive release can enter during the owner decision.
    auth.during = {
        refuses { try reader.reset(scope: scope, agent: 2) }
        refuses { try release(ticket) }
    }
    try release(ticket)
    auth.during = nil
    precondition(a.value == nil && b.value == nil && oldMap.value == nil)
    precondition(reader.occupied == [2] && chat.value != nil && chat.value === reader.slot(2))
    refuses { try release(ticket) }
    // Recreate identical occupied slots and old grant labels. Identity must still fail.
    reader.install(0, shared: 8)
    reader.install(1, shared: 8)
    refuses { try release(ticket) }
    let replaced = try prepare()
    reader.install(1, shared: 8)
    refuses { try release(replaced) }
    let mapped = try prepare()
    reader.replaceMapping()
    refuses { try release(mapped) }
    let changedChat = try prepare()
    reader.install(2)
    refuses { try release(changedChat) }
    reader.install(2, shared: 8)
    refuses { _ = try prepare() }
    try reader.reset(scope: scope, agent: 2)
    let reset = try prepare()
    try reader.reset(scope: scope)
    reader.install(0, shared: 8)
    reader.install(1, shared: 8)
    refuses { try release(reset) }

    // One retained seed with a refused receiver and no foreground history.
    try reader.reset(scope: scope, agent: 1)
    let seed = try batch(1, 10, 3, nil)
    auth.expected = seed
    let hold = try reader.prepareRelease(scope: scope, batch: seed)
    try reader.releaseBackground(scope: scope, batch: seed, ticket: hold)
    precondition(reader.occupied.isEmpty && reader.mapping() == nil)
    // Private retry with B alone has no project mapping and cannot drop chat.
    reader.install(2)
    reader.install(1)
    let retry = try batch(1, 11, nil, 7)
    auth.expected = retry
    auth.expectPrefix = false
    let after = try reader.prepareRelease(scope: scope, batch: retry)
    try reader.releaseBackground(scope: scope, batch: retry, ticket: after)
    precondition(reader.occupied == [2] && reader.mapping() == nil)

    // Revocation during authorization must not mutate any stored field.
    auth.expected = pair
    auth.expectPrefix = true
    reader.install(0, shared: 8)
    reader.install(1, shared: 8)
    let revoke = try prepare()
    auth.during = { auth.revoke() }
    refuses { try release(revoke) }
    auth.during = nil
    refuses { _ = try prepare() }
    precondition(reader.occupied == [0,1,2] && reader.mapping() != nil)
    try reader.forget(scope: scope, remove: {})
    refuses { try release(revoke) }
    precondition(reader.occupied.isEmpty && reader.mapping() == nil)
    #if OS_PROJECT_LIVE
    let second = Authority()
    second.expected = pair
    second.allow = true
    let live = ProjectReader(second)
    live.install(0, shared: 8)
    live.install(1, shared: 8)
    let earlier = try live.prepareRelease(scope: scope, batch: pair)
    live.bind()
    refuses { try live.releaseBackground(scope: scope, batch: pair, ticket: earlier) }
    refuses { _ = try live.prepareRelease(scope: scope, batch: pair) }
    precondition(live.occupied == [0,1] && second.approvals == 0)
    #endif
}

try runFixture()
let cancellation = Task.detached {
    let auth = Authority()
    let pair = try batch()
    auth.expected = pair
    auth.allow = true
    let reader = ProjectReader(auth)
    reader.install(0, shared: 8)
    reader.install(1, shared: 8)
    let request = try reader.prepareRelease(scope: auth.scope, batch: pair)
    auth.during = { withUnsafeCurrentTask { $0?.cancel() } }
    do {
        try reader.releaseBackground(scope: auth.scope, batch: pair, ticket: request)
        fatalError("canceled release")
    } catch is CancellationError { }
    auth.during = nil
    precondition(Task.isCancelled && reader.occupied == [0,1] && reader.mapping() != nil)
}
try await cancellation.value
#if OS_PROJECT_LIVE
print("unbound and bound passed")
#else
print("unbound passed")
#endif
