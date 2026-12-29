// Swift standard-library and Foundation fixture. No model, device or files.
private struct EngineError: Error { init(_ message: String) {} }
private struct FakeHandle { let config = (vocab: UInt32(151936), context: 131072) }
private final class ProjectBranch {
    let prefixUsed: Int
    init(_ rows: Int) { prefixUsed = rows }
}
private final class ProjectMapping {
    let scope: String
    let ids = [UInt32](repeating: 1, count: 6144)
    init(_ owner: String) { scope = owner }
}

private final class Authority: RetirementAuthority {
    let scope = "owner-\u{e9}"
    let directory = URL(fileURLWithPath: "/")
    let shards: [ProjectSource] = []
    var active = true
    var consent = true
    var expected = [Publication]()
    var during: (() throws -> Void)?
    func validate() throws { if !active { throw ProjectAccessError.revoked } }
    func revoke() { active = false }
    func archiveBinding() throws -> Data { throw LiveError.unbound }
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        consent && hasPrefix && batch.grant == 1 && batch.batch == 2 && batch.a == 3 && batch.b == 4
    }
    func approveCarry(_ batch: BackgroundBatch, delivered: [Publication]) throws -> Bool {
        try during?()
        return delivered.count == 3 && expected.count == 3 &&
               delivered.indices.allSatisfy { delivered[$0] === expected[$0] }
    }
}

package final class ProjectReader {
    private let handle = FakeHandle()
    private let owner: String
    private var liveInbox: LiveInbox?
// INJECT SYNC
// INJECT FIELDS
    fileprivate init(_ auth: Authority) { authorization = auth; owner = auth.scope }
// INJECT OPERATIONS
// INJECT BIND

    // Synthetic inference payload. Use the actual publication, reader and
    // inbox locks, including the final grant and cancellation checks.
    fileprivate func commit(_ job: LiveJob) throws {
        try claimLane(owner)
        defer { lane.unlock() }
        guard let inbox = liveInbox else { throw LiveError.unbound }
        let branch = ProjectBranch(job.shareable)
        let mapping = job.shareable > 0 ? ProjectMapping(owner) : nil
        try authorization?.requireActive(owner: owner)
        try inbox.publish(job) {
            if project == nil { project = mapping }
            branches[job.slot] = branch
        }
    }
    fileprivate var epoch: BackgroundEpoch { backgroundEpoch }
    fileprivate var route: LiveInbox? { liveInbox }
    fileprivate var chat: ProjectBranch? { branches[2] }
    fileprivate var chatOnly: Bool { project == nil && branches.count == 1 && chat?.prefixUsed == 0 }
}

private func refuses(_ f: () throws -> Void) {
    do { try f(); preconditionFailure("unexpected success") } catch { }
}

private final class Session {
    static let names = ["first", "second", "user"]
    static let prefix = [UInt32](repeating: 1, count: 6144)
    static let question = [UInt32](repeating: 13, count: 128)
    let auth: Authority
    let reader: ProjectReader
    let old: LiveInbox
    let grants: [LiveGrant]
    let batch: BackgroundBatch
    var receipts = [LiveReceipt]()

    init() throws {
        let host = Authority(), bound = ProjectReader(host)
        let gate = try bound.connectLive(scope: host.scope, principals: Self.names, publicIDs: Self.prefix)
        auth = host
        reader = bound
        old = gate
        grants = Self.names.indices.map { gate.issue(scope: host.scope, principal: Self.names[$0], slot: $0)! }
        batch = try BackgroundBatch(grant: 1, batch: 2, a: 3, b: 4)
        for slot in 0...2 { receipts.append(try serve(slot)) }
        host.expected = try gate.acknowledged(receipts)
    }

    func ticket() throws -> Retirement {
        try reader.prepareRetirement(scope: auth.scope, batch: batch, delivered: receipts)
    }
    func rotate(_ ticket: Retirement) throws -> LiveInbox {
        try reader.rotate(scope: auth.scope, ticket: ticket)
    }
    func start(_ box: LiveInbox, _ grant: LiveGrant) -> LiveJob {
        let slot = grant.slot
        let prompt = slot == 2 ? Self.question : Self.prefix + [UInt32](repeating: UInt32(2 + slot), count: 2048)
        let job = box.prepare(grant, prompt, limit: 1, share: slot != 2)
        precondition(box.begin(job))
        if slot != 2 {
            precondition(box.open(job, matched: slot == 0 ? 0 : 6144, step: 2048, reserved: 1))
        }
        return job
    }
    func finish(_ box: LiveInbox, _ job: LiveJob) throws -> LiveReceipt {
        precondition(box.deliver(job, 151645) == 1)
        try reader.commit(job)
        box.release(job, fallback: .failed)
        let receipt = box.receipt(job)!
        precondition(receipt.status == .served && receipt.delivered == [151645])
        return receipt
    }
    func serve(_ slot: Int) throws -> LiveReceipt {
        let job = start(old, grants[slot])
        if slot != 2 {
            try old.requirePromptPoll(job)
            for end in slot == 0 ? [2048, 4096, 6144, 8191] : [8191] {
                for layer in 1...39 { _ = try old.poll(job, rows: end, layer: layer) }
            }
            _ = try old.poll(job, rows: 8192, layer: 40)
            _ = try old.poll(job, rows: 8192, layer: 0)
        }
        return try finish(old, job)
    }
}

private func guardChecks() throws {
    let s = try Session(), other = try Session()
    let reader = s.reader, prior = reader.epoch, ticket = try s.ticket()
    refuses { _ = try reader.prepareRelease(scope: s.auth.scope, batch: s.batch) }
    refuses { _ = try other.rotate(ticket) }
    refuses { _ = try reader.rotate(scope: "owner-e\u{301}", ticket: ticket) }
    refuses { _ = try s.old.acknowledged([s.receipts[1], s.receipts[0], s.receipts[2]]) }
    refuses { _ = try s.old.acknowledged(other.receipts) }
    s.auth.consent = false
    refuses { _ = try s.rotate(ticket) }
    s.auth.consent = true
    s.auth.expected = other.auth.expected
    refuses { _ = try s.rotate(ticket) }
    s.auth.expected = try s.old.acknowledged(s.receipts)
    s.auth.during = { throw CancellationError() }
    refuses { _ = try s.rotate(ticket) }
    s.auth.during = nil
    let queued = s.old.prepare(s.grants[2], [3], limit: 1, share: false)
    refuses { _ = try s.rotate(ticket) }
    precondition(s.old.cancel(queued) && s.old.idle)
    precondition(reader.route === s.old && reader.epoch === prior)
    // Same principal, same prompt, same output, distinct publication.
    let replacement = try s.serve(2)
    precondition(reader.epoch !== prior && replacement.delivered == s.receipts[2].delivered)
    refuses { _ = try s.ticket() }
    s.receipts[2] = replacement
    s.auth.expected = try s.old.acknowledged(s.receipts)
    refuses { _ = try s.rotate(ticket) }
    let current = try s.ticket()
    s.old.close()
    precondition(s.old.idle)
    refuses { _ = try s.rotate(current) }
    let foreign = try other.ticket()
    other.auth.during = { [auth = other.auth] in auth.revoke() }
    refuses { _ = try other.rotate(foreign) }
    other.auth.during = nil
}

private func reissue() throws {
    for slot in 0...2 {
        let s = try Session(), before = s.reader.epoch, ticket = try s.ticket()
        let box = s.old, grant = s.grants[slot], scope = s.auth.scope
        var changed = false
        // Force the intervening revocation at the last owner callback,
        // after taking the state snapshot and before locking for retirement.
        s.auth.during = {
            precondition(box.revoke(grant))
            let issued = box.issue(scope: scope, principal: Session.names[slot], slot: slot)!
            precondition(issued !== grant)
            changed = true
        }
        refuses { _ = try s.rotate(ticket) }
        s.auth.during = nil
        precondition(changed && box.idle && s.reader.epoch === before && s.reader.route === box)
        precondition(s.receipts[slot].status == .served && s.receipts[slot].delivered.isEmpty)
        refuses { _ = try s.ticket() }
    }
}

// Use the detached production producer, controlling only the point at
// which it receives its one-way signal. No timing conclusions are drawn.
private final class Delayed {
    let window: InteractiveWindow
    let worker: InteractiveProducer
    init(_ sender: LiveSender) {
        let trigger = InteractiveWindow(.decode, 1)
        window = trigger
        trigger.open()
        worker = InteractiveProducer(sender, ids: Session.question, window: trigger)
    }
    func send() -> LiveReceipt {
        window.token(1)
        precondition(worker.finished(by: .now() + 5))
        let reply = worker.take(wait: false)!
        precondition(reply.separate && worker.take(wait: false) == nil)
        return reply.receipt
    }
}

private func delayedSender() throws {
    // Negative control. Reuse an idle inbox without rotating its keys.
    let control = try Session()
    let late = Delayed(control.old.sender(control.grants[2])!)
    let busy = control.start(control.old, control.grants[0])
    let stale = late.send()
    precondition(stale.status == .queued && stale.cancel())
    control.old.release(busy, fallback: .failed)

    let s = try Session(), ticket = try s.ticket()
    let delayed = Delayed(s.old.sender(s.grants[2])!)
    let chat = s.reader.chat!
    let fresh = try s.rotate(ticket)
    precondition(fresh !== s.old && s.reader.route === fresh && s.reader.chatOnly && s.reader.chat === chat)
    precondition(s.receipts.allSatisfy { $0.status == .served && $0.delivered.isEmpty && !$0.cancel() })
    refuses { _ = try s.rotate(ticket) }
    refuses { try s.reader.reset(scope: s.auth.scope) }
    precondition(s.old.issue(scope: s.auth.scope, principal: Session.names[2], slot: 2) == nil)
    precondition(fresh.sender(s.grants[2]) == nil)
    let grants = Session.names.indices.map {
        fresh.issue(scope: s.auth.scope, principal: Session.names[$0], slot: $0)!
    }
    // A cancelled replacement must leave the authorized old T intact.
    let cancelled = s.start(fresh, grants[2])
    precondition(fresh.deliver(cancelled, 9) == 1 && fresh.cancel(cancelled))
    refuses { try s.reader.commit(cancelled) }
    fresh.release(cancelled, fallback: .failed)
    precondition(s.reader.chatOnly && s.reader.chat === chat)
    let outer = s.start(fresh, grants[0])
    let rejected = delayed.send()
    precondition(rejected.status == .denied && rejected.delivered.isEmpty && !rejected.cancel())
    precondition(fresh.identify(rejected) == nil && s.old.snapshot(s.old.identify(rejected)!)?.begin == nil)
    precondition(s.old.snapshot(s.old.prepare(s.grants[2], [3], limit: 1, share: false))?.status == .denied)
    let good = Delayed(fresh.sender(grants[2])!).send()
    precondition(good.status == .queued)
    let (_, picked) = try fresh.poll(outer, rows: 2048, layer: 1)
    guard let picked, fresh.identify(good) === picked else { throw LiveError.boundary }
    _ = try s.finish(fresh, picked)
    _ = try s.finish(fresh, outer)
    precondition(good.status == .served && s.reader.chat !== chat && fresh.idle)
    try s.reader.forget(scope: s.auth.scope) {}
    precondition(good.delivered.isEmpty && fresh.sender(grants[2]) == nil && s.reader.chat == nil)
}

try guardChecks()
try reissue()
try delayedSender()
print("PASS baseline-queued retired-denied fresh-served reissue-refused epoch-checked")
