// Compiled only in the synthetic distinct-chat host. The stager inserts
// two pinned arrays of 128 IDs, never an arbitrary prompt or user input.
private struct PrivateTest {
    let name, answer: String
    let digits: [UInt32]
    let fixture: Fixture

    init(_ name: String, _ answer: String, digits: [UInt32], ids: [UInt32], pin: String) {
        self.name = name
        self.answer = answer
        self.digits = digits
        fixture = Fixture(slot: 2, cap: 0, width: 0, prompt: ids, pin: pin)
    }

    func verify() throws {
        let prompt = fixture.prompt
        var data = try JSONSerialization.data(withJSONObject: prompt)
        data.append(10)
        guard prompt.count == 128, prompt.allSatisfy({ $0 < 151936 }),
              hex(Data(SHA256.hash(data: data))) == fixture.pin,
              digits.count == 6, Array(prompt[3..<9]) == digits,
              digits.allSatisfy({ (15...24).contains($0) }),
              digits.map({ String($0 - 15) }).joined() == answer else {
            throw EngineError("distinct_input")
        }
    }
}

private let privateTests: [PrivateTest] = [
    // PINNED DISTINCT INPUTS
]

private final class DistinctGrant: DistinctChatAuthorization {
    let lease: CheckpointLease
    let inputs: [Fixture]
    let ordinal: Int
    let prior, next: BackgroundBatch
    let direct: PrivateTest
    let fresh: Bool
    var completed = false, released = false, consent = false
    private(set) var approvals = 0
    private(set) var replacements = 0
    private(set) var expectedPrivateHistory = [UInt32]()
    private var directIssued = false
    private var pending: PrivateTest?
    private var seedDigest: String?

    init(_ lease: CheckpointLease, _ standard: [Fixture], _ mode: String) throws {
        self.lease = lease
        inputs = [standard[0], standard[1], privateTests[1].fixture]
        ordinal = mode == "layer" ? 0 : 8
        fresh = mode == "fresh-t0" || mode == "fresh-t1"
        direct = privateTests[mode == "fresh-t1" ? 1 : 0]
        prior = try BackgroundBatch(grant: 1, batch: 1, a: 1, b: 2)
        next = try BackgroundBatch(grant: 1, batch: 2, a: 3, b: 4)
    }

    var scope: String { lease.scope }
    var directory: URL { lease.directory }
    var shards: [ProjectSource] { lease.shards }
    func validate() throws { try lease.validate() }
    func archiveBinding() throws -> Data { try lease.archiveBinding() }
    func revoke() { lease.revoke() }

    // One direct grant for exactly the registered clean control or the
    // pre-release T0. The independent T1 grant can only be consumed below.
    func issueDirect() throws -> Fixture {
        try requireActive(owner: scope)
        guard !directIssued, !completed, !released, pending == nil,
              expectedPrivateHistory.isEmpty else { throw ProjectAccessError.mismatched }
        directIssued = true
        pending = direct
        return direct.fixture
    }

    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        try validate()
        approvals += 1
        return !fresh && completed && !released && batch == prior && hasPrefix &&
               seedDigest != nil && pending == nil && approvals == 1
    }
    func allowNext(_ prior: BackgroundBatch, next: BackgroundBatch, ordinal: Int,
                   prompt: [UInt32], oldDigest: String) throws -> Bool {
        try validate()
        return !fresh && released && consent && self.prior == prior && self.next == next &&
            ordinal == self.ordinal && prompt == inputs[0].prompt && oldDigest == seedDigest &&
            replacements == 0 && pending == nil
    }
    func allowReplacement(_ next: BackgroundBatch, prompt: [UInt32]) throws -> Bool {
        try validate()
        guard !fresh, released, consent, self.next == next, replacements == 0, pending == nil,
              seedDigest != nil, prompt == privateTests[1].fixture.prompt else { return false }
        replacements = 1
        pending = privateTests[1]
        return true
    }

    func verifyTurn(_ t: Turn, cancelledAt count: Int?, reader: ProjectReader) throws -> String {
        try requireActive(owner: scope)
        guard !t.forced else { throw EngineError("distinct_reply") }
        if t.fixture.slot != 2 {
            let ref = naturalReplies[t.fixture.slot]
            guard t.fixture.pin == ref.prompt, t.ids == Array(ref.ids.prefix(count ?? ref.ids.count))
            else { throw EngineError("Changed original agent answer") }
            return ref.name
        }
        guard let ticket = pending, !t.reuse, t.fixture.cap == 0,
              t.fixture.prompt == ticket.fixture.prompt, t.fixture.pin == ticket.fixture.pin,
              t.nested == (replacements == 1) else { throw ProjectAccessError.mismatched }
        if let count {
            guard count == 4, t.nested, t.visible != nil,
                  t.ids == Array(ticket.digits.prefix(4)),
                  reader.decode(t.ids) == String(ticket.answer.prefix(4))
            else { throw EngineError("distinct_reply") }
            pending = nil
        } else {
            guard t.ids.count == 7, t.visible != nil,
                  Array(t.ids.prefix(6)) == ticket.digits,
                  t.ids[6] == 151643 || t.ids[6] == 151645,
                  reader.decode(ticket.digits) == ticket.answer
            else { throw EngineError("distinct_reply") }
        }
        return ticket.name
    }

    func accept(_ t: Turn, _ u: ProjectUsage) throws {
        guard let hash = u.cacheSHA256 else { throw EngineError("distinct_state") }
        if t.fixture.slot != 2 {
            let ref = naturalReplies[t.fixture.slot]
            guard hash == ref.cache, u.activeTokens == ref.active
            else { throw EngineError("Changed original agent state") }
            return
        }
        guard let ticket = pending, hash.count == 64, u.activeTokens == 134,
              t.plan.budget.tail_bytes == UInt64(512 * rowBytes),
              u.prefixUsed == 0, u.reused == 0 else { throw EngineError("distinct_state") }
        if t.nested {
            guard let old = seedDigest, old != hash else { throw EngineError("distinct_state") }
        } else if !fresh {
            guard ticket.fixture.pin == privateTests[0].fixture.pin, seedDigest == nil
            else { throw ProjectAccessError.mismatched }
            seedDigest = hash
        }
        expectedPrivateHistory = ticket.fixture.prompt + t.ids
        pending = nil
    }
}
