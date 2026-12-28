// Offline only. fixture.py injects the real guards and substitutes the branch
// payloads, token producer, stream synchronization and authenticated identity.
struct EngineError: Error {
    let detail: String
    init(_ detail: String) { self.detail = detail }
}
enum MLX {
    enum Stream {
        struct Inert { func synchronize() {} }
        static let gpu = Inert()
    }
}
let tokenBytes = 46080
private struct FakeHandle {
    struct Config { let vocab: UInt32 = 151936 }
    let config = Config()
}
private final class ProjectMapping {
    let ids = [UInt32](repeating: 8, count: 6144)
    let allocated = 6144 * tokenBytes
}
private final class ProjectBranch {
    let prefixUsed, capacity, privateRows: Int
    let content: String
    init(_ content: String, _ shared: Int = 0) {
        self.content = content
        prefixUsed = shared
        capacity = shared == 0 ? 512 : 2560
        privateRows = content == "new" ? 134 : 191
    }
    func digest(_ mapping: ProjectMapping?) throws -> String { content }
}
package struct ProjectUsage {
    let prefixUsed = 0, reused = 0, sharedTokens = 0
}
// INJECT CHAT

final class TrialAuthority: RetainedAuthorization {
    let scope = "verified-owner"
    let directory = URL(fileURLWithPath: "/")
    let shards: [ProjectSource] = []
    var active = true, allow = true, foreground = true, revokeOnNext = false
    var approvals = 0, starts = 0, children = 0
    let prior = try! BackgroundBatch(grant: 1, batch: 1, a: 1, b: 2)
    let next = try! BackgroundBatch(grant: 1, batch: 2, a: 3, b: 4)
    func validate() throws {
        if !active { throw ProjectAccessError.revoked }
    }
    func archiveBinding() throws -> Data { Data([1]) }
    func revoke() { active = false }
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool {
        approvals += 1
        return batch == prior && hasPrefix
    }
    func allowNext(_ prior: BackgroundBatch, next: BackgroundBatch, ordinal: Int,
                   prompt: [UInt32], oldDigest: String) throws -> Bool {
        starts += 1
        if revokeOnNext { revoke() }
        return allow && prior == self.prior && next == self.next &&
               prompt == [UInt32](repeating: 8, count: 8192) && oldDigest == "old"
    }
    func allowReplacement(_ next: BackgroundBatch, prompt: [UInt32]) throws -> Bool {
        children += 1
        return foreground && next == self.next && prompt == [UInt32](repeating: 5, count: 128)
    }
}

package final class ProjectReader {
    private let handle = FakeHandle()
    private let owner: String
    private let cacheBudget: UInt64 = 2560 << 20
    // INJECT SYNC
    // INJECT FIELDS
    init(_ auth: TrialAuthority, old: String = "old") {
        authorization = auth
        owner = auth.scope
        project = ProjectMapping()
        branches = [0:ProjectBranch("A",6144), 1:ProjectBranch("B",6144), 2:ProjectBranch(old)]
    }
    // INJECT OPERATIONS
    var state: String {
        (project == nil ? "-" : "+") + (branches[0]?.content ?? "-") +
            (branches[1]?.content ?? "-") + (branches[2]?.content ?? "-")
    }
    func replaceChat() { branches[2] = ProjectBranch("old") }
    func replaceProject() { project = ProjectMapping() }
    func replaceSlot() { branches[1] = ProjectBranch("B",6144) }
    func sharedChat() { branches[2] = ProjectBranch("old",6144) }

    private func generateLocked(_ prompt: [UInt32], scope: String, agent: Int, shareable: Int,
                                limit: Int, reuse: Bool, audit: Bool, cancelled: @escaping () -> Bool,
                                serviceChat: ProjectService?, paused: UInt64 = 0,
                                onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        // INJECT CHECKPOINT
        try checkpoint()
        let reserved: UInt64 = 401080320
        // INJECT SERVICE
        if case .combined(let job) = serviceChat {
            precondition(agent == 0 && shareable == 6144 && limit == 64 && reuse && audit && paused == 0)
            for _ in 0..<job.ordinal { precondition(onToken(3)) }
            guard let chat = job.offer(job.ordinal == 0 ? 1 : 0, reserved) else {
                throw EngineError("no child")
            }
            try serve(chat, job: job)
            try checkpoint()
            precondition(onToken(6))
            project = ProjectMapping()
            branches[0] = ProjectBranch("A",6144)
        } else {
            precondition(agent == 2 && shareable == 0 && limit == 64 && !reuse && audit && paused == reserved)
            for _ in 0..<7 {
                try checkpoint()
                if !onToken(5) { break }
            }
            try checkpoint()
            if project == nil { project = nil }
            branches[2] = ProjectBranch("new")
        }
        return ProjectUsage()
    }
}
// INJECT RELEASE AND RETAINED

private func denied(_ operation: () throws -> Void) {
    do {
        try operation()
        fatalError("unexpectedly authorized")
    } catch ProjectAccessError.mismatched {
    } catch let e as EngineError where e.detail == "Unauthorized project scope" {
    } catch { fatalError("wrong rejection: \(error)") }
}

private final class Session {
    let auth = TrialAuthority()
    let reader: ProjectReader
    let permit: RetainedPermit
    var offers = 0, completions = 0, successes = 0, resumes = 0
    var child = 0, agent = 0, checks = 0
    var stopChat = false, stopAgent = false, stopEarly = false
    var foreignChild = false, wrongPrompt = false, wrongChild = false
    init(_ old: String = "old") throws {
        reader = ProjectReader(auth, old: old)
        let ticket = try reader.prepareRelease(scope: auth.scope, batch: auth.prior)
        try reader.releaseBackground(scope: auth.scope, batch: auth.prior, ticket: ticket)
        permit = try reader.retainedPermit(scope: auth.scope)
    }
    func invoke(_ ordinal: Int = 8, token: RetainedPermit? = nil,
                batch: BackgroundBatch? = nil, scope: String? = nil) throws {
        let job = CombinedOffer(ordinal: ordinal, offer: { [self] _,_ in
            offers += 1
            return ProjectChat(scope: foreignChild ? "unrelated" : auth.scope,
                prompt: [UInt32](repeating: wrongChild ? 0 : 5, count: 128), limit: 64, audit: true,
                cancelled: { [self] in stopChat && child == 4 },
                onToken: { [self] _ in child += 1; return !stopChat || child < 4 },
                completion: { [self] result in
                    completions += 1
                    switch result {
                    case .success: successes += 1
                    case .failure(let error): precondition(error is CancellationError)
                    }
                })
        }, resume: { [self] in resumes += 1 })
        let input = [UInt32](repeating: wrongPrompt ? 9 : 8, count: 8192)
        _ = try reader.generateRetained(input, scope: scope ?? auth.scope,
            permit: token ?? permit, next: batch ?? auth.next, job: job, cancelled: { [self] in
                checks += 1
                return stopEarly || (stopAgent && successes == 1)
            }, onToken: { [self] _ in agent += 1; return true })
    }
    func mustCancel() {
        do {
            try invoke()
            fatalError("missing parent cancellation")
        } catch is CancellationError {}
        catch { fatalError("wrong cancellation: \(error)") }
    }
}

private func test() throws {
    let s = try Session(), other = try Session()
    denied { try s.invoke(token: other.permit) }
    denied { try s.invoke(scope: "unrelated") }
    denied { try s.invoke(batch: s.auth.prior) }
    denied { try s.invoke(batch: BackgroundBatch(grant: 2, batch: 2, a: 3, b: 4)) }
    denied { try s.invoke(batch: BackgroundBatch(grant: 1, batch: 2, a: 1, b: 4)) }
    denied { try s.invoke(20) }
    precondition(s.auth.starts == 0 && s.reader.state == "---old")
    s.auth.allow = false
    denied { try s.invoke() }
    s.auth.allow = true
    s.wrongPrompt = true
    denied { try s.invoke() }
    s.wrongPrompt = false
    precondition(s.checks == 0 && s.offers == 0 && s.child == 0)
    try s.invoke()
    denied { try s.invoke() }
    precondition(s.agent == 9 && s.child == 7 && s.offers == 1 && s.resumes == 1 &&
                 s.successes == 1 && s.reader.state == "+A-new")
    try other.invoke(0)
    precondition(other.agent == 1 && other.reader.state == "+A-new")
    let wrong = try Session("different")
    denied { try wrong.invoke() }
    precondition(wrong.offers == 0)
    let equal = try Session()
    equal.reader.replaceChat()
    precondition(equal.reader.state == "---old")
    denied { try equal.invoke() }
    denied { _ = try equal.reader.retainedPermit(scope: equal.auth.scope) }
    let replacement = try Session()
    replacement.reader.replaceProject()
    denied { try replacement.invoke() }
    let stale = try Session()
    stale.reader.replaceSlot()
    denied { try stale.invoke() }
    let shared = TrialAuthority(), reader = ProjectReader(shared)
    reader.sharedChat()
    denied { _ = try reader.prepareRelease(scope: shared.scope, batch: shared.prior) }

    let cancel = try Session()
    cancel.stopChat = true
    try cancel.invoke()
    precondition(cancel.agent == 9 && cancel.child == 4 && cancel.completions == 1 &&
                 cancel.successes == 0 && cancel.resumes == 1 && cancel.reader.state == "+A-old")
    let parent = try Session()
    parent.stopAgent = true
    parent.mustCancel()
    precondition(parent.agent == 8 && parent.child == 7 && parent.successes == 1 &&
                 parent.resumes == 0 && parent.reader.state == "---new")
    let early = try Session()
    early.stopEarly = true
    early.mustCancel()
    early.stopEarly = false
    denied { try early.invoke() }
    precondition(early.agent == 0 && early.offers == 0 && early.reader.state == "---old")
    let rev = try Session()
    rev.auth.revokeOnNext = true
    do { try rev.invoke(); fatalError("replayed revoked grant") }
    catch ProjectAccessError.revoked {}
    precondition(rev.checks == 0 && rev.reader.state == "---old")
    for i in 0..<3 {
        let child = try Session()
        child.wrongChild = i == 0
        child.auth.foreground = i != 1
        child.foreignChild = i == 2
        do { try child.invoke(); fatalError("wrong child permitted") }
        catch ProjectAccessError.mismatched { precondition(i != 2) }
        catch let e as EngineError where e.detail == "Unauthorized combined ticket" { precondition(i == 2) }
        precondition(child.child == 0 && child.completions == 0 && child.resumes == 0 &&
                     child.reader.state == "---old")
        denied { try child.invoke() }
    }
}

try test()
print("retained guard fixture passed")
