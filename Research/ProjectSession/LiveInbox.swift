#if OS_PROJECT_LIVE
import Foundation

// The host retains the inbox and provisions capabilities only after checking
// the caller. Scope strings alone cannot submit work. Each reader owns a
// different key, and a revoked grant cannot be revived by reissuing its slot.
private final class LiveKey: Sendable {}
final class LiveGrant: Sendable {
    fileprivate let key: LiveKey
    let slot: Int
    fileprivate init(_ key: LiveKey, _ slot: Int) { self.key = key; self.slot = slot }
}

enum LiveStatus: String, Sendable {
    case queued, running, served, denied, deferred, cancelled, failed
    var terminal: Bool { self != .queued && self != .running }
}
struct LivePoll: Sendable, Equatable {
    let rows, layer: Int   // layer zero is the final post-drain opportunity
    let time: UInt64
}
struct LiveSnapshot: Sendable {
    let status: LiveStatus
    let received: UInt64
    let begin, finished: UInt64?
    let ids: [UInt32]
    let times: [UInt64]
}

// These narrow handles, never the inbox itself, can cross to clients. A
// sender cannot schedule background work, grant another slot or read it.
struct LiveSender: Sendable {
    fileprivate let inbox: LiveInbox
    fileprivate let grant: LiveGrant
    func submit(_ prompt: [UInt32], limit: Int, stops: Set<UInt32> = []) -> LiveReceipt {
        LiveReceipt(inbox: inbox, job: inbox.submit(grant, prompt, limit: limit, stops: stops))
    }
}
struct LiveReceipt: Sendable {
    fileprivate let inbox: LiveInbox
    fileprivate let job: LiveJob
    var status: LiveStatus { inbox.snapshot(job)?.status ?? .denied }
    var delivered: [UInt32] { inbox.clientTokens(job) }
    func cancel() -> Bool { inbox.cancel(job) }
    func failConsumer() -> Bool { inbox.consumerFailed(job) }
}

// All mutable fields below belong to the originating inbox's one mutex.
// The reader alone owns inference and the actual cache, on its serial lane.
final class LiveJob: @unchecked Sendable {
    fileprivate let key: LiveKey
    fileprivate let grant: LiveGrant
    let prompt: [UInt32]
    let limit, shareable: Int
    let stops: Set<UInt32>
    var slot: Int { grant.slot }
    fileprivate let received: UInt64
    fileprivate var begin, finished: UInt64?
    fileprivate var state: LiveStatus = .queued
    fileprivate var ids = [UInt32]()
    fileprivate var times = [UInt64]()
    #if OS_PROJECT_INTERACTIVE
    fileprivate var window: InteractiveWindow?
    #endif

    fileprivate init(_ key: LiveKey, _ grant: LiveGrant, _ ids: [UInt32],
                     _ limit: Int, _ cap: Int, _ stops: Set<UInt32>) {
        self.key = key
        self.grant = grant
        self.prompt = ids
        self.limit = limit
        self.shareable = cap
        self.stops = stops
        self.received = DispatchTime.now().uptimeNanoseconds
    }
}

// A single in-flight outer request, one waiting ticket, at most one pickup
// per outer request. A closed or occupied window returns immediately. There
// is no retry loop, implicit eviction, unbounded backlog or pending waiter
// after the outer lane returns. No user callback ever runs under the mutex.
final class LiveInbox: @unchecked Sendable {
    private let lock = NSLock()
    private let key = LiveKey()
    private let scope: String
    private let principals: [String]
    private let visible: [UInt32]
    private let vocab: UInt32
    private let context: Int
    private var grants = [Int: LiveGrant]()
    private var closed = false
    private var outer, waiting, child: LiveJob?
    private var accepting = false, opened = false
    private var nextLayer = 1, nextEnd = 0, width = 0
    #if OS_PROJECT_DYNAMIC
    private var awaitingPrompt = false
    #endif

    init?(scope: String, principals: [String], publicIDs: [UInt32], vocab: UInt32, context: Int) {
        guard !scope.isEmpty, !scope.utf8.contains(0), principals.count == 3,
              Set(principals).count == 3, principals.allSatisfy({ !$0.isEmpty && !$0.utf8.contains(0) }),
              vocab > 0, context > 0, context <= 131072, publicIDs.count < context,
              publicIDs.allSatisfy({ $0 < vocab }) else { return nil }
        self.scope = scope
        self.principals = principals
        visible = publicIDs
        self.vocab = vocab
        self.context = context
    }

    func issue(scope: String, principal: String, slot: Int) -> LiveGrant? {
        lock.withLock {
            guard !closed, self.scope.utf8.elementsEqual(scope.utf8), principals.indices.contains(slot),
                  principals[slot].utf8.elementsEqual(principal.utf8), grants[slot] == nil else { return nil }
            let grant = LiveGrant(key, slot)
            grants[slot] = grant
            return grant
        }
    }

    private func valid(_ grant: LiveGrant) -> Bool {
        !closed && grant.key === key && grants[grant.slot] === grant
    }

    func sender(_ grant: LiveGrant) -> LiveSender? {
        lock.withLock { valid(grant) && grant.slot == 2 ? LiveSender(inbox: self, grant: grant) : nil }
    }
    func receipt(_ job: LiveJob) -> LiveReceipt? {
        job.key === key ? LiveReceipt(inbox: self, job: job) : nil
    }
    func identify(_ receipt: LiveReceipt) -> LiveJob? { receipt.inbox === self ? receipt.job : nil }
    fileprivate func clientTokens(_ job: LiveJob) -> [UInt32] {
        lock.withLock { job.key === key && valid(job.grant) ? job.ids : [] }
    }

    private func finish(_ job: LiveJob, _ status: LiveStatus) {
        if job.state.terminal { return }
        job.state = status
        job.finished = DispatchTime.now().uptimeNanoseconds
        if waiting === job { waiting = nil }
        if outer === job {
            accepting = false
            #if OS_PROJECT_INTERACTIVE
            // An unadmitted or aborted operation will never signal its
            // ordinary trigger. Wake the producer without waiting on it.
            if status != .served { job.window?.abort() }
            #endif
            if let waiting { finish(waiting, .deferred) }
            if job.begin == nil { outer = nil }
        }
    }

    @discardableResult func revoke(_ grant: LiveGrant) -> Bool {
        lock.withLock {
            guard valid(grant) else { return false }
            grants.removeValue(forKey: grant.slot)
            for case let job? in [waiting, child, outer] where job.grant === grant { finish(job, .denied) }
            return true
        }
    }

    func close() {
        lock.withLock {
            closed = true
            grants.removeAll()
            for case let job? in [waiting, child, outer] { finish(job, .denied) }
        }
    }

    private func authorizedShape(_ grant: LiveGrant, _ prompt: [UInt32], _ limit: Int,
                                 _ share: Bool, _ stops: Set<UInt32>) -> Bool {
        guard grant.key === key, !prompt.isEmpty, prompt.count < context,
              (1...(context - prompt.count)).contains(limit),
              stops.count <= 16, stops.allSatisfy({ $0 < vocab }) else { return false }
        if grant.slot == 2 {
            guard !share, prompt.count <= 2048, limit <= 256 else { return false }
        } else if share {
            let n = prompt.count - 1
            guard prompt.count > 2048, !visible.isEmpty, visible.count <= n else { return false }
            let pieces = (n + 2047) / 2048
            guard visible.count % ((n + pieces - 1) / pieces) == 0, prompt.starts(with: visible) else { return false }
        }
        return prompt.allSatisfy { $0 < vocab }
    }

    // Only the trusted lane owner opens a direct turn. Foreground producers
    // submit to the existing window through submit(), never the reader.
    func prepare(_ grant: LiveGrant, _ prompt: [UInt32], limit: Int, share: Bool,
                 stops: Set<UInt32> = []) -> LiveJob {
        let shape = authorizedShape(grant, prompt, limit, share, stops)
        return lock.withLock {
            let job = LiveJob(key, grant, prompt, limit, share ? visible.count : 0, stops)
            if !shape || !valid(grant) { finish(job, .denied) }
            else if outer != nil { finish(job, .deferred) }
            else { outer = job }
            return job
        }
    }

    func submit(_ grant: LiveGrant, _ prompt: [UInt32], limit: Int,
                stops: Set<UInt32> = []) -> LiveJob {
        let shape = grant.slot == 2 && authorizedShape(grant, prompt, limit, false, stops)
        return lock.withLock {
            let job = LiveJob(key, grant, prompt, limit, 0, stops)
            if !shape || !valid(grant) { finish(job, .denied) }
            else if !accepting || waiting != nil { finish(job, .deferred) }
            else { waiting = job }
            return job
        }
    }

    // Accept only transitions that won the race against publication.
    @discardableResult func cancel(_ job: LiveJob) -> Bool { terminate(job, .cancelled) }
    @discardableResult func consumerFailed(_ job: LiveJob) -> Bool { terminate(job, .failed) }
    private func terminate(_ job: LiveJob, _ status: LiveStatus) -> Bool {
        lock.withLock {
            guard job.key === key, !job.state.terminal else { return false }
            finish(job, status)
            return true
        }
    }

    func snapshot(_ job: LiveJob) -> LiveSnapshot? {
        lock.withLock {
            guard job.key === key else { return nil }
            return LiveSnapshot(status: job.state, received: job.received,
                                begin: job.begin, finished: job.finished, ids: job.ids, times: job.times)
        }
    }

    func begin(_ job: LiveJob) -> Bool {
        lock.withLock {
            guard job.key === key, outer === job, job.state == .queued, valid(job.grant) else { return false }
            opened = false
            #if OS_PROJECT_DYNAMIC
            awaitingPrompt = false
            #endif
            job.state = .running
            job.begin = DispatchTime.now().uptimeNanoseconds
            return true
        }
    }

    private func active(_ job: LiveJob) -> Bool {
        job.key === key && (outer === job || child === job) && job.state == .running && valid(job.grant)
    }
    func running(_ job: LiveJob) -> Bool { lock.withLock { active(job) } }

    #if OS_PROJECT_RELIABLE
    var idle: Bool { lock.withLock { outer == nil && child == nil && waiting == nil && !accepting } }
    #endif

    #if OS_PROJECT_INTERACTIVE
    // Attach only to this authorized outer request. The one-way signal
    // contains no prompt or grant and never waits for its consumer.
    func attach(_ window: InteractiveWindow, to job: LiveJob) -> Bool {
        lock.withLock {
            guard outer === job, job.state == .queued, valid(job.grant), job.slot != 2,
                  job.window == nil, window.opened == nil else { return false }
            job.window = window
            return true
        }
    }
    #endif

    // Open only after the real planner admitted this operation. The window
    // starts at an authorized whole-chunk boundary for this precise prompt.
    func open(_ job: LiveJob, matched: Int, step: Int, reserved: UInt64) -> Bool {
        lock.withLock {
            guard active(job), outer === job, job.slot != 2, !opened, reserved > 0,
                  matched == 0 || matched == job.shareable else { return false }
            let n = job.prompt.count - 1
            let pieces = max(1, (n + 2047) / 2048)
            guard step == (n < 2048 ? 0 : (n + pieces - 1) / pieces) else { return false }
            width = step
            nextEnd = n == matched || step == 0 ? 0 : min(n, matched + step)
            nextLayer = 1
            opened = true
            accepting = true
            #if OS_PROJECT_INTERACTIVE
            job.window?.open()
            #endif
            return true
        }
    }

    func polling(_ job: LiveJob) -> Bool { lock.withLock { outer === job && accepting } }

    #if OS_PROJECT_DYNAMIC
    func requirePromptPoll(_ job: LiveJob) throws {
        try lock.withLock {
            guard active(job) else { throw CancellationError() }
            guard outer === job, accepting, opened, !awaitingPrompt, nextLayer == 1,
                  job.ids.isEmpty else { throw LiveError.boundary }
            awaitingPrompt = true
        }
    }

    // A hint only. Do not claim a ticket, run callbacks or enter MLX from
    // native decode. The terminal poll claims under the same mutex after
    // all native work has drained, including any outstanding prediction.
    func pendingForDrain(_ job: LiveJob) -> Bool {
        lock.withLock {
            active(job) && outer === job && accepting && !awaitingPrompt && nextEnd == 0 && waiting != nil
        }
    }
    #endif

    // Polling and submission are linearized together. A ticket submitted
    // immediately after an empty poll is eligible at the very next boundary.
    func poll(_ job: LiveJob, rows: Int, layer: Int) throws -> (LivePoll, LiveJob?) {
        try lock.withLock {
            guard outer === job, active(job), accepting else { throw CancellationError() }
            if layer == 0 {
                #if OS_PROJECT_DYNAMIC
                guard !awaitingPrompt else { throw LiveError.boundary }
                #endif
                guard nextEnd == 0, rows == job.prompt.count else { throw LiveError.boundary }
                accepting = false
            } else if layer == 40 {
                #if OS_PROJECT_DYNAMIC
                guard awaitingPrompt, nextEnd == 0, rows == job.prompt.count else { throw LiveError.boundary }
                awaitingPrompt = false
                #else
                throw LiveError.boundary
                #endif
            } else {
                guard rows > 0, rows == nextEnd, layer == nextLayer else { throw LiveError.boundary }
                if layer == 39 {
                    let n = job.prompt.count - 1
                    nextLayer = 1
                    nextEnd = rows == n ? 0 : min(n, rows + width)
                } else { nextLayer += 1 }
            }
            let time = DispatchTime.now().uptimeNanoseconds
            let event = LivePoll(rows: rows, layer: layer, time: time)
            guard let item = waiting else { return (event, nil) }
            waiting = nil
            accepting = false
            guard valid(item.grant), item.state == .queued else {
                finish(item, .denied)
                return (event, nil)
            }
            child = item
            item.state = .running
            item.begin = time
            return (event, item)
        }
    }

    func deliver(_ job: LiveJob, _ id: UInt32) -> Int? {
        lock.withLock {
            guard active(job), job.ids.count < job.limit, id < vocab,
                  job.ids.last.map({ !job.stops.contains($0) }) ?? true else { return nil }
            job.ids.append(id)
            job.times.append(DispatchTime.now().uptimeNanoseconds)
            return job.ids.count
        }
    }

    // The mutation consists only of replacing the cache references. The
    // caller retains displaced references through unlock. No MLX work here.
    func publish(_ job: LiveJob, _ mutation: () -> Void) throws {
        try lock.withLock {
            guard active(job) else { throw CancellationError() }
            guard !job.ids.isEmpty, job.ids.count == job.limit || job.stops.contains(job.ids.last!),
                  outer !== job || ((opened || job.slot == 2) && !accepting && child == nil) else {
                throw LiveError.boundary
            }
            mutation()
            finish(job, .served)
        }
    }

    // Called on the serial lane after generation and native drain, including
    // every throwing exit. Failed attempts cannot leave an open window.
    func release(_ job: LiveJob, fallback: LiveStatus) {
        lock.withLock {
            guard job.key === key && (outer === job || child === job) else { return }
            if !job.state.terminal { finish(job, fallback == .deferred ? .deferred : .failed) }
            if child === job { child = nil }
            if outer === job {
                // The one synchronous lane has returned from any nested
                // call. A remaining child was claimed by poll(), but the
                // observer or a guard threw before its own release scope.
                // Preserve a cancellation or denial that won the race.
                if let orphan = child {
                    finish(orphan, .failed)
                    child = nil
                }
                outer = nil
                accepting = false
            }
        }
    }
}

enum LiveError: Error { case boundary, unbound }
#endif
