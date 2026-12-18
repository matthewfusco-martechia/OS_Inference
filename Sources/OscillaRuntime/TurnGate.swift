// Turn ordering for a session (EXP-0017 B1 rev1, R3/R4). Pure Swift, no MLX.
//
// `respond` takes a ticket synchronously at call time (TicketDispenser), so turns run in call order
// (FIFO) regardless of when their Tasks get scheduled. Each turn waits for its ticket at the gate,
// runs, and then hands the gate to the next ticket. A turn whose own Task was cancelled while it
// waited still takes its place in line, does nothing, and passes the gate on, so cancelling one queued
// turn never affects another.
import Foundation

/// Issues increasing tickets; callable from any thread.
package final class TicketDispenser: @unchecked Sendable {
    private let lock = NSLock()
    private var next = 0
    package init() {}
    package func take() -> Int {
        lock.lock()
        defer { lock.unlock() }
        let t = next
        next += 1
        return t
    }
    /// Tickets issued so far.
    package var issued: Int {
        lock.lock()
        defer { lock.unlock() }
        return next
    }
}

/// Lets ticket N run only after tickets 0..<N have finished.
package actor TurnGate {
    private var nowServing = 0
    private var waiting: [Int: CheckedContinuation<Void, Never>] = [:]
    private var idleWaiters: [(upTo: Int, continuation: CheckedContinuation<Void, Never>)] = []

    package init() {}

    /// Suspends until `ticket` is the one being served. Not interrupted by cancellation: a cancelled
    /// turn still waits for its place, then must call `finish` (it is expected to do nothing).
    package func wait(for ticket: Int) async {
        if ticket == nowServing { return }
        await withCheckedContinuation { waiting[ticket] = $0 }
    }

    /// Marks `ticket` finished and admits the next one.
    package func finish(_ ticket: Int) {
        precondition(ticket == nowServing, "finish(\(ticket)) while serving \(nowServing)")
        nowServing += 1
        if let next = waiting.removeValue(forKey: nowServing) { next.resume() }
        let ready = idleWaiters.filter { $0.upTo <= nowServing }
        idleWaiters.removeAll { $0.upTo <= nowServing }
        for w in ready { w.continuation.resume() }
    }

    /// Suspends until every ticket below `upTo` has finished.
    package func waitUntilServed(upTo: Int) async {
        if nowServing >= upTo { return }
        await withCheckedContinuation { idleWaiters.append((upTo, $0)) }
    }

    package var served: Int { nowServing }
}
