#if OS_PROJECT_INTERACTIVE
import Foundation

enum InteractiveMode: String, Sendable {
    case alone, deadline, decode

    func accepts(_ value: Int) -> Bool {
        switch self {
        case .alone: return value == 0
        case .deadline: return (0...120000).contains(value)
        case .decode: return (1...64).contains(value)
        }
    }
}

// One writer on the reader lane. The producer reads the immutable deadline
// only after the semaphore handoff. No data from either agent crosses it.
final class InteractiveWindow: @unchecked Sendable {
    let mode: InteractiveMode
    let value: Int
    private let notice = DispatchSemaphore(value: 0)
    private let interrupted = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var aborted = false
    private(set) var opened, signal, due: UInt64?
    private(set) var trigger = "direct"

    init(_ mode: InteractiveMode, _ value: Int) {
        precondition(mode.accepts(value))
        self.mode = mode
        self.value = value
    }

    func open() {
        precondition(opened == nil)
        let at = DispatchTime.now().uptimeNanoseconds
        opened = at
        if mode == .deadline { fire("deadline", due: at + UInt64(value) * 1_000_000) }
    }
    func token(_ ordinal: Int) {
        if mode == .decode && ordinal == value { fire("token") }
    }
    func end() {
        guard opened != nil else { abort(); return }
        guard !lock.withLock({ aborted }) else { return }
        if mode == .decode && signal == nil { fire("missed") }
    }
    // This may run under the inbox lock. Never wait for the sender or
    // call back into the inbox here. Wake either outstanding wait once.
    func abort() {
        let wake = lock.withLock {
            if aborted { return false }
            aborted = true
            return true
        }
        if wake {
            notice.signal()
            interrupted.signal()
        }
    }
    private func fire(_ cause: String, due deadline: UInt64? = nil) {
        precondition(signal == nil && opened != nil)
        trigger = cause
        due = deadline
        signal = DispatchTime.now().uptimeNanoseconds
        notice.signal()
    }
    fileprivate func wait() -> Bool {
        notice.wait()
        if lock.withLock({ aborted }) { return false }
        if let due {
            // The sole timed wait is on the independent producer. A delay
            // in scheduling it is retained in the actual submission time.
            if interrupted.wait(timeout: DispatchTime(uptimeNanoseconds: due)) == .success { return false }
        }
        return !lock.withLock { aborted }
    }
}

struct InteractiveReply: Sendable {
    let receipt: LiveReceipt
    let submitted, replied: UInt64
    let separate: Bool
}

// No access to MLX, the reader, either agent or a control rendezvous.
// The producer writes exactly once and publishes its reply via 'done'.
final class InteractiveProducer: @unchecked Sendable {
    private let done = DispatchGroup()
    private let window: InteractiveWindow
    private var consumed = false // reader lane only
    private var answer: InteractiveReply?
    static let stops: Set<UInt32> = [151643, 151645]

    init(_ sender: LiveSender, ids: [UInt32], window: InteractiveWindow) {
        precondition(window.mode != .alone)
        self.window = window
        let lane = ObjectIdentifier(Thread.current)
        done.enter()
        Thread.detachNewThread { [self] in
            defer { done.leave() }
            let other = ObjectIdentifier(Thread.current) != lane
            guard window.wait() else { return }
            let start = DispatchTime.now().uptimeNanoseconds
            let receipt = sender.submit(ids, limit: 64, stops: Self.stops)
            answer = InteractiveReply(receipt: receipt, submitted: start,
                                      replied: DispatchTime.now().uptimeNanoseconds, separate: other)
        }
    }

    // One nonblocking check between agents. Join only after both agents
    // returned if the check missed. No retry loop or dropped late request.
    func take(wait: Bool) -> InteractiveReply? {
        guard !consumed, done.wait(timeout: wait ? .distantFuture : .now()) == .success else { return nil }
        consumed = true
        return answer
    }

    // Only after the reader has unwound and released the inbox mutex.
    // May repeat after an earlier take. A send racing with the abort must
    // also reach a terminal disposition before this method returns.
    func abortAndJoin() {
        window.abort()
        done.wait()
        _ = answer?.receipt.cancel()
    }

    #if OS_PROJECT_RELIABLE
    func finished(by deadline: DispatchTime) -> Bool { done.wait(timeout: deadline) == .success }
    #endif
}
#endif
