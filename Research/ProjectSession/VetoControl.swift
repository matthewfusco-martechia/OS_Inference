#if OS_PROJECT_VETO
import Foundation

enum VetoArm: String, Sendable {
    case old, recheck

    static let selected = Result { try parse(ProcessInfo.processInfo.environment, CommandLine.arguments) }

    static func parse(_ env: [String: String], _ args: [String]) throws -> VetoArm {
        guard args.count == 7, ["8192","32704"].contains(args[2]), args[3] == "interactive",
              (args[5] == "alone" && args[6] == "0") ||
                  (args[5] == "decode" && ["8","16"].contains(args[6])),
              try WarmMode.parse(env, command: args[3]) == .one,
              let choice = env["OS_PROJECT_VETO"], let arm = VetoArm(rawValue: choice)
        else { throw LiveError.boundary }
        return arm
    }
}

// The native decoder borrows storage from its owning synchronous reader
// call. Only ordinals, host clocks and command dispositions leave the lane.
final class VetoLog {
    private let capacity = 256
    private var buffer: UnsafeMutablePointer<OscVetoStep>?
    private var steps: [OscVetoStep]?
    private var attempted: UInt32 = 0, committed: UInt32 = 0, discarded: UInt32 = 0

    func bind(_ ptr: UnsafeMutablePointer<OscDynamicContext>, arm: VetoArm) {
        let records = UnsafeMutablePointer<OscVetoStep>.allocate(capacity: capacity)
        records.initialize(repeating: OscVetoStep(), count: capacity)
        buffer = records
        ptr.pointee.uptime_ns = { DispatchTime.now().uptimeNanoseconds }
        ptr.pointee.recheck = arm == .recheck && ptr.pointee.depth == 1 ? 1 : 0
        ptr.pointee.capacity = UInt32(capacity)
        ptr.pointee.attempts = records
    }

    func finish(_ ptr: UnsafeMutablePointer<OscDynamicContext>) {
        guard let buffer else { return }
        defer {
            buffer.deinitialize(count: capacity)
            buffer.deallocate()
            self.buffer = nil
        }
        let c = ptr.pointee
        guard c.attempts == buffer, c.capacity == UInt32(capacity),
              c.attempted <= c.capacity, c.committed <= c.attempted, c.discarded <= 1,
              c.committed + c.discarded == c.attempted,
              UInt64(c.committed) == UInt64(c.initial.submitted) + UInt64(c.resumed.submitted)
        else { return }
        attempted = c.attempted
        committed = c.committed
        discarded = c.discarded
        steps = Array(UnsafeBufferPointer(start: buffer, count: Int(c.attempted)))
    }

    func evidence() throws -> Evidence {
        guard let steps else { throw LiveError.boundary }
        let entries: [Evidence] = try steps.map { s in
            guard s.attempted_ns > 0, s.attempted_ns <= s.encoded_ns, s.encoded_ns <= s.resolved_ns,
                  s.resumed <= 1, s.rechecked <= 1, s.discarded <= s.rechecked,
                  s.resumed == 0 || s.rechecked == 0 else { throw LiveError.boundary }
            var entry: Evidence = ["ordinal": s.ordinal, "step": s.step, "resumed": s.resumed == 1,
                                   "rechecked": s.rechecked == 1,
                                   "attempt_ns": s.attempted_ns, "encoded_ns": s.encoded_ns]
            entry[s.discarded == 0 ? "committed_ns" : "discarded_ns"] = s.resolved_ns
            return entry
        }
        return ["attempted": attempted, "committed": committed, "discarded": discarded, "steps": entries]
    }
}
#endif
