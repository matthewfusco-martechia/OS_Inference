#if OS_PROJECT_WARM
import Foundation

enum WarmMode: String, Sendable {
    case one, two

    static let selection = Result {
        try parse(ProcessInfo.processInfo.environment, command: CommandLine.arguments.dropFirst(3).first)
    }

    static func parse(_ env: [String: String], command: String?) throws -> WarmMode? {
        if env["OS_PROJECT_WARM"] == nil && env["OS_PROJECT_WARM_RING"] == nil { return nil }
        guard command == "interactive", env["OS_PROJECT_COMBINED_ACK"] == "1",
              env["OS_PROJECT_WARM"] == "1", let value = env["OS_PROJECT_WARM_RING"],
              let mode = WarmMode(rawValue: value) else { throw LiveError.boundary }
        return mode
    }
}

// Strictly per-call. A warm binary still uses two entries unless the
// operator requested one and the final prompt poll left the window open.
final class WarmTrace {
    private(set) var depth = 2
    private var accepting: Bool?
    private var counts: (OscWarmSegment, OscWarmSegment)?
#if OS_PROJECT_VETO
    private let veto = VetoLog()
#endif

    func begin(_ bridge: DynamicBridge, accepting: Bool) throws -> UnsafeMutablePointer<OscDynamicContext> {
        guard self.accepting == nil else { throw LiveError.boundary }
        let selected = try WarmMode.selection.get()
#if OS_PROJECT_VETO
        let arm = try VetoArm.selected.get()
#endif
        self.accepting = accepting
        depth = accepting && selected == .one ? 1 : 2
        let input = UnsafeMutablePointer<OscDynamicContext>.allocate(capacity: 1)
        input.initialize(to: OscDynamicContext())
        input.pointee.receiver = Unmanaged.passUnretained(bridge).toOpaque()
        input.pointee.depth = UInt32(depth)
#if OS_PROJECT_VETO
        veto.bind(input, arm: arm)
#endif
        return input
    }

    func finish(_ context: UnsafeMutablePointer<OscDynamicContext>) {
#if OS_PROJECT_VETO
        veto.finish(context)
#endif
        counts = (context.pointee.initial, context.pointee.resumed)
        context.deinitialize(count: 1)
        context.deallocate()
    }

    func evidence(slot: Int) throws -> Evidence {
        guard let accepting, let counts else { throw LiveError.boundary }
        func part(_ s: OscWarmSegment) -> [String: UInt32] {
            ["submitted": s.submitted, "waited": s.waited, "max_inflight": s.max_inflight]
        }
        let result: Evidence = ["slot": slot, "accepting": accepting, "depth": depth,
                                "initial": part(counts.0), "resumed": part(counts.1)]
#if OS_PROJECT_VETO
        var measured = result
        measured["veto"] = try veto.evidence()
        return measured
#else
        return result
#endif
    }
}
#endif
