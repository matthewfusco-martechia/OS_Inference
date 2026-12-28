#if OS_PROJECT_DYNAMIC
import Foundation

// Serial-lane diagnostics. No live state, borrowed pointer or continuation
// crosses to the producer, a public API or the evidence stream.
final class DynamicTrace {
    var requested, drained: Int?
    var requestTime, drainTime, resumeTime, completed: UInt64?
    #if OS_PROJECT_WARM
    let ring = WarmTrace()
    #endif

    func request(_ ordinal: Int) -> Bool {
        requested = ordinal
        requestTime = DispatchTime.now().uptimeNanoseconds
        return true
    }

    func drain(request: Int, delivered: Int, resumable: Bool, count: Int,
               continuing: Bool, limit: Int) throws {
        #if OS_PROJECT_WARM
        let depth = ring.depth
        #else
        let depth = 2
        #endif
        guard drained == nil, request == (requested ?? 0), delivered == count,
              (1...limit).contains(delivered),
              request == 0 || delivered == (request == 1 ? 1 : request + depth - 1),
              resumable == (continuing && count < limit),
              !resumable || request > 0 else { throw LiveError.boundary }
        drained = delivered
        drainTime = DispatchTime.now().uptimeNanoseconds
    }
}

// A single synchronous native call. Declining the after-drain hook prevents
// any resume. Propagate Swift errors only once the native stack is clear.
final class DynamicBridge {
    let sink: TokenSink
    let request: (Int) -> Bool
    let drain: (Int, Int, Bool) throws -> Void
    private(set) var error: Error?

    init(_ sink: TokenSink, request: @escaping (Int) -> Bool,
         drain: @escaping (Int, Int, Bool) throws -> Void) {
        self.sink = sink
        self.request = request
        self.drain = drain
    }
    func after(_ requested: Int, _ delivered: Int, _ resume: Bool) -> Bool {
        do {
            try drain(requested, delivered, resume)
            return true
        } catch {
            self.error = error
            return false
        }
    }
}
#endif
