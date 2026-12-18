// EXP-0033: stage timing for native time to first token. Each stage is an os_signpost interval (subsystem
// "com.oscilla.native", category "ttft"; visible in Instruments' os_signpost / Metal System Trace) and a wall-clock
// duration kept here so harnesses can report the split (BaselineBench native JSON: native_stage_<name>_s).
// Wall-clock durations are host time around the call; for GPU work they include the wait for completion only where
// the measured code itself waits (it never adds a wait).
import Foundation
import os

public enum NativeSignpost {
    public static let signposter = OSSignposter(subsystem: "com.oscilla.native", category: "ttft")
}

/// Named stage durations in seconds, in the order recorded. Thread-safe. Same-named stages are summed by `totals`.
public final class StageTimes: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(name: String, seconds: Double)] = []

    public init() {}

    /// Runs `body` inside a signpost interval named `name` and records its wall time.
    @discardableResult
    public func measure<T>(_ name: StaticString, _ body: () throws -> T) rethrows -> T {
        let sp = NativeSignpost.signposter
        let state = sp.beginInterval(name)
        let t0 = DispatchTime.now().uptimeNanoseconds
        defer {
            let dt = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1e9
            sp.endInterval(name, state)
            record("\(name)", dt)
        }
        return try body()
    }

    /// An open stage (for code that cannot be wrapped in a closure, e.g. initialisers assigning stored properties).
    public struct Interval {
        let name: StaticString
        let state: OSSignpostIntervalState
        let t0: UInt64
    }

    public func begin(_ name: StaticString) -> Interval {
        Interval(name: name, state: NativeSignpost.signposter.beginInterval(name), t0: DispatchTime.now().uptimeNanoseconds)
    }

    public func end(_ i: Interval) {
        let dt = Double(DispatchTime.now().uptimeNanoseconds - i.t0) / 1e9
        NativeSignpost.signposter.endInterval(i.name, i.state)
        record("\(i.name)", dt)
    }

    public func record(_ name: String, _ seconds: Double) {
        lock.lock()
        entries.append((name, seconds))
        lock.unlock()
    }

    /// All entries in order.
    public var all: [(name: String, seconds: Double)] {
        lock.lock()
        defer { lock.unlock() }
        return entries
    }

    /// Sum per stage name.
    public var totals: [String: Double] {
        var d: [String: Double] = [:]
        for e in all { d[e.name, default: 0] += e.seconds }
        return d
    }

    public func reset() {
        lock.lock()
        entries.removeAll()
        lock.unlock()
    }
}
