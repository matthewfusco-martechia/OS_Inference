// Build trace of a KV cache (T-0014, ADR 0004 amendment 1 point 1). Pure Swift, no MLX.
//
// The session records every forward call that extended the cache as (cache offset before, tokens fed).
// The trace answers "was this cache built by the same sequence of forward calls as that one?" without
// looking at any logits.
//
// Definitions:
// - `log`: every event in order, including trims and resets (diagnostic).
// - `effective`: the forward calls whose positions the cache still holds, in order. Equality of two
//   effective traces is the "same sequence of forward calls" test.
//   - A trim to length L drops calls that started at or after L.
//   - A call that straddles L is kept as a truncated entry [offset, fed, kept] (kept = L - offset).
//     Rows computed in a longer batch are not guaranteed to be bit-identical to rows computed in a
//     shorter one, so a truncated call never equals an untruncated call with the same kept length.
//   - A reset (cache rebuilt from zero) empties the trace.

package enum BuildTraceEvent: Sendable, Equatable {
    case forward(offsetBefore: Int, tokensFed: Int)
    case trim(newLength: Int)
    case reset
}

/// One forward call still represented in the cache.
package struct BuildTraceEntry: Sendable, Equatable {
    package var offsetBefore: Int
    package var tokensFed: Int
    /// Positions of this call still in the cache; equals `tokensFed` unless a trim cut the call.
    package var tokensKept: Int

    package var isTruncated: Bool { tokensKept != tokensFed }

    /// JSON form: [offset, fed] or, when truncated, [offset, fed, kept].
    package var json: [Int] {
        isTruncated ? [offsetBefore, tokensFed, tokensKept] : [offsetBefore, tokensFed]
    }
}

package struct BuildTrace: Sendable, Equatable {
    package private(set) var log: [BuildTraceEvent] = []
    package private(set) var effective: [BuildTraceEntry] = []

    package init() {}

    /// Cache length implied by the effective trace.
    package var length: Int { effective.last.map { $0.offsetBefore + $0.tokensKept } ?? 0 }

    package mutating func forward(offsetBefore: Int, tokensFed: Int) {
        guard tokensFed > 0 else { return }
        log.append(.forward(offsetBefore: offsetBefore, tokensFed: tokensFed))
        effective.append(
            BuildTraceEntry(offsetBefore: offsetBefore, tokensFed: tokensFed, tokensKept: tokensFed))
    }

    package mutating func trim(to newLength: Int) {
        log.append(.trim(newLength: newLength))
        effective.removeAll { $0.offsetBefore >= newLength }
        if var last = effective.last, last.offsetBefore + last.tokensKept > newLength {
            last.tokensKept = newLength - last.offsetBefore
            effective[effective.count - 1] = last
        }
    }

    package mutating func reset() {
        log.append(.reset)
        effective = []
    }

    /// JSON form of the effective trace.
    package var effectiveJSON: [[Int]] { effective.map(\.json) }

    /// JSON form of the full log: [offset, fed], ["trim", length] or ["reset"].
    package var logJSON: [[Any]] {
        log.map {
            switch $0 {
            case .forward(let o, let n): [o, n]
            case .trim(let l): ["trim", l]
            case .reset: ["reset"]
            }
        }
    }
}
