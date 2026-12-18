// EXP-0051: drafters for long drafts (up to 63 drafted tokens per pass). Host-only, deterministic; the drafts change
// only how many tokens a verify pass emits, never which tokens (SpecDecoder header: every emitted token is the argmax
// of a row fed the greedy history).
//
//   lookup       EXP-0035 PromptLookupDrafter unchanged (n-gram n = 3 ... 2, most recent earlier occurrence of the
//                longest matching suffix, draft = the tokens that followed it, truncated at the end of the history).
//   lookup-long  the same anchor; the draft is the overlap copy (below), so it is not truncated at the history end.
//   map          an exact key of the last 12 tokens -> the most recent earlier end position e with a follower; the
//                draft is the overlap copy from e and the match length is counted back up to 64 tokens. Without a key
//                match: lookup-long.
// Overlap copy (LZ77-style): the k tokens after e, continued with period p = last - e past the end of the history
// (token i is tokens[e + 1 + i] while that index is <= last, else draft[i - p]). A loop of period p in the output is
// predicted for as many tokens as asked, instead of stopping after p tokens.
//
// Offline twin: experiments/EXP-0051/sim/ld_core.py (LongLookupDrafter, MapDrafter, overlap_copy); the unit tests
// check this file against fixed expectations computed by that model. Design and llama.cpp comparison:
// experiments/EXP-0051/PLAN.md, NOTES.md.
import Foundation

public enum SpecDrafterKind: String, Sendable, CaseIterable {
    case lookup
    case lookupLong = "lookup-long"
    case map
}

public struct NgramDrafter: Sendable {
    public let kind: SpecDrafterKind
    /// Key length of the map drafter (1 ... 16).
    public let mapKey: Int
    /// The map drafter counts its match length back up to this many tokens (the lookup drafters: 32).
    public let mapMatchCap: Int
    /// EXP-0051 revision 2: draft only on a long match. A proposal whose match length is below minMatch is dropped (no
    /// draft), as llama.cpp's long-key modes draft nothing without a 12- or 24-token match. 0 = off (default).
    public let minMatch: Int
    var lookup: PromptLookupDrafter
    /// Map drafter: last mapKey tokens ending at e (padded with .max) -> most recent such e with a follower.
    var map: [SIMD16<UInt32>: Int] = [:]

    public var tokens: [UInt32] { lookup.tokens }

    public init(
        kind: SpecDrafterKind, ngramMax: Int = 3, ngramMin: Int = 2, mapKey: Int = 12, mapMatchCap: Int = 64,
        minMatch: Int = 0
    ) {
        precondition(minMatch >= 0)
        self.minMatch = minMatch
        precondition(mapKey >= 1 && mapKey <= 16, "map key 1 ... 16 tokens")
        self.kind = kind
        self.mapKey = mapKey
        self.mapMatchCap = max(mapKey, mapMatchCap)
        lookup = PromptLookupDrafter(nMax: ngramMax, nMin: ngramMin)
    }

    private func keyAt(end e: Int) -> SIMD16<UInt32> {
        var k = SIMD16<UInt32>(repeating: .max)
        let t = lookup.tokens
        for i in 0 ..< mapKey { k[i] = t[e - i] }
        return k
    }

    public mutating func append(_ t: UInt32) {
        lookup.append(t)
        guard kind == .map else { return }
        let e = lookup.tokens.count - 2
        if e - mapKey + 1 >= 0 { map[keyAt(end: e)] = e }
    }

    public mutating func append<S: Sequence>(contentsOf s: S) where S.Element == UInt32 { for t in s { append(t) } }

    /// Up to k drafted tokens and the match length of their anchor (0 and [] without a draft).
    public func propose(k: Int) -> (draft: [UInt32], matchLength: Int) {
        let p = proposeAny(k: k)
        return p.matchLength >= minMatch ? p : ([], 0)
    }

    private func proposeAny(k: Int) -> (draft: [UInt32], matchLength: Int) {
        switch kind {
        case .lookup:
            return lookup.propose(k: k)
        case .lookupLong:
            return proposeLong(k: k)
        case .map:
            let t = lookup.tokens
            let last = t.count - 1
            guard k > 0, last >= 0 else { return ([], 0) }
            if last - mapKey + 1 >= 0, let e = map[keyAt(end: last)] {
                var m = mapKey
                while m < mapMatchCap && e - m >= 0 && t[e - m] == t[last - m] { m += 1 }
                return (Self.overlapCopy(t, end: e, k: k), m)
            }
            return proposeLong(k: k)
        }
    }

    private func proposeLong(k: Int) -> (draft: [UInt32], matchLength: Int) {
        guard k > 0, let a = lookup.anchor() else { return ([], 0) }
        return (Self.overlapCopy(lookup.tokens, end: a.end, k: k), a.matchLength)
    }

    /// k tokens after position e of t, continued with period last - e past the end (e < last).
    public static func overlapCopy(_ t: [UInt32], end e: Int, k: Int) -> [UInt32] {
        let last = t.count - 1
        precondition(e >= 0 && e < last, "anchor must have a follower")
        let p = last - e
        var out = [UInt32]()
        out.reserveCapacity(k)
        for i in 0 ..< k {
            let idx = e + 1 + i
            out.append(idx <= last ? t[idx] : out[i - p])
        }
        return out
    }
}
