// OscillaRuntime (package-internal): the token ledger and the per-turn reuse planner (EXP-0017 B1, ADR 0003).
// Pure Swift on purpose: no MLX import, so `swift test --filter OscillaRuntimeTests` builds and runs
// on a host without Metal. The MLX side (OscillaSDK) applies the plans and reports cache offsets.

/// Length of the longest common prefix of two token sequences.
package func longestCommonPrefix(_ a: [Int], _ b: [Int]) -> Int {
    var n = 0
    let limit = Swift.min(a.count, b.count)
    while n < limit && a[n] == b[n] { n += 1 }
    return n
}

/// Why a plan discards the cache.
package enum RebuildReason: Sendable, Equatable {
    case ledgerMismatch(ledger: Int, cacheOffset: Int)
    case emptyPrompt
    case trimBeyondLimit(trim: Int, limit: Int)
    case noCommonPrefix
    case trimFailed(applied: Int, requested: Int)
}

/// What to do with the KV cache before prefilling a newly rendered prompt.
package struct TurnPlan: Sendable, Equatable {
    /// Tokens of the prompt the cache already holds after the trim. 0 on rebuild.
    package var reusedTokens: Int
    /// Positions to trim from the end of the cache (0 when nothing to trim or on rebuild).
    package var trimCount: Int
    /// Discard the cache and prefill the whole prompt.
    package var rebuild: Bool
    /// Why a rebuild was chosen.
    package var rebuildReason: RebuildReason?

    package init(
        reusedTokens: Int, trimCount: Int, rebuild: Bool, rebuildReason: RebuildReason? = nil
    ) {
        self.reusedTokens = reusedTokens
        self.trimCount = trimCount
        self.rebuild = rebuild
        self.rebuildReason = rebuildReason
    }

    /// Tokens to prefill: `prompt[reusedTokens...]`.
    package func prefillCount(promptCount: Int) -> Int { promptCount - reusedTokens }
}

/// Outcome of reconciling the ledger with the cache after a generation.
package enum Reconciliation: Sendable, Equatable {
    /// The cache holds exactly prompt + `committed` generated tokens; trim `excess` more
    /// positions the generator fed but never reported.
    case aligned(committed: Int, excess: Int)
    /// The cache length cannot be explained by prompt + recorded tokens; the ledger is cleared and
    /// the next turn rebuilds.
    case invalid(reason: String)
}

/// The exact token IDs the main KV cache holds, in order.
///
/// Invariant (checked by the engine after every mutation): `tokens.count == cache offset`.
package struct TokenLedger: Sendable, Equatable {
    package private(set) var tokens: [Int]

    package init(tokens: [Int] = []) { self.tokens = tokens }

    package var count: Int { tokens.count }

    /// Plan the next turn.
    /// - Parameters:
    ///   - prompt: the full rendered prompt (token IDs).
    ///   - cacheOffset: the cache's actual length; a mismatch with the ledger forces a rebuild.
    ///   - maxTrimCount: how far the cache can rewind exactly (KVCacheSimple: its offset).
    package func plan(prompt: [Int], cacheOffset: Int, maxTrimCount: Int) -> TurnPlan {
        if cacheOffset == 0 {
            return TurnPlan(reusedTokens: 0, trimCount: 0, rebuild: false, rebuildReason: nil)
        }
        guard cacheOffset == tokens.count else {
            return TurnPlan(
                reusedTokens: 0, trimCount: 0, rebuild: true,
                rebuildReason: .ledgerMismatch(ledger: tokens.count, cacheOffset: cacheOffset))
        }
        guard !prompt.isEmpty else {
            return TurnPlan(reusedTokens: 0, trimCount: 0, rebuild: true, rebuildReason: .emptyPrompt)
        }
        // At least one prompt token must be prefilled to produce the first logits.
        let reused = Swift.min(longestCommonPrefix(prompt, tokens), prompt.count - 1)
        let trim = tokens.count - reused
        if trim > maxTrimCount {
            return TurnPlan(
                reusedTokens: 0, trimCount: 0, rebuild: true,
                rebuildReason: .trimBeyondLimit(trim: trim, limit: maxTrimCount))
        }
        if reused == 0 {
            return TurnPlan(reusedTokens: 0, trimCount: 0, rebuild: true, rebuildReason: .noCommonPrefix)
        }
        return TurnPlan(reusedTokens: reused, trimCount: trim, rebuild: false, rebuildReason: nil)
    }

    /// Record that the plan was applied: the cache now holds `prompt[..<plan.reusedTokens]`.
    package mutating func applied(_ plan: TurnPlan, prompt: [Int]) {
        tokens = Array(prompt.prefix(plan.reusedTokens))
    }

    /// Reconcile after a generation (complete, stopped or cancelled).
    ///
    /// Every token the iterator returned was fed to the model before it was returned
    /// (TokenIterator.next() builds the step for the previous token, then returns it), so normally
    /// `cacheOffset == prompt.count + recorded.count`. A cache longer than that holds tokens fed but
    /// never reported (excess, trimmed by the caller); a shorter one commits only what it holds.
    package mutating func reconcile(prompt: [Int], recorded: [Int], cacheOffset: Int)
        -> Reconciliation
    {
        let generated = cacheOffset - prompt.count
        guard generated >= 0 else {
            tokens = []
            return .invalid(reason: "cache offset \(cacheOffset) < prompt \(prompt.count)")
        }
        let committed = Swift.min(generated, recorded.count)
        tokens = prompt + recorded.prefix(committed)
        return .aligned(committed: committed, excess: generated - committed)
    }

    /// Drop the ledger (the cache is being discarded).
    package mutating func clear() { tokens = [] }
}
