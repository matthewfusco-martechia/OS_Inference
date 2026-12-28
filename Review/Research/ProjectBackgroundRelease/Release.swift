// Appended in the isolated reader experiment only. The ordinary reader is unchanged.
// The trusted host issues never-reused grant and batch identities and serializes
// authorization changes through the complete synchronous release call.
#if OS_PROJECT_BACKGROUND_RELEASE
package struct BackgroundBatch: Equatable {
    package let grant: UInt64
    package let batch: UInt64
    package let a, b: UInt64?
    package init(grant: UInt64, batch: UInt64, a: UInt64?, b: UInt64?) throws {
        guard grant != 0, batch != 0, a != 0, b != 0, a != b else {
            throw ProjectAccessError.mismatched
        }
        self.grant = grant
        self.batch = batch
        self.a = a
        self.b = b
    }
}

package protocol BackgroundReleaseAuthority: ProjectAuthorization {
    // Check that these are the CURRENT completed jobs occupying these exact slots,
    // the prefix belongs to this batch, and the owner explicitly agreed to drop
    // all background state. Do not treat a scope string as permission.
    func approveRelease(_ batch: BackgroundBatch, hasPrefix: Bool) throws -> Bool
}

fileprivate final class BackgroundEpoch {}
package struct BackgroundRelease {
    fileprivate let epoch: BackgroundEpoch
    fileprivate let batch: BackgroundBatch
    fileprivate let hasPrefix: Bool
}

extension ProjectReader {
    private func releaseAuthority(_ batch: BackgroundBatch) throws -> any BackgroundReleaseAuthority {
        guard let authority = authorization as? any BackgroundReleaseAuthority,
              (branches[0] != nil) == (batch.a != nil), (branches[1] != nil) == (batch.b != nil),
              branches.keys.allSatisfy({ (0...2).contains($0) }),
              (branches[2]?.prefixUsed ?? 0) == 0 else { throw ProjectAccessError.mismatched }
        try authority.requireActive(owner: owner)
        return authority
    }

    // Snapshot identity only. It owns no history, cache, model or token IDs.
    package func prepareRelease(scope: String, batch: BackgroundBatch) throws -> BackgroundRelease {
        try enter(scope)
        defer { lane.unlock() }
        _ = try releaseAuthority(batch)
        return BackgroundRelease(epoch: backgroundEpoch, batch: batch, hasPrefix: project != nil)
    }

    // The caller holds host authority for the entire operation. Do not use this
    // for a reader bound to a live inbox. enter() enforces that restriction.
    package func releaseBackground(scope: String, batch: BackgroundBatch, ticket: BackgroundRelease) throws {
        try enter(scope)
        defer { lane.unlock() }
        guard ticket.epoch === backgroundEpoch, ticket.batch == batch,
              ticket.hasPrefix == (project != nil) else { throw ProjectAccessError.mismatched }
        let authority = try releaseAuthority(batch)
        guard try authority.approveRelease(batch, hasPrefix: ticket.hasPrefix) else {
            throw ProjectAccessError.mismatched
        }
        try authority.requireActive(owner: owner)
        // Nothing below can fail or invoke a host approval callback.
        branches[0] = nil
        branches[1] = nil
        project = nil
    }
}
#endif
