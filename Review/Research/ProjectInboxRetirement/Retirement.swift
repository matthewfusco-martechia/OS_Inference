// Appended only to the data-free experiment. No receipt, prompt or cache
// payload is retained by a ticket or by the publication ledger.
#if OS_PROJECT_INBOX_RETIREMENT
final class Publication: Sendable {}

extension LiveInbox {
    // Called only under this inbox's mutex. idle alone is also true after
    // close, and revoke/reissue can happen without a reader-state write.
    private func requireCurrent(_ proofs: [Publication]) throws {
        guard !closed, outer == nil, child == nil, waiting == nil, !accepting,
              proofs.count == 3, published.count == 3 else { throw LiveError.unbound }
        for (slot, proof) in proofs.enumerated() {
            guard let (stamp, grant) = published[slot], stamp === proof,
                  grant.slot == slot, valid(grant) else { throw LiveError.unbound }
        }
    }

    func acknowledged(_ receipts: [LiveReceipt]) throws -> [Publication] {
        try lock.withLock {
            // Check the originating inbox before reading mutable job fields.
            guard receipts.count == 3, receipts.allSatisfy({
                $0.inbox === self && $0.job.state == .served
            }) else { throw LiveError.unbound }
            let proofs = receipts.map { $0.job.stamp }
            try requireCurrent(proofs)
            return proofs
        }
    }

    // A separate key with exactly the same authorized inputs. No old grant
    // becomes a grant on this route. The replacement is not yet exposed.
    func successor(owner: String, ids: [UInt32]) throws -> LiveInbox {
        guard scope.utf8.elementsEqual(owner.utf8), !visible.isEmpty, visible == ids,
              let fresh = LiveInbox(scope: scope, principals: principals, publicIDs: visible,
                                    vocab: vocab, context: context) else { throw LiveError.unbound }
        return fresh
    }

    func retire(_ proofs: [Publication]) throws {
        try lock.withLock {
            try requireCurrent(proofs)
            try Task.checkCancellation()
            // Linearization point. No callback, release of cache objects or
            // other potentially failing work inside this critical section.
            closed = true
            grants.removeAll()
            published.removeAll()
        }
    }
}

// The trusted host must link the exact acknowledged deliveries to its own
// current batch and explicitly permit the same private principal to retain T.
protocol RetirementAuthority: BackgroundReleaseAuthority {
    func approveCarry(_ batch: BackgroundBatch, delivered: [Publication]) throws -> Bool
}

struct Retirement {
    fileprivate let epoch: BackgroundEpoch
    fileprivate let batch: BackgroundBatch
    fileprivate let proofs: [Publication]
}

extension ProjectReader {
    private func boundPair(_ batch: BackgroundBatch) throws
        -> (any RetirementAuthority, LiveInbox, ProjectMapping) {
        guard !removal.revoked, let inbox = liveInbox, let map = project,
              map.scope.utf8.elementsEqual(owner.utf8),
              branches[0]?.prefixUsed == map.ids.count,
              branches[1]?.prefixUsed == map.ids.count, branches[2]?.prefixUsed == 0,
              let authority = try releaseAuthority(batch) as? any RetirementAuthority
        else { throw LiveError.unbound }
        return (authority, inbox, map)
    }

    func prepareRetirement(scope: String, batch: BackgroundBatch,
                           delivered: [LiveReceipt]) throws -> Retirement {
        try claimLane(scope)
        defer { lane.unlock() }
        let (_, inbox, _) = try boundPair(batch)
        return Retirement(epoch: backgroundEpoch, batch: batch,
                          proofs: try inbox.acknowledged(delivered))
    }

    // Lane first, inbox mutex second. Host authority changes are serialized
    // on the lane. A sender, close or grant revocation can race the approval.
    func rotate(scope: String, ticket: Retirement) throws -> LiveInbox {
        try claimLane(scope)
        defer { lane.unlock() }
        guard ticket.epoch === backgroundEpoch else { throw LiveError.unbound }
        let (authority, inbox, map) = try boundPair(ticket.batch)
        let fresh = try inbox.successor(owner: owner, ids: map.ids)
        guard try authority.approveRelease(ticket.batch, hasPrefix: true),
              try authority.approveCarry(ticket.batch, delivered: ticket.proofs)
        else { throw ProjectAccessError.mismatched }
        try authority.requireActive(owner: owner)
        try inbox.retire(ticket.proofs)
        // No nil binding, callback or throwing path after retirement.
        liveInbox = fresh
        branches[0] = nil
        branches[1] = nil
        project = nil
        return fresh
    }
}
#endif
