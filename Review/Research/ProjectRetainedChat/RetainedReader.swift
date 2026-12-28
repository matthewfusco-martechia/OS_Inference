// Appended only to the isolated, unbound combined reader.
#if OS_PROJECT_RETAINED_CHAT && OS_PROJECT_COMBINED && OS_PROJECT_BACKGROUND_RELEASE
protocol RetainedAuthorization: BackgroundReleaseAuthority {
    func allowNext(_ prior: BackgroundBatch, next: BackgroundBatch, ordinal: Int,
                   prompt: [UInt32], oldDigest: String) throws -> Bool
    func allowReplacement(_ next: BackgroundBatch, prompt: [UInt32]) throws -> Bool
}

// Never sent outside this synchronous host or used for inference by itself.
struct RetainedPermit {
    fileprivate let epoch: BackgroundEpoch
    fileprivate let prior: BackgroundBatch
}

extension ProjectReader {
    private var independentChat: Bool {
        guard let chat = branches[2] else { return false }
        return project == nil && branches.count == 1 && chat.prefixUsed == 0 &&
               chat.capacity == 512 && chat.privateRows == 128 + 64 - 1
    }

    // Called at the end of the successful release, under the same reader lock.
    private func retainedAfterRelease(_ ticket: BackgroundRelease) {
        if authorization is any RetainedAuthorization, independentChat, ticket.hasPrefix,
           ticket.batch.a != nil, ticket.batch.b != nil {
            retainedReady = RetainedPermit(epoch: backgroundEpoch, prior: ticket.batch)
        }
    }

    func retainedPermit(scope: String) throws -> RetainedPermit {
        try enter(scope)
        defer { lane.unlock() }
        guard let authority = authorization as? any RetainedAuthorization,
              let permit = retainedReady, permit.epoch === backgroundEpoch, independentChat else {
            throw ProjectAccessError.mismatched
        }
        try authority.requireActive(owner: owner)
        return permit
    }

    private func retainedDigest() throws -> String {
        guard let chat = branches[2] else { throw ProjectAccessError.mismatched }
        return try chat.digest(nil)
    }

    // One authenticated host, serialized without suspension from grant validation
    // through publication or unwind. Do not permit replay after a cancelled start.
    func generateRetained(_ prompt: [UInt32], scope: String, permit: RetainedPermit,
                          next: BackgroundBatch, job: CombinedOffer,
                          cancelled: @escaping () -> Bool,
                          onToken: @escaping (UInt32) -> Bool) throws -> ProjectUsage {
        try enter(scope)
        defer { lane.unlock() }
        guard let authority = authorization as? any RetainedAuthorization,
              retainedActive == nil, let issued = retainedReady,
              issued.epoch === permit.epoch, permit.epoch === backgroundEpoch,
              issued.prior == permit.prior, permit.prior.grant == next.grant,
              next.batch > permit.prior.batch, let a = next.a, let b = next.b,
              a != permit.prior.a, a != permit.prior.b, b != permit.prior.a, b != permit.prior.b,
              independentChat, cacheBudget == 2560 << 20,
              prompt.count == 8192, job.ordinal == 0 || job.ordinal == 8 else {
            throw ProjectAccessError.mismatched
        }
        try authority.requireActive(owner: owner)
        guard try authority.allowNext(permit.prior, next: next, ordinal: job.ordinal,
                                      prompt: prompt, oldDigest: retainedDigest())
        else { throw ProjectAccessError.mismatched }
        try authority.requireActive(owner: owner)
        retainedReady = nil
        retainedActive = (permit, next)
        defer { retainedActive = nil }
        return try generateLocked(prompt, scope: scope, agent: 0, shareable: 6144,
                                  limit: 64, reuse: true, audit: true, cancelled: cancelled,
                                  serviceChat: .combined(job), onToken: onToken)
    }

    private func retainedBoundary() -> Bool {
        guard let active = retainedActive else { return branches.isEmpty }
        return active.permit.epoch === backgroundEpoch && independentChat
    }

    private func checkReplacement(_ child: ProjectChat) throws {
        guard let active = retainedActive else { return }
        guard let authority = authorization as? any RetainedAuthorization,
              child.prompt.count == 128, retainedBoundary() else { throw ProjectAccessError.mismatched }
        try authority.requireActive(owner: owner)
        guard try authority.allowReplacement(active.next, prompt: child.prompt)
        else { throw ProjectAccessError.mismatched }
        try authority.requireActive(owner: owner)
    }

    func retainedInventory(scope: String) throws -> (rows: Int, held: UInt64) {
        try enter(scope)
        defer { lane.unlock() }
        guard let authority = authorization as? any RetainedAuthorization, retainedActive == nil else {
            throw ProjectAccessError.mismatched
        }
        try authority.requireActive(owner: owner)
        let bytes = branches.values.reduce(project?.allocated ?? 0) { $0 + $1.capacity * tokenBytes }
        return (project?.ids.count ?? 0, UInt64(bytes))
    }
}
#endif
