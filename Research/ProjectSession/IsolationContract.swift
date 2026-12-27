import Foundation

// Disposable records for one full chunk, then one layer of the next chunk.
// No serialization or keys. The caller resets this mapping before inference.
private final class IsolationRecords: ProjectRecords {
    let recordScope: String
    let recordBinding: Data
    private let prefix: [UInt32]
    private(set) var reads = 0

    init(_ scope: String, _ binding: Data, _ prompt: [UInt32]) {
        recordScope = scope
        recordBinding = binding
        prefix = Array(prompt.prefix(4096))
    }

    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data? {
        guard reads <= 41, chunk == reads / 40, layer == reads % 40,
              ids.elementsEqual(prefix[(chunk * 2048)..<((chunk + 1) * 2048)]) else {
            throw EngineError("Unexpected synthetic restore request")
        }
        reads += 1
        return reads == 42 ? nil : Data(repeating: UInt8(reads), count: 2048 * 1152)
    }

    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ bytes: Data) throws {
        throw EngineError("Unexpected synthetic export")
    }
}

private func verifySealCancellation(_ reader: ProjectReader, _ lease: CheckpointLease,
                                    _ prompt: [UInt32]) async throws -> Int {
    let scope = lease.scope, binding = try lease.archiveBinding()
    let foreign = IsolationRecords(scope + "-foreign", binding, prompt)
    do {
        _ = try reader.restorePrefix(prompt, scope: scope, shareable: 6144, from: foreign)
        throw EngineError("Accepted records from another owner")
    } catch ProjectAccessError.mismatched {
        guard foreign.reads == 0 else { throw EngineError("Read before authorization") }
    }

    // Only the child is cancelled. The caller joins it before using the same
    // reader again, without a reset or lease replacement between attempts.
    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
            let records = IsolationRecords(scope, binding, prompt)
            var seals = 0
            do {
                _ = try reader.restorePrefix(prompt, scope: scope, shareable: 6144, from: records,
                                              afterSeal: {
                    seals += 1
                    withUnsafeCurrentTask { $0?.cancel() }
                })
                throw EngineError("Cancelled restore published a prefix")
            } catch is CancellationError {
                guard seals == 1, Task.isCancelled, records.reads == 42 else {
                    throw EngineError("Cancellation missed the seal boundary")
                }
            }
        }
        try await group.waitForAll()
    }

    // restorePrefix rejects any existing branch or prefix before reading.
    let retry = IsolationRecords(scope, binding, prompt)
    let restored = try reader.restorePrefix(prompt, scope: scope, shareable: 6144, from: retry)
    guard restored == 2048, retry.reads == 42 else { throw EngineError("Partial restore retry failed") }
    try reader.reset(scope: scope)
    return restored
}

// Probe.swift verifies the manifest and the four registered 8K token arrays.
func isolationContract(modelPath: URL, project: String, profile: String, baseline: [UInt32],
                       agentA: [UInt32], agentB: [UInt32], chat: [UInt32]) async throws -> [String: Any] {
    let prompts = [baseline, agentA, agentB, chat]
    let shared = 6144, limit = 64, active = 8192 + limit - 1
    guard project == "orchard",
          prompts.allSatisfy({ $0.count == 8192 && $0.prefix(shared) == baseline.prefix(shared) }),
          Set(prompts.map { Array($0.dropFirst(shared).dropLast()) }).count == 4 else {
        throw EngineError("Expected a common project and four different private histories")
    }
    let lease = try CheckpointLease(directory: modelPath, account: "synthetic",
                                    project: project, execution: profile)
    let scope = lease.scope
    let reader = try await ProjectReader(directory: modelPath, scope: scope, authorization: lease)
    let restored = try await verifySealCancellation(reader, lease, baseline)

    func run(_ prompt: [UInt32], slot: Int, reused: Int) throws -> (ids: [UInt32], hash: String) {
        var ids = [UInt32]()
        let result = try reader.generate(prompt, scope: scope, agent: slot, shareable: shared,
                                         limit: limit, audit: true) { ids.append($0); return true }
        guard ids.count == limit, result.generated == limit, result.activeTokens == active,
              result.reused == reused, result.prefixUsed == shared, result.sharedTokens == shared,
              let hash = result.cacheSHA256 else { throw EngineError("Invalid isolation control") }
        return (ids, hash)
    }

    func snapshot() throws -> [String] {
        try (0...2).map { slot in
            let state = try reader.auditBranch(scope: scope, agent: slot)
            guard state.activeTokens == active else { throw EngineError("Committed length changed") }
            return state.cacheSHA256
        }
    }

    let control = try run(baseline, slot: 0, reused: 0)
    let seeded = try [agentA, agentB, chat].enumerated().map { slot, prompt in
        try run(prompt, slot: slot, reused: shared).hash
    }
    guard Set(seeded + [control.hash]).count == 4, try snapshot() == seeded else {
        throw EngineError("Missing distinct committed branches")
    }

    func interrupt(prefill: Bool) throws -> (ids: [UInt32], hashes: [String]) {
        var boundaries = [Int](), ids = [UInt32](), stopped = false
        do {
            _ = try reader.generate(baseline, scope: scope, agent: 0, shareable: shared,
                                    limit: limit, audit: true, cancelled: { stopped },
                                    serviceChat: { completed in
                // This observes the actual evaluated private chunk before logits.
                // Any earlier callback would mean the shared chunks were replayed.
                boundaries.append(completed)
                stopped = prefill
                return nil
            }, onToken: { id in
                ids.append(id)
                if ids.count == 4 { stopped = true }
                return true
            })
            throw EngineError("Cancelled overwrite committed")
        } catch is CancellationError {
            guard stopped, !Task.isCancelled, boundaries == [8191],
                  ids == Array(control.ids.prefix(prefill ? 0 : 4)) else {
                throw EngineError("Unexpected cancellation boundary or emitted IDs")
            }
        }
        let after = try snapshot()
        guard after == seeded else { throw EngineError("Cancellation changed a retained branch") }
        return (ids, after)
    }

    let prefill = try interrupt(prefill: true)
    let decode = try interrupt(prefill: false)
    let retry = try run(baseline, slot: 0, reused: shared)
    let final = try snapshot()
    guard retry == control, final == [control.hash, seeded[1], seeded[2]] else {
        throw EngineError("Retry changed predictions, active KV or another slot")
    }
    return ["schema": 1, "contract": "seal-and-private-overwrite", "size": 8192,
            "foreign_rejected": true, "cancelled_after_seal": true, "restored_tokens": restored,
            "shared_tokens": shared, "active_tokens": active, "private_boundary": 8191,
            "control_ids": control.ids, "control_sha256": control.hash, "before_sha256": seeded,
            "prefill_ids": prefill.ids, "after_prefill_sha256": prefill.hashes,
            "decode_ids": decode.ids, "after_decode_sha256": decode.hashes,
            "retry_ids": retry.ids, "after_retry_sha256": final]
}
