// Synthetic admission test. A small explicit KV ceiling reproduces pressure
// without requiring a long-context model invocation or a device-wide limit.
import Foundation

func admissionContract(modelPath: URL, scope: String, background: [UInt32],
                       ticket: [UInt32]) async throws -> [String: Any] {
    let row = 40 * 8 * 2 * (64 + 4 + 4)
    let ceiling = 5120 * row
    let work = Array(background.prefix(2050))
    guard work.count == 2050, ticket.count == 41 else { throw EngineError("Bad admission fixture") }
    let reader = try await ProjectReader(directory: modelPath, scope: scope, cacheBudget: UInt64(ceiling))
    var direct = [UInt32](), nested = [UInt32](), callbacks = 0, refusals = 0
    func deferred(_ slot: Int, _ ids: [UInt32], _ limit: Int, _ share: Int = 0) throws {
        do {
            _ = try reader.generate(ids, scope: scope, agent: slot, shareable: share,
                                    limit: limit, reuse: false) { _ in
                callbacks += 1
                return false
            }
            throw EngineError("Expected a memory deferral")
        } catch ProjectAccessError.deferForMemory {
            refusals += 1
        }
    }

    // An ordinary 2,050 + 2 request needs 2,560 rows plus the reserve of 2,560.
    // The independent 41-ID foreground request must be able to spend the reserve.
    let seed = try reader.generate(work, scope: scope, agent: 0, shareable: 0,
                                   limit: 2, audit: true) { _ in true }
    guard seed.allocatedBytes == 2560 * row, let seedHash = seed.cacheSHA256 else {
        throw EngineError("Unexpected background allocation")
    }
    try deferred(1, ticket, 2)
    try deferred(2, Array(work.prefix(2049)), 2)
    try deferred(2, ticket, 257)
    try deferred(2, ticket, 2, ticket.count)
    let chat = try reader.generate(ticket, scope: scope, agent: 2, shareable: 0, limit: 2,
                                   reuse: false, audit: true) { direct.append($0); return true }
    guard chat.allocatedBytes == 3072 * row, let chatHash = chat.cacheSHA256, direct.count == 2 else {
        throw EngineError("Direct chat did not use the reserve")
    }

    try reader.reset(scope: scope, agent: 2)
    // A full short request consumes every remaining row. Stop at the first
    // prediction but keep its reserved allocation alive through the next check.
    let edge = try reader.generate(Array(work.prefix(2048)), scope: scope, agent: 2,
                                   shareable: 0, limit: 256, reuse: false, audit: true) { _ in false }
    guard edge.allocatedBytes == ceiling, let edgeHash = edge.cacheSHA256 else {
        throw EngineError("Expected an exact fit")
    }
    try deferred(2, ticket, 2)
    let a = try reader.auditBranch(scope: scope, agent: 0)
    let b = try reader.auditBranch(scope: scope, agent: 2)
    guard callbacks == 0, refusals == 5, a.cacheSHA256 == seedHash, b.cacheSHA256 == edgeHash else {
        throw EngineError("Deferred work reached the model or replaced a live slot")
    }

    try reader.reset(scope: scope)
    var completion: [Result<ProjectUsage, Error>] = [], service = [Int]()
    let result = try reader.generate(work, scope: scope, agent: 0, shareable: 0, limit: 2,
                                     audit: true, serviceChat: { end in
        guard service.isEmpty else { return nil }
        service.append(end)
        return ProjectChat(scope: scope, prompt: ticket, limit: 2, audit: true,
                           onToken: { nested.append($0); return true },
                           completion: { completion.append($0) })
    }) { _ in true }
    guard completion.count == 1, let response = try completion.first?.get(),
          result.cacheSHA256 == seedHash, response.cacheSHA256 == chatHash, direct == nested,
          result.allocatedBytes == chat.allocatedBytes, service == [1025] else {
        throw EngineError("Direct and paused chat diverged")
    }
    return ["schema": 1, "contract": "protected-short-chat", "ceiling_bytes": ceiling,
            "seed_bytes": seed.allocatedBytes, "chat_and_seed_bytes": chat.allocatedBytes,
            "edge_bytes": edge.allocatedBytes, "deferred": refusals, "refused_callbacks": callbacks,
            "direct_ids": direct, "nested_ids": nested, "service_rows": service,
            "agent_sha256": seedHash, "chat_sha256": chatHash, "edge_sha256": edgeHash]
}
