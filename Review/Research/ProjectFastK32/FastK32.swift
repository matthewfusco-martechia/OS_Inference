// Local, opt-in, fresh-process research probe. No model or cache ownership.
import Foundation
import MLX
import MLXLMCommon

struct FastCounts: Equatable {
    let projections, tails, histories, historyTails, fused: Int
    static let zero = FastCounts(projections: 0, tails: 0, histories: 0, historyTails: 0, fused: 0)
    static let full = FastCounts(projections: 3120, tails: 195, histories: 585, historyTails: 39, fused: 624)
}

final class FastK32 {
    private static let arm = ProcessInfo.processInfo.environment["OS_FAST_K32"]
    private static let diagnostic = ProcessInfo.processInfo.environment["OS_FAST_K32_AUDIT"]
    static var native: Bool { arm == "native" }
    static var audit: Bool { diagnostic == "1" }

    static func validate() throws {
        let env = ProcessInfo.processInfo.environment
        guard arm == "native" || arm == "reference", diagnostic == "1" || diagnostic == "0",
              env["OS_M5_UNIFIED"] == nil, env["OS_M5_UNIFIED_STRICT"] == nil,
              M5Attention.supportedHost, MLX.Device.defaultDevice().deviceType == .gpu
        else { throw EngineError("Expected a registered M5 Pro K32 arm and audit setting") }
    }

    private var counts: FastCounts?
    private var appends = 0
    private var proof: [String: Any]?

    // Verify all 40 layers before the first prediction reaches the receiver.
    func check(_ layers: [BaseKVCache], _ unified: M5Unified?) throws {
        guard counts == nil, let caches = layers as? [ChunkKVCache], caches.count == 40,
              caches.allSatisfy({ $0.appends == 17 && $0.offset == 32704 }),
              (unified != nil) == Self.native else { throw EngineError("Wrong K32 cache schedule") }
        appends = caches.reduce(0) { $0 + $1.appends }
        let summary = unified?.completed ?? .zero
        guard summary == (Self.native ? .full : .zero), appends == 680
        else { throw EngineError("Wrong K32 kernel schedule") }
        counts = summary
    }

    func accept(_ result: [String: Any]?) throws {
        guard (result != nil) == Self.audit else { throw ActiveKV.Failure.history }
        proof = result
    }

    // The CLI already checked the full 64 predictions and consumed-prefix cursor.
    // The sender independently checks the receipt and the original stdout schema.
    func emit(promptSHA: String) throws {
        guard let counts, let arm = Self.arm, (proof != nil) == Self.audit
        else { throw ActiveKV.Failure.history }
        var marker: [String: Any] = [
            "schema": 1, "arm": arm, "audit": Self.audit, "prompt_sha256": promptSHA,
            "n": 32704, "reused": 0, "limit": 64, "width": 2044, "chunks": 16,
            "pitch": 33792, "kg": 32, "vg": 64, "active": 32767, "appends": appends,
            "projections": counts.projections, "tails": counts.tails, "histories": counts.histories,
            "history_tails": counts.historyTails, "fused": counts.fused, "active_kv": NSNull()
        ]
        if let proof {
            guard proof["profile"] as? String == "k32", proof["prompt_sha256"] as? String == promptSHA
            else { throw ActiveKV.Failure.history }
            marker["active_kv"] = proof
        }
        let raw = try JSONSerialization.data(withJSONObject: marker, options: [.sortedKeys, .withoutEscapingSlashes])
        try FileHandle.standardError.write(contentsOf: Data("M5_K32 ".utf8) + raw + Data([10]))
    }
}
