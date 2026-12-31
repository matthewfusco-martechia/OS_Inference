// Standalone synthetic worker, compiled in place of ProjectSession/Probe.swift.
import Foundation
import Darwin
import CryptoKit
import MLX

private typealias JSON = [String: Any]
private let profile = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
private let modelPin = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
private let fixturePin = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
private func require(_ value: Bool) throws {
    if !value { throw EngineError("Prefix worker contract") }
}
private func hex<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
    bytes.map { String(format: "%02x", $0) }.joined()
}
private func send(_ event: JSON, ack: UInt8) throws {
    var data = try JSONSerialization.data(withJSONObject: event, options: [.sortedKeys])
    data.append(10)
    try FileHandle.standardOutput.write(contentsOf: data)
    try require(try FileHandle.standardInput.read(upToCount: 1) == Data([ack]))
}
private func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

private func watermarks() throws -> JSON {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let capacity = Int(count)
    let result = withUnsafeMutablePointer(to: &info) { vm in
        vm.withMemoryRebound(to: integer_t.self, capacity: capacity) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard result == KERN_SUCCESS, info.phys_footprint > 0, info.resident_size > 0,
          info.ledger_phys_footprint_peak > 0, info.resident_size_peak > 0 else {
        throw EngineError("No process watermarks")
    }
    return ["at_ns": now(), "footprint_bytes": info.phys_footprint,
            "peak_footprint_bytes": info.ledger_phys_footprint_peak,
            "resident_bytes": info.resident_size, "peak_resident_bytes": info.resident_size_peak,
            "active_mlx_bytes": Memory.activeMemory, "cache_mlx_bytes": Memory.cacheMemory,
            "peak_mlx_bytes": Memory.peakMemory]
}

private struct Registry: Decodable {
    struct Entry: Decodable {
        let name, path, sha256, project: String
        let length, size: Int
    }
    let cases: [Entry]
    func input(_ root: URL, _ n: Int, _ name: String) throws -> (Entry, [UInt32]) {
        guard let e = cases.first(where: { $0.name == name && $0.size == n }) else {
            throw EngineError("Unknown fixture")
        }
        let data = try Data(contentsOf: root.appendingPathComponent(e.path))
        try require(hex(SHA256.hash(data: data)) == e.sha256)
        let ids = try JSONDecoder().decode([UInt32].self, from: data)
        try require(ids.count == e.length)
        return (e, ids)
    }
}

// Exercise the real export authorization and read all 120 layer/chunk records.
// Do not persist the records or retain the entire serialized donor.
private final class Witness: ProjectRecords {
    let recordScope: String
    let recordBinding: Data
    let prompt: [UInt32]
    var hash = SHA256()
    var count = 0
    init(_ lease: CheckpointLease, _ ids: [UInt32]) throws {
        recordScope = lease.scope
        recordBinding = try lease.archiveBinding()
        prompt = ids
    }
    func read(_ chunk: Int, _ ids: [UInt32], _ layer: Int) throws -> Data? {
        throw EngineError("Read forbidden")
    }
    func write(_ chunk: Int, _ ids: [UInt32], _ layer: Int, _ bytes: Data) throws {
        try require(chunk == count / 40 && layer == count % 40 && count < 120)
        try require(ids.elementsEqual(prompt[(chunk*2048)..<((chunk+1)*2048)]))
        try require(bytes.count == 2048*1152)
        hash.update(data: bytes)
        count += 1
    }
    func digest(_ reader: ProjectReader) throws -> String {
        try reader.exportPrefix(scope: recordScope, to: self)
        try require(count == 120)
        return hex(hash.finalize())
    }
}

private final class Turn {
    let entry: Registry.Entry
    let arrival: UInt64
    var ids = [UInt32](), times = [UInt64]()
    var visible: UInt64 = 0
    var end: UInt64 = 0
    var usage: ProjectUsage?
    init(_ e: Registry.Entry, _ a: UInt64) { entry = e; arrival = a }
    func emit(_ id: UInt32, _ reader: ProjectReader) -> Bool {
        times.append(now())
        ids.append(id)
        if id == 151643 || id == 151645 { return false }
        if visible == 0 {
            let s = reader.decode(ids)
            if !s.hasSuffix("\u{FFFD}") && !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                visible = now()
            }
        }
        return true
    }
    func finish(_ value: ProjectUsage) {
        end = now()
        usage = value
    }
    func event(_ reader: ProjectReader, _ scope: String, _ slot: Int, _ reuse: Bool,
               _ allocatedBefore: Int) throws -> JSON {
        guard let u = usage, let first = times.first, let last = times.last else {
            throw EngineError("Missing turn")
        }
        let audit = try reader.auditBranch(scope: scope, agent: slot)
        try require(u.cacheSHA256 == audit.cacheSHA256 && u.activeTokens == audit.activeTokens)
        try require(u.generated == ids.count && u.prefixUsed == u.reused)
        return ["case":entry.name, "prompt_sha256":entry.sha256, "length":entry.length,
                "ids":ids, "active_tokens":audit.activeTokens, "cache_sha256":audit.cacheSHA256,
                "forced":false, "arrival_ns":arrival, "first_ns":first, "visible_ns":visible,
                "last_ns":last, "end_ns":end, "token_times_ns":times, "reuse_enabled":reuse,
                "reused":u.reused, "selected_bytes":u.prefixUsed*46080, "processed":u.processed, "tail_bytes":u.allocatedBytes-allocatedBefore]
    }
}

@main private struct PrefixWorker {
    static func main() async throws {
        let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
        guard args.count == 3, let slot = Int(args[2]), (0...7).contains(slot),
              let model = env["OSCILLA_MODEL_DIR"],
              ["OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER"].allSatisfy({ env[$0] == "1" })
        else { throw EngineError("Expected registered worker") }
        try send(["ready":slot], ack: 71)
        let setup = now()
        let root = URL(fileURLWithPath: args[1]), directory = URL(fileURLWithPath: model)
        let raw = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
        try require(hex(SHA256.hash(data: raw)) == fixturePin)
        let manifest = try JSONDecoder().decode(Registry.self, from: raw)
        let single = (4...6).contains(slot)
        let name = single ? (slot == 4 ? "edit_before" : "foreign_scope") : "agent_b"
        let (item, prompt) = try manifest.input(root, slot == 6 ? 32704 : 8192, name)
        let lease = try CheckpointLease(directory: directory, account: "synthetic",
                                        project: item.project, execution: profile)
        let modelBytes = Data(stride(from: 0, to: 64, by: 2).map {
            UInt8(String(modelPin.dropFirst($0).prefix(2)), radix: 16)!
        })
        let expected = try ProjectIdentity(account: "synthetic", project: item.project,
                                           model: modelBytes, execution: profile)
        try require(try lease.archiveBinding() == expected.binding)
        let scope = lease.scope
        let reader = try await ProjectReader(directory: directory, scope: scope, authorization: lease)
        var result: JSON = ["index":slot, "checkpoint":modelPin, "setup_begin_ns":setup]
        result["setup_end_ns"] = now()
        if single {
            let turn = Turn(item, now())
            turn.finish(try reader.generate(prompt, scope: scope, agent: 0, shareable: 0,
                                            limit: 64, reuse: false, audit: true) { turn.emit($0, reader) })
            result["events"] = [try turn.event(reader, scope, 0, false, 0)]
        } else {
            let (base, seed) = try manifest.input(root, 8192, "baseline")
            let (ticket, chat) = try manifest.input(root, 8192, "chat_short")
            try require(seed.prefix(6144) == prompt.prefix(6144) && seed[6144] != prompt[6144])
            let start = now()
            let donor = try reader.generate(seed, scope: scope, agent: 0, shareable: 6144,
                                            limit: 1, reuse: true) { _ in true }
            try require(donor.sharedTokens == 6144 && donor.reused == 0 && donor.sharedBytes == 283115520)
            try reader.reset(scope: scope, agent: 0)
            let ready = now()
            try require(donor.allocatedBytes == donor.sharedBytes + 2560*46080)
            let digest = try Witness(lease, seed).digest(reader)
            result["donor"] = ["prompt":base.sha256, "digest":digest, "bytes":donor.sharedBytes,
                               "begin_ns":start, "end_ns":ready, "checked_ns":now()] as JSON
            let auto = slot == 1 || slot == 2 || slot == 7
            if slot == 7 {
                var ids = [UInt32]()
                do {
                    _ = try reader.generate(prompt, scope: scope, agent: 1, shareable: 6144,
                                            limit: 64, reuse: true, cancelled: { ids.count >= 4 }) {
                        ids.append($0)
                        return ids.count < 4
                    }
                    throw EngineError("Cancellation ignored")
                } catch is CancellationError {}
                try require(ids.count == 4)
                try Task.checkCancellation()
                try lease.validate()
                // No committed private allocation can survive this check. B will
                // immediately retry and its child must see only the donor + chat.
                try require(try Witness(lease, seed).digest(reader) == digest)
                result["cancelled"] = ids
            }
            let b = Turn(item, now()), c = Turn(ticket, b.arrival+250_000_000)
            var offered = 0
            b.finish(try reader.generate(prompt, scope: scope, agent: 1, shareable: 6144,
                                         limit: 64, reuse: auto, audit: true, serviceChat: { boundary in
                guard offered == 0 && now() >= c.arrival else { return nil }
                offered = boundary
                return ProjectChat(scope: scope, prompt: chat, limit: 64, audit: true,
                                   onToken: { c.emit($0, reader) }, completion: { outcome in
                    if case .success(let usage) = outcome { c.finish(usage) }
                })
            }) { b.emit($0, reader) })
            guard let child = c.usage else { throw EngineError("Missing chat") }
            let ce = try c.event(reader, scope, 2, false, donor.sharedBytes)
            let be = try b.event(reader, scope, 1, auto, child.allocatedBytes)
            try require(try Witness(lease, seed).digest(reader) == digest)
            result["events"] = [be, ce]
            result["mode"] = auto ? "auto" : "fresh"
            result["boundary"] = offered
            result["grant"] = 6144
            guard let parent = b.usage else { throw EngineError("Missing parent") }
            try require(child.allocatedBytes == donor.sharedBytes + 512*46080)
            result["reserved"] = parent.allocatedBytes - 512*46080 + 117964800
        }
        try lease.validate()
        result["memory"] = try watermarks()
        result["done_ns"] = now()
        try withExtendedLifetime(reader) { try send(result, ack: 65) }
    }
}
