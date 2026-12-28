#if OS_PROJECT_WARM
import Darwin
import Foundation
import MLX

// TASK_VM_INFO high-water marks are process lifetime figures. Only the
// MLX peak counter can be restarted at the measured request boundary.
private func watermarks() throws -> Evidence {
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

struct WarmControl {
    let mode: WarmMode
    let preload: Evidence

    init(_ mode: WarmMode, reader: ProjectReader, lease: CheckpointLease,
         chat: Fixture, n: Int) throws {
        guard chat.slot == 2, chat.cap == 0, chat.width == 0,
              chat.prompt.count == (n == 8192 ? 128 : 160) else { throw LiveError.boundary }
        self.mode = mode
        let reference = n == 8192
            ? "5f6875deef01d0505096d45bfa116dcb4c61be904fd5dbad380696526f7b526a"
            : "049039a092fcd537f86216f54b6f00ed57cb2a644f33a7dc1b1ae784f85549da"
        var proof: Evidence = try autoreleasepool {
            let turn = Turn(chat, try Reservation(chat))
            try turn.run(reader, lease.scope)
            let u = try turn.validate()
            guard let first = turn.first, let last = turn.last,
                  turn.ids == [19, 21, 16, 23, 20, 22, 151645], u.cacheSHA256 == reference,
                  u.allocatedBytes == 512 * rowBytes, u.sharedTokens == 0, u.reused == 0
            else { throw EngineError("Private preload differs from natural control") }
            _ = try audit(reader, lease: lease, committed: [2: u])
            try reader.reset(scope: lease.scope)
            return ["start_ns": turn.start, "first_ns": first, "last_ns": last,
                    "end_ns": turn.end, "prompt_sha256": chat.pin, "ids": turn.ids,
                    "active_tokens": u.activeTokens, "cache_sha256": reference,
                    "reused": u.reused, "allocated_bytes": u.allocatedBytes]
        }
        MLX.Stream.gpu.synchronize()
        Memory.clearCache()
        _ = try audit(reader, lease: lease, committed: [:])
        try Task.checkCancellation()
        proof["reset_ns"] = now()
        preload = proof
    }

    func before() throws -> Evidence {
        let state = try watermarks()
        Memory.peakMemory = 0
        return state
    }

    func finish(before: Evidence?, n: Int, run: String, request: InteractiveMode, value: Int,
                first: LivePass?, decoders: [Evidence]) throws -> Data {
        let after = try watermarks()
        guard let before, let admission = first?.admissions[request == .alone ? 2 : 0],
              let held = admission["held"], held == 0, admission["paused"] == 0,
              admission["accepted"] == 1, decoders.count == (request == .alone ? 0 : 2)
        else { throw EngineError("Nonempty state after private preload") }
        var proof = preload
        proof["retained_bytes"] = held
        let report: Evidence = [
            "schema": 1, "run": run, "n": n, "mode": request.rawValue, "value": value,
            "ring": mode.rawValue, "preload": proof, "before": before, "after": after,
            "decoders": decoders,
        ]
#if OS_PROJECT_VETO
        guard mode == .one else { throw LiveError.boundary }
        var measured = report
        measured["arm"] = try VetoArm.selected.get().rawValue
        var line = Data("PROJECT_VETO ".utf8)
        line.append(try JSONSerialization.data(withJSONObject: measured, options: [.sortedKeys]))
#else
        var line = Data("PROJECT_WARM ".utf8)
        line.append(try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys]))
#endif
        line.append(10)
        return line
    }
}
#endif
