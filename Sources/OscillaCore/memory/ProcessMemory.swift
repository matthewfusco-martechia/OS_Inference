// EXP-0062: process and machine memory counters that separate what is CHARGED to the process (phys_footprint, what
// iOS jetsam enforces) from what is PHYSICALLY resident for it (the weights file's pages, which a clean mapping keeps
// out of phys_footprint). Owner directive 2026-12-08: "Do not confuse reduced reported allocation footprint with
// reduced total physical memory consumption." Definitions: experiments/EXP-0062/PLAN.md section 2.
// Plus two measurement helpers: a background sampler (request maxima) and an anonymous-memory balloon that creates
// system memory pressure until the weights file's pages are evicted (H62-P). Nothing here runs unless a caller asks.
import Darwin
import Foundation
import Metal
import os

public enum MemoryResidency {
    /// Bytes of [p, p + length) resident in physical memory, by mincore (page granularity; a partial last page counts
    /// as a page). Asking does not fault pages in. nil if mincore fails.
    public static func residentBytes(_ p: UnsafeRawPointer, length: Int) -> Int? {
        let page = Int(getpagesize())
        let pages = (length + page - 1) / page
        if pages <= 0 { return 0 }
        var vec = [CChar](repeating: 0, count: pages)
        let rc = vec.withUnsafeMutableBufferPointer { mincore(p, length, $0.baseAddress) }
        guard rc == 0 else { return nil }
        var n = 0
        for v in vec where (Int32(v) & MINCORE_INCORE) != 0 { n += 1 }
        return n * page
    }

    /// Residency of a file's pages in the page cache, measured from THIS process without touching them: map the file
    /// read-only, mincore, unmap. Used for stock MLX, whose pread load fills the page cache with the file (physical,
    /// reclaimable, charged to nobody).
    public static func fileResidentBytes(path: String) -> (resident: Int, size: Int)? {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size > 0 else { return nil }
        let size = Int(st.st_size)
        guard let p = mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0), p != MAP_FAILED else { return nil }
        defer { munmap(p, size) }
        guard let r = residentBytes(p, length: size) else { return nil }
        return (r, size)
    }
}

/// One reading of the process's memory counters (fields: experiments/EXP-0062/PLAN.md section 2).
public struct ProcessMemorySnapshot: Sendable {
    public var uptimeNs: UInt64 = 0
    // task_vm_info
    public var physFootprint = 0
    public var physFootprintPeak = 0
    public var `internal` = 0
    public var external = 0
    public var compressed = 0
    public var residentSize = 0
    public var graphicsFootprint = 0
    public var graphicsFootprintCompressed = 0
    // task_events_info
    public var faults = 0
    public var pageins = 0
    public var cowFaults = 0
    // getrusage
    public var majorFaults = 0
    public var minorFaults = 0
    // proc_pid_rusage v4 (macOS only)
    public var riPageins: Int? = nil
    public var riWiredSize: Int? = nil
    // iOS only
    public var availableMemory: Int? = nil
    // the weights mapping (mincore) and Metal's own count
    public var weightsResident: Int? = nil
    public var metalAllocated: Int? = nil

    public static func take(weights: SafeTensorsFile? = nil, device: MTLDevice? = nil) -> ProcessMemorySnapshot {
        var s = ProcessMemorySnapshot()
        s.uptimeNs = DispatchTime.now().uptimeNanoseconds
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS {
            s.physFootprint = Int(info.phys_footprint)
            s.physFootprintPeak = Int(info.ledger_phys_footprint_peak)
            s.internal = Int(info.internal)
            s.external = Int(info.external)
            s.compressed = Int(info.compressed)
            s.residentSize = Int(info.resident_size)
            s.graphicsFootprint = Int(info.ledger_tag_graphics_footprint)
            s.graphicsFootprintCompressed = Int(info.ledger_tag_graphics_footprint_compressed)
        }
        var ev = task_events_info_data_t()
        var evCount = mach_msg_type_number_t(MemoryLayout<task_events_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr2 = withUnsafeMutablePointer(to: &ev) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(evCount)) {
                task_info(mach_task_self_, task_flavor_t(TASK_EVENTS_INFO), $0, &evCount)
            }
        }
        if kr2 == KERN_SUCCESS {
            s.faults = Int(UInt32(bitPattern: ev.faults))
            s.pageins = Int(UInt32(bitPattern: ev.pageins))
            s.cowFaults = Int(UInt32(bitPattern: ev.cow_faults))
        }
        var ru = rusage()
        if getrusage(RUSAGE_SELF, &ru) == 0 {
            s.majorFaults = Int(ru.ru_majflt)
            s.minorFaults = Int(ru.ru_minflt)
        }
        #if os(macOS)
        var ri = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &ri) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        if rc == 0 {
            s.riPageins = Int(ri.ri_pageins)
            s.riWiredSize = Int(ri.ri_wired_size)
        }
        #endif
        #if os(iOS)
        s.availableMemory = Int(os_proc_available_memory())
        #endif
        s.weightsResident = weights?.residentBytes()
        s.metalAllocated = device.map { $0.currentAllocatedSize }
        return s
    }

    /// P_proc (PLAN section 2): phys_footprint + resident pages of the weights mapping. nil without a weights file.
    public var physicalEstimate: Int? { weightsResident.map { physFootprint + $0 } }

    /// Flat record, keys prefixed (e.g. "mem_after_engine_").
    public func record(_ prefix: String) -> [String: Any] {
        var r: [String: Any] = [
            "phys_footprint": physFootprint, "phys_footprint_peak": physFootprintPeak, "internal": `internal`,
            "external": external, "compressed": compressed, "resident_size": residentSize,
            "graphics_footprint": graphicsFootprint, "graphics_footprint_compressed": graphicsFootprintCompressed,
            "faults": faults, "pageins": pageins, "cow_faults": cowFaults, "ru_majflt": majorFaults,
            "ru_minflt": minorFaults,
        ]
        if let v = riPageins { r["ri_pageins"] = v }
        if let v = riWiredSize { r["ri_wired_size"] = v }
        if let v = availableMemory { r["os_proc_available_memory"] = v }
        if let v = weightsResident { r["weights_resident"] = v }
        if let v = physicalEstimate { r["physical_estimate"] = v }
        if let v = metalAllocated { r["metal_allocated"] = v }
        return Dictionary(uniqueKeysWithValues: r.map { (prefix + $0.key, $0.value) })
    }

    /// Counter deltas b - a (faults, page-ins, footprint, residency), keys prefixed.
    public static func delta(_ a: ProcessMemorySnapshot, _ b: ProcessMemorySnapshot, _ prefix: String) -> [String: Any] {
        var r: [String: Any] = [
            "faults": b.faults - a.faults, "pageins": b.pageins - a.pageins, "cow_faults": b.cowFaults - a.cowFaults,
            "ru_majflt": b.majorFaults - a.majorFaults, "ru_minflt": b.minorFaults - a.minorFaults,
            "phys_footprint": b.physFootprint - a.physFootprint, "internal": b.internal - a.internal,
            "compressed": b.compressed - a.compressed, "seconds": Double(b.uptimeNs &- a.uptimeNs) / 1e9,
        ]
        if let x = a.riPageins, let y = b.riPageins { r["ri_pageins"] = y - x }
        if let x = a.weightsResident, let y = b.weightsResident { r["weights_resident"] = y - x }
        return Dictionary(uniqueKeysWithValues: r.map { (prefix + $0.key, $0.value) })
    }

    public static let definitions: [String: String] = [
        "phys_footprint": "task_vm_info.phys_footprint: anonymous + compressed + owned IOKit/graphics (MLX and native "
            + "MTLBuffers) + purgeable nonvolatile + page tables; EXCLUDES clean file-backed pages (the weights mapping, "
            + "page cache). iOS jetsam enforces this.",
        "internal": "task_vm_info.internal: anonymous resident bytes in this task's pmap",
        "external": "task_vm_info.external: resident file-backed bytes mapped in this task's pmap (misses pages only the "
            + "GPU touched)",
        "compressed": "task_vm_info.compressed: this task's bytes in the compressor",
        "resident_size": "task_vm_info.resident_size: resident and mapped in this pmap",
        "graphics_footprint": "task_vm_info.ledger_tag_graphics_footprint: graphics-tagged memory charged to the task",
        "weights_resident": "mincore over the whole weights mapping: the FILE's pages resident in physical memory, "
            + "whoever touched them; not in phys_footprint for a clean mapping",
        "physical_estimate": "P_proc = phys_footprint + weights_resident (over-counts pages a MAP_PRIVATE mapping turned "
            + "anonymous; compare internal)",
        "metal_allocated": "MTLDevice.currentAllocatedSize (Metal's count; includes bytesNoCopy wrappers by length)",
        "pageins": "task_events_info.pageins: faults satisfied by reading storage",
        "faults": "task_events_info.faults: all page faults",
        "ri_wired_size": "proc_pid_rusage v4 ri_wired_size: wired (non-evictable) bytes of the task (macOS)",
    ]
}

/// Machine-wide VM counters (host_statistics64), context only: other processes move them too.
public struct HostVMSnapshot: Sendable {
    public var pageSize = 0
    public var free = 0, active = 0, inactive = 0, speculative = 0, wired = 0, purgeable = 0
    public var fileBacked = 0, anonymous = 0, compressor = 0
    public var pageins = 0, pageouts = 0, swapins = 0, swapouts = 0, compressions = 0, decompressions = 0

    private static let host = mach_host_self()

    public static func take() -> HostVMSnapshot {
        var h = HostVMSnapshot()
        var vs = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &vs) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return h }
        var hps: vm_size_t = 0
        let ps = host_page_size(host, &hps) == KERN_SUCCESS && hps > 0 ? Int(hps) : Int(getpagesize())
        h.pageSize = ps
        h.free = Int(vs.free_count) * ps
        h.active = Int(vs.active_count) * ps
        h.inactive = Int(vs.inactive_count) * ps
        h.speculative = Int(vs.speculative_count) * ps
        h.wired = Int(vs.wire_count) * ps
        h.purgeable = Int(vs.purgeable_count) * ps
        h.fileBacked = Int(vs.external_page_count) * ps
        h.anonymous = Int(vs.internal_page_count) * ps
        h.compressor = Int(vs.compressor_page_count) * ps
        h.pageins = Int(vs.pageins)
        h.pageouts = Int(vs.pageouts)
        h.swapins = Int(vs.swapins)
        h.swapouts = Int(vs.swapouts)
        h.compressions = Int(vs.compressions)
        h.decompressions = Int(vs.decompressions)
        return h
    }

    public func record(_ prefix: String) -> [String: Any] {
        let r: [String: Any] = [
            "free": free, "active": active, "inactive": inactive, "speculative": speculative, "wired": wired,
            "purgeable": purgeable, "file_backed": fileBacked, "anonymous": anonymous, "compressor": compressor,
            "pageins": pageins, "pageouts": pageouts, "swapins": swapins, "swapouts": swapouts,
            "compressions": compressions, "decompressions": decompressions,
        ]
        return Dictionary(uniqueKeysWithValues: r.map { (prefix + $0.key, $0.value) })
    }
}

/// Background sampler for request maxima: phys_footprint every `intervalMicros`, and every `residencyEvery`-th sample
/// also the weights residency (mincore over the whole mapping costs ~0.1-1 ms at 4B; HYPOTHESIS, measured by the
/// recorded sample counts). P_proc max uses the latest residency reading with each footprint sample.
public final class MemorySampler: @unchecked Sendable {
    public struct Result: Sendable {
        public var samples = 0
        public var residencySamples = 0
        public var maxFootprint = 0
        public var maxPhysicalEstimate: Int? = nil
        public var minWeightsResident: Int? = nil
        public var maxWeightsResident: Int? = nil
        public var maxCompressed = 0
    }

    private let lock = NSLock()
    private var running = true
    private var result = Result()
    private let done = DispatchSemaphore(value: 0)

    public init(intervalMicros: UInt32, residencyEvery: Int = 10, weights: SafeTensorsFile? = nil) {
        Thread.detachNewThread { [self] in
            var latestResident: Int? = nil
            var i = 0
            while true {
                lock.lock()
                let r = running
                lock.unlock()
                if !r { break }
                let snap = ProcessMemorySnapshot.take()
                if let w = weights, i % max(1, residencyEvery) == 0 { latestResident = w.residentBytes() }
                lock.lock()
                result.samples += 1
                result.maxFootprint = max(result.maxFootprint, snap.physFootprint)
                result.maxCompressed = max(result.maxCompressed, snap.compressed)
                if let wr = latestResident {
                    if i % max(1, residencyEvery) == 0 {
                        result.residencySamples += 1
                        result.minWeightsResident = min(result.minWeightsResident ?? wr, wr)
                        result.maxWeightsResident = max(result.maxWeightsResident ?? wr, wr)
                    }
                    result.maxPhysicalEstimate = max(result.maxPhysicalEstimate ?? 0, snap.physFootprint + wr)
                }
                lock.unlock()
                i += 1
                usleep(intervalMicros)
            }
            done.signal()
        }
    }

    public func stop(weights: SafeTensorsFile? = nil) -> Result {
        lock.lock()
        running = false
        lock.unlock()
        done.wait()
        let snap = ProcessMemorySnapshot.take(weights: weights)
        result.maxFootprint = max(result.maxFootprint, snap.physFootprint)
        if let p = snap.physicalEstimate { result.maxPhysicalEstimate = max(result.maxPhysicalEstimate ?? 0, p) }
        return result
    }
}

/// H62-P: incompressible anonymous memory, grown in steps until the weights file's resident pages fall to
/// `evictedFraction` of their starting value, or a cap / swap / time limit is reached. Release with `release()`
/// (also on deinit). The content is xorshift noise so the compressor cannot absorb it.
public final class PressureBalloon: @unchecked Sendable {
    public struct Result: Sendable {
        public var stopReason = ""
        public var bytes = 0
        public var seconds = 0.0
        public var weightsResidentStart: Int? = nil
        public var weightsResidentEnd: Int? = nil
        public var steps: [[String: Int]] = []
    }

    private var chunks: [(UnsafeMutableRawPointer, Int)] = []

    public init() {}

    /// Grows the balloon. `weightsResident` is polled after every step.
    public func inflate(
        stepBytes: Int = 256 << 20, capBytes: Int, evictedFraction: Double = 0.10, maxSwapoutBytes: Int = 1 << 30,
        timeoutSeconds: Double = 180, weightsResident: () -> Int?
    ) -> Result {
        var r = Result()
        let t0 = DispatchTime.now().uptimeNanoseconds
        let h0 = HostVMSnapshot.take()
        let w0 = weightsResident()
        r.weightsResidentStart = w0
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        while true {
            let w = weightsResident()
            let h = HostVMSnapshot.take()
            let swapped = (h.swapouts - h0.swapouts) * max(h.pageSize, 1)
            r.steps.append([
                "balloon_mib": r.bytes >> 20, "weights_resident_mib": (w ?? -1 << 20) >> 20,
                "host_free_mib": h.free >> 20, "host_file_backed_mib": h.fileBacked >> 20,
                "host_compressor_mib": h.compressor >> 20, "host_swapouts_delta_mib": swapped >> 20,
            ])
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            if let a = w0, let b = w, a > 0, Double(b) <= evictedFraction * Double(a) { r.stopReason = "evicted"; break }
            if r.bytes + stepBytes > capBytes { r.stopReason = "cap"; break }
            if swapped >= maxSwapoutBytes { r.stopReason = "swapouts"; break }
            if elapsed > timeoutSeconds { r.stopReason = "timeout"; break }
            guard let p = mmap(nil, stepBytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0), p != MAP_FAILED
            else { r.stopReason = "mmap failed"; break }
            let n = stepBytes / 8
            let q = p.bindMemory(to: UInt64.self, capacity: n)
            for i in 0 ..< n {
                seed ^= seed << 13
                seed ^= seed >> 7
                seed ^= seed << 17
                q[i] = seed
            }
            chunks.append((p, stepBytes))
            r.bytes += stepBytes
        }
        r.weightsResidentEnd = weightsResident()
        r.seconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        return r
    }

    public func release() {
        for (p, n) in chunks { munmap(p, n) }
        chunks = []
    }

    deinit { release() }
}
