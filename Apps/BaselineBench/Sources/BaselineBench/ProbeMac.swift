// EXP-0022/0025: Mac host for ProbeCore.swift (--api probe). One process = one trial object; one JSON line.
// Standing metadata the benchmark rules ask for that the process can read itself is added here; the
// bench/oscilla_bench.py harness adds the rest (Xcode/SDK, power source history, env) as for other arms.
import BenchmarkHelpers
import Darwin
import Foundation
import IOKit.ps
import Metal
import MLX
import MLXLLM
import MLXLMCommon

func macPhysFootprint() -> Any {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint) : NSNull()
}

func macSysctl(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buf = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
    return String(cString: buf)
}

func macThermal() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

func macPower() -> [String: Any] {
    var d: [String: Any] = ["power_source": "unknown", "battery_level": NSNull(), "battery_state": "unknown"]
    guard let snap = IOPSCopyPowerSourcesInfo()?.takeRetainedValue() else { return d }
    if let t = IOPSGetProvidingPowerSourceType(snap)?.takeUnretainedValue() { d["power_source"] = t as String }
    let list = IOPSCopyPowerSourcesList(snap)?.takeRetainedValue() as? [CFTypeRef] ?? []
    for ps in list {
        guard let desc = IOPSGetPowerSourceDescription(snap, ps)?.takeUnretainedValue() as? [String: Any],
            (desc[kIOPSTypeKey] as? String) == kIOPSInternalBatteryType
        else { continue }
        if let cur = desc[kIOPSCurrentCapacityKey] as? Int, let mx = desc[kIOPSMaxCapacityKey] as? Int, mx > 0 {
            d["battery_level"] = Double(cur) / Double(mx)
        }
        let charging = desc[kIOPSIsChargingKey] as? Bool ?? false
        let charged = desc[kIOPSIsChargedKey] as? Bool ?? false
        d["battery_state"] = charged ? "full" : (charging ? "charging" : "unplugged_or_not_charging")
    }
    return d
}

func macState() -> [String: Any] {
    var s: [String: Any] = [
        "t_uptime_s": Double(DispatchTime.now().uptimeNanoseconds) / 1e9,
        "thermal_state": macThermal(),
        "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
        "os_proc_available_memory": NSNull(),  // iOS only
        "phys_footprint": macPhysFootprint(),
        "mlx_active_memory": Memory.activeMemory,
        "mlx_peak_memory": Memory.peakMemory,
        "mlx_cache_memory": Memory.cacheMemory,
    ]
    for (k, v) in macPower() { s[k] = v }
    return s
}

func macGPUCores() -> Any {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/ioreg")
    p.arguments = ["-rc", "AGXAccelerator", "-d", "1"]
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle.nullDevice
    guard (try? p.run()) != nil else { return NSNull() }
    let out = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    p.waitUntilExit()
    for line in out.split(separator: "\n") where line.contains("\"gpu-core-count\"") {
        if let v = line.split(separator: "=").last.flatMap({ Int($0.trimmingCharacters(in: .whitespaces)) }) {
            return v
        }
    }
    return NSNull()
}

func macDeviceFacts() -> [String: Any] {
    let info = GPU.deviceInfo()
    return [
        "hw_model": macSysctl("hw.model") ?? "unknown",
        "cpu_brand": macSysctl("machdep.cpu.brand_string") ?? "unknown",
        "os_build": macSysctl("kern.osversion") ?? "unknown",
        "os_version_string": ProcessInfo.processInfo.operatingSystemVersionString,
        "physical_memory": ProcessInfo.processInfo.physicalMemory,
        "gpu_core_count": macGPUCores(),
        "mtl_device_name": MTLCreateSystemDefaultDevice()?.name ?? "unknown",
        "mlx_architecture": info.architecture,
        "mlx_max_recommended_working_set_size": info.maxRecommendedWorkingSetSize,
        "mlx_memory_size": info.memorySize,
        "MLX_MAX_OPS_PER_BUFFER": ProcessInfo.processInfo.environment["MLX_MAX_OPS_PER_BUFFER"] ?? "default",
        "MLX_MAX_MB_PER_BUFFER": ProcessInfo.processInfo.environment["MLX_MAX_MB_PER_BUFFER"] ?? "default",
    ]
}

/// Reads --probe-trial: a trial object, or a job file ({"trials": [...]}) whose trials[--probe-index] is used.
func loadProbeTrial(_ path: String, index: Int) throws -> [String: Any] {
    let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path)))
    if let job = obj as? [String: Any], let trials = job["trials"] as? [[String: Any]] {
        guard trials.indices.contains(index) else { throw ProbeError.bad("no trials[\(index)] in \(path)") }
        return trials[index]
    }
    guard let t = obj as? [String: Any] else { throw ProbeError.bad("\(path) is not a JSON object") }
    return t
}

func runMacProbe() async throws -> [String: Any] {
    let trial = try loadProbeTrial(opts.probeTrial!, index: opts.probeIndex)
    let type = pString(trial, "type", "")
    guard probeTypes.contains(type) else { throw ProbeError.bad("unknown probe type '\(type)'") }
    if opts.api == "spec" && type != "spec" { throw ProbeError.bad("--api spec needs a {\"type\": \"spec\"} trial") }
    if type == "spec" { specModelLoader = macLoadModelSync }
    var context: ModelContext? = nil
    var loadS: Any = NSNull()
    if probeTypesNeedingModel.contains(type) {
        let t0 = now()
        context = try await LLMModelFactory.shared.load(
            from: URL(fileURLWithPath: opts.modelDir), using: NoOpTokenizerLoader())
        eval(context!.model)
        loadS = secs(t0, now())
    }
    let host = ProbeHost(
        state: macState,
        availableMemory: { nil },
        emit: { rec in
            if let d = try? JSONSerialization.data(withJSONObject: jsonSafe(rec), options: [.sortedKeys]) {
                FileHandle.standardError.write(d + Data("\n".utf8))
            }
        },
        log: { FileHandle.standardError.write(Data("[probe] \($0)\n".utf8)) },
        timedOut: { rec in
            // The probe thread may stay blocked: print the record as this process's result and exit.
            var t = rec
            t["api"] = "probe"
            t["host"] = "mac"
            t["variant"] = variant
            t["mlx_swift_lm_commit"] = mlxSwiftLMCommit
            t["error"] = "timed_out"
            if let d = try? JSONSerialization.data(withJSONObject: jsonSafe(t), options: [.sortedKeys]) {
                FileHandle.standardOutput.write(d + Data("\n".utf8))
            }
            // _exit: no atexit handlers or static destructors while another thread is inside MLX.
            _exit(5)
        })
    var r = try probeRun(trial, model: context, host: host)
    r["runtime"] = "mlx-swift-lm"
    r["api"] = opts.api
    r["host"] = "mac"
    r["variant"] = variant
    r["mlx_swift_lm_commit"] = mlxSwiftLMCommit
    r["mlx_swift_version"] = mlxSwiftVersion
    r["mlx_swift_revision"] = mlxSwiftRevision
    r["model_dir"] = probeTypesNeedingModel.contains(type) ? opts.modelDir : NSNull()
    r["load_s"] = loadS
    r["device"] = macDeviceFacts()
    r["probe_trial_file"] = opts.probeTrial!
    r["probe_index"] = opts.probeIndex
    r["metrics"] = probeSummaryMetrics(r)
    return r
}

/// EXP-0029 S-up draft model: synchronous bridge to the async factory (the probe runs synchronously).
func macLoadModelSync(_ path: String) throws -> ModelContext {
    final class Box: @unchecked Sendable { var r: Result<ModelContext, Error>? }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            box.r = .success(try await LLMModelFactory.shared.load(
                from: URL(fileURLWithPath: path), using: NoOpTokenizerLoader()))
        } catch { box.r = .failure(error) }
        sem.signal()
    }
    sem.wait()
    return try box.r!.get()
}

/// Scalar per-process metrics for bench/oscilla_bench.py / tools/analyze.py (lower is better for every one).
/// Only defined when the trial has a single cell (one width, one head M, one size, one qmv cell); a multi-cell
/// trial leaves it empty and is read from its raw fields.
func probeSummaryMetrics(_ r: [String: Any]) -> [String: Any] {
    var m: [String: Any] = [:]
    switch r["probe"] as? String {
    case "width":
        if let v = r["visits"] as? [[String: Any]], v.count == 1 {
            m["width_forward_s"] = v[0]["wall_s_median"]
            m["width_peak_mem"] = v[0]["peak_mlx_memory"]
        }
    case "head":
        if let v = r["visits"] as? [[String: Any]], v.count == 1 { m["head_s"] = v[0]["wall_s_median"] }
    case "qmv":
        if let c = r["cells"] as? [[String: Any]], c.count == 1 { m["qmv_ns_per_param"] = c[0]["ns_per_param_median"] }
    case "chain":
        m["chain_dep_minus_ind_us_per_call"] = r["dependent_minus_independent_us_per_call_median"]
    default: break
    }
    return m
}
