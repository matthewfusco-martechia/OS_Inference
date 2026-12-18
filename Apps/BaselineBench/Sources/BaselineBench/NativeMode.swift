// EXP-0031: --api native (Mac). Same flags and JSON fields as --api iterator (main.swift runTrial, the
// `loop == "upstream"` TokenIterator path), with the decode done by the native Metal static plan:
//   prefill  = stock MLX, exactly what TokenIterator does (LanguageModel.prepare with PrefillParameters(stepSize:
//              --prefill-step, chunking: --chunking), then ONE call over the remainder giving the first token), the
//              evaluated KV cache copied once into the native cache (NativeHandoff.swift, shared with the iOS app);
//   decode   = PlanRunner (DecodePlan.swift), K = --inflight steps in flight, token fed back on the GPU.
// Timing definitions MIRROR main.swift runTrial (iterator mode), not re-derived:
//   ttft_s       from the start of generation (iterator mode: TokenIterator construction) until the first token id is
//                on the CPU (here: MLX's first token after the prefill, before the handoff copy);
//   decode_tps   (gen_len - 1) / (t_last_token - t_first_token), t_* = host time each token id was read;
//   token_times_ms each token's host read time from the start; prefill_tps = prompt_len / ttft_s.
// Engine creation (runtime kernel compile, weights mapping, KV / arena allocation) happens before the start, like
// model loading, and is reported separately (native_kernel_compile_s, native_engine_init_s).
// EXP-0033: ttft_cold_s = end of model load -> first token of the process's first request (includes engine creation);
// --warm-requests N runs N untimed identical requests first (warm-process ttft_s); native_stage_<name>_s = the
// stage split (engine init stages from MetalContext.stages; per-request stages of the timed request from the
// handoff; first_native_step = second token's read time minus the first's).
// EXP-0033 part 4: the engine's KV mode comes from env OSCILLA_KV (default in-place: decode reads and appends in MLX's
// pre-sized cache, no handoff copy and no native KV arena; OSCILLA_KV=copy: the parts 1-3 GPU-copy handoff).
// phys_footprint_peak_bytes / _end_bytes (task_vm_info, both arms) give the whole-process memory, including the
// native buffers MLX's peak_mem_bytes does not see.
// EXP-0042: speculation (--spec lookup) follows OSCILLA_KV too, so it decodes in MLX's cache in place by default; at
// the end of an in-place request MLX's cache is handed back (every layer's offset set to the engine's length, engine
// detached). Diagnostics (default off): OSCILLA_KV_PRESIZE=N (storage grows mid-generation), OSCILLA_KV_HANDBACK_AFTER=N
// (stock MLX decodes the rest of the request from the shared cache). See nativeGenerateInPlaceAware.
// EXP-0062 (single weight copy, experiments/EXP-0062/PLAN.md): OSCILLA_MLX_WEIGHTS=copy|alias|alias-build selects how
// the MLX prefill model holds its weights (default copy = unchanged; alias = no-copy views of the engine's own mapping,
// so the process holds the weights once); OSCILLA_WEIGHTS_MAP=private|shared is the engine's mmap flag (SafeTensorsFile,
// default private). Memory accounting (always recorded, mem_* fields): phys_footprint vs the weights file's resident
// pages (mincore) and page-fault counters at named points. Diagnostics (default off): OSCILLA_MLX_CACHE_LIMIT_BYTES,
// OSCILLA_FOOTPRINT_SAMPLE_US (request maxima), OSCILLA_PRESSURE_PROBE=none|balloon (a second request after the timed
// one, optionally after anonymous-memory pressure evicted the weights), OSCILLA_MLX_ALIAS_SELFTEST=1.
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN  // EXP-0062: ModuleParameters, quantize(model:filter:), Quantized
import Metal
import OscillaCore
import OscillaKernels

/// EXP-0062: the memory switches recorded with every native result (only the ones set), as spec_switches.
let memorySwitchNames = [
    "OSCILLA_WEIGHTS_MAP", "OSCILLA_MLX_WEIGHTS", "OSCILLA_MLX_CACHE_LIMIT_BYTES", "OSCILLA_FOOTPRINT_SAMPLE_US",
    "OSCILLA_PRESSURE_PROBE", "OSCILLA_MLX_ALIAS_SELFTEST",
]

func runNativeTrial(context: ModelContext, prompt: [Int32], loadS: Double, loadEnd: UInt64) throws -> [String: Any] {
    // EXP-0062: switches and measurement settings first (a bad value fails before any engine exists).
    let env = ProcessInfo.processInfo.environment
    let memEntry = ProcessMemorySnapshot.take()
    let weightsMode = try MLXWeightsMode.fromEnvironment()
    let weightsMap = try WeightMapMode.fromEnvironment()
    let pressureProbe = try PressureProbeMode.fromEnvironment()
    if pressureProbe != nil && opts.specCost != nil {
        throw MLXAliasError("OSCILLA_PRESSURE_PROBE and --spec-cost cannot be combined (both reuse the engine after the request)")
    }
    var mlxCacheLimit: Int? = nil
    if let s = env["OSCILLA_MLX_CACHE_LIMIT_BYTES"] {
        guard let n = Int(s), n >= 0 else { throw MLXAliasError("OSCILLA_MLX_CACHE_LIMIT_BYTES=\(s): not a byte count") }
        Memory.cacheLimit = n
        Memory.clearCache()
        mlxCacheLimit = n
    }
    let selfTest: [String: Any]? = env["OSCILLA_MLX_ALIAS_SELFTEST"] == "1" ? try mlxAliasSelfTest() : nil
    // EXP-0035: --spec-cost measures verify forwards of up to max(widths) rows at the prompt length.
    let costRows = opts.specCost?.max() ?? 0
    var maxContext = ((max(prompt.count + opts.genLen, prompt.count + costRows) + 255) / 256) * 256
    // EXP-0042 diagnostic (default off): OSCILLA_KV_PRESIZE=N pre-sizes MLX's cache (in-place mode) to N positions
    // (at least the prompt + 1, rounded up to 256) instead of the whole request, so the attached storage has to grow
    // during the generation (nativeGenerateInPlaceAware).
    let kvPresize = NativeQwen3.KVMode.fromEnvironment() == .inPlace
        ? ProcessInfo.processInfo.environment["OSCILLA_KV_PRESIZE"].flatMap { Int($0) } : nil
    if let n = kvPresize { maxContext = ((max(n, prompt.count + 1) + 255) / 256) * 256 }
    // EXP-0037: the M-row verify kernels address K/V through the storage strides, so speculation and the cost
    // diagnostic use the KV mode of OSCILLA_KV like plain decode (default in place in the MLX cache; copy: own arena).
    let t0 = now()
    let ctx = try MetalContext(mathMode: opts.nativeMath)
    let t1 = now()
    let e = try NativeQwen3(
        modelDirectory: URL(fileURLWithPath: opts.modelDir), maxContext: maxContext, context: ctx,
        kvMode: NativeQwen3.KVMode.fromEnvironment())
    let t2 = now()
    let runner = try PlanRunner(model: e, inflight: opts.inflight)
    // EXP-0035 part 5a: draft-free stretches run on the same static plan (K = --inflight in flight) unless
    // --spec-plain verify (every token through verify passes, M = 1 without a draft).
    let spec: SpecDecoder? = opts.spec == "lookup"
        ? try SpecDecoder(
            model: e, width: opts.specWidth, ngramMax: opts.specNgram, ngramMin: opts.specNgramMin,
            planRunner: opts.specPlain == "plan" ? runner : nil, plainInflight: 0, adaptive: opts.specPolicy == "adaptive",
            adaptive2: opts.specPolicy == "adaptive2")
        : nil
    spec?.recordTrace = opts.specTrace == "on"
    let promptU32 = prompt.map { UInt32(bitPattern: $0) }
    let engineInit = secs(t0, now())
    ctx.stages.record("engine_total_metal_context", secs(t0, t1))  // EXP-0033: totals per constructor
    ctx.stages.record("engine_total_model", secs(t1, t2))
    ctx.stages.record("engine_total_plan_runner", secs(t2, now()))
    // EXP-0062: the engine's mapping flag must be the one requested (SafeTensorsFile read the same variable).
    guard e.weights.mapMode == weightsMap else {
        throw MLXAliasError("engine mapped \(e.weights.mapMode.rawValue), OSCILLA_WEIGHTS_MAP asked \(weightsMap.rawValue)")
    }
    let modelFile = URL(fileURLWithPath: opts.modelDir).appendingPathComponent("model.safetensors").path
    let memAfterEngine = ProcessMemorySnapshot.take(weights: e.weights, device: ctx.device)
    // EXP-0062 (port of EXP-0048 route A): how the MLX prefill model holds its weights.
    var weightFacts: [String: Any] = ["mlx_weights": weightsMode.rawValue, "weights_map": e.weights.mapMode.rawValue]
    var built: (any LanguageModel)? = nil
    if weightsMode != .copy {
        let tA = now()
        if weightsMode == .aliasBuild {
            let b = try mlxModelOverMappingSync(directory: URL(fileURLWithPath: opts.modelDir), file: e.weights)
            weightFacts["footprint_after_build_only_bytes"] = ProcessMemorySnapshot.take().physFootprint
            // The comparison runs on the GPU; wait for it so no in-flight command buffer still holds the factory copy
            // when the swap below releases it (EXP-0048 gate 1).
            autoreleasepool { for (k, v) in mlxCompareModels(context.model, b) { weightFacts[k] = v } }
            MLX.Stream.gpu.synchronize()
            built = b
        }
        // Both alias modes release the factory copy main.swift's load made (alias-build: after the comparison).
        for (k, v) in try mlxAliasWeights(model: context.model, file: e.weights) { weightFacts[k] = v }
        ctx.stages.record("mlx_weights_alias", secs(tA, now()))
        if let b = built {
            let c = mlxParametersInMapping(model: b, file: e.weights)
            weightFacts["mlx_build_params_inside_mapping"] = c.inside
            weightFacts["mlx_build_params_outside_mapping"] = c.outside.count
            weightFacts["mlx_build_bytes_outside_mapping"] = c.bytesOutside
        }
    }
    let prefillModel: any LanguageModel = built ?? context.model
    let memAfterWeights = ProcessMemorySnapshot.take(weights: e.weights, device: ctx.device)
    // EXP-0033 diagnostic (default off): OSCILLA_DIAG_PREWARM=weights|kv|plan|all commits one blit command buffer
    // that references the chosen buffers (Metal makes an allocation resident when a submitted command buffer uses it)
    // and waits, before the timed request; stage diag_prewarm. Used to locate the first-native-step cost.
    if let which = ProcessInfo.processInfo.environment["OSCILLA_DIAG_PREWARM"] {
        var bufs: [MTLBuffer] = []
        if which == "weights" || which == "all" { bufs.append(e.weights.buffer) }
        if which == "kv" || which == "all" { bufs += [e.kCache, e.vCache] }
        if which == "plan" || which == "all" {
            let a = e.arena
            bufs += [runner.plan.params, runner.plan.tokenRing, runner.plan.argmaxRing, runner.plan.logitsRing, a.x, a.xn,
                a.q, a.k, a.qr, a.ao, a.g, a.u, a.partials, a.sums, a.maxs]
        }
        let scratch = ctx.device.makeBuffer(length: 16, options: .storageModeShared)!
        try ctx.stages.measure("diag_prewarm") {
            let cb = ctx.queue.makeCommandBuffer()!
            let blit = cb.makeBlitCommandEncoder()!
            for b in bufs { blit.copy(from: b, sourceOffset: 0, to: scratch, destinationOffset: 0, size: 16) }
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error { throw err }
        }
    }
    var coldFirst: UInt64? = nil
    for _ in 0 ..< opts.warmRequests {  // EXP-0033: untimed identical requests
        let (wFirst, _, wCache) = try nativePrefillHandoffKeepingCache(
            model: prefillModel, engine: e, prompt: prompt, prefillStep: opts.prefillStep)
        if coldFirst == nil { coldFirst = now() }
        _ = try nativeGenerateInPlaceAware(
            model: prefillModel, cache: wCache, engine: e, runner: runner, spec: spec, prompt: promptU32,
            first: wFirst, genLen: opts.genLen, handBack: opts.specCost == nil, emit: { _ in })
    }
    var ids: [Int] = []
    var stamps: [UInt64] = []
    ids.reserveCapacity(opts.genLen)
    stamps.reserveCapacity(opts.genLen)
    // EXP-0062: counters before the timed request and (diagnostic, off by default) a request-max sampler.
    let memBeforeRequest = ProcessMemorySnapshot.take(weights: e.weights, device: ctx.device)
    let hostBeforeRequest = HostVMSnapshot.take()
    let sampler = env["OSCILLA_FOOTPRINT_SAMPLE_US"].flatMap { UInt32($0) }.map {
        MemorySampler(intervalMicros: $0, residencyEvery: 10, weights: e.weights)
    }
    let tStart = now()
    let (first, facts0, cache0) = try nativePrefillHandoffKeepingCache(
        model: prefillModel, engine: e, prompt: prompt, prefillStep: opts.prefillStep)
    var facts = facts0
    var cache = cache0
    ids.append(first)
    stamps.append(now())  // NOTE: stamp after the handoff copy, so the copy is inside ttft_s (conservative)
    // EXP-0035: every token of a pass gets its own host read stamp (the pass result is read once).
    // EXP-0042: one call over the whole generation unless the in-place storage has to grow (OSCILLA_KV_PRESIZE) or
    // MLX takes over (OSCILLA_KV_HANDBACK_AFTER); in-place requests hand MLX's cache back at the end (offsets set to
    // the engine's length, engine detached) unless the --spec-cost diagnostic still uses the engine afterwards.
    let gen = try nativeGenerateInPlaceAware(
        model: prefillModel, cache: cache, engine: e, runner: runner, spec: spec, prompt: promptU32, first: first,
        genLen: opts.genLen, handBack: opts.specCost == nil,
        emit: { t in
            ids.append(Int(t))
            stamps.append(now())
        })
    cache = []
    let sampled = sampler?.stop(weights: e.weights)
    let memAfterRequest = ProcessMemorySnapshot.take(weights: e.weights, device: ctx.device)
    let hostAfterRequest = HostVMSnapshot.take()
    let specStats = gen.specStats
    for (k, v) in gen.facts { facts[k] = v }
    precondition(ids.count == opts.genLen, "native stopped early")
    let ttft = secs(tStart, stamps[0])
    let decodeSpan = secs(stamps[0], stamps[stamps.count - 1])
    var r: [String: Any] = [
        "runtime": "oscilla-native",
        "api": "native",
        "variant": variant,
        "loop": "native-plan",
        "cache_eval": "on",
        "stream": "default",
        "mlx_swift_lm_commit": mlxSwiftLMCommit,
        "mlx_swift_version": mlxSwiftVersion,
        "mlx_swift_revision": mlxSwiftRevision,
        "model_dir": opts.modelDir,
        "prompt_len": prompt.count,
        "prompt_source": opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000",
        "gen_len": opts.genLen,
        "prefill_step": opts.prefillStep,
        "prefill_chunking": opts.chunking,
        "wired_limit_bytes": wiredLimit.map { $0 as Any } ?? NSNull(),
        "sampler": "native argmax (ties -> lowest id); first token: MLX ArgMaxSampler",
        "eos_ignored": true,
        "load_s": loadS,
        "ttft_s": ttft,
        "iterator_prompt_prefill_time_s": NSNull(),
        "prefill_tps": Double(prompt.count) / ttft,
        "decode_tps": opts.genLen > 1 ? Double(opts.genLen - 1) / decodeSpan : NSNull(),
        "e2e_s": secs(tStart, stamps[stamps.count - 1]),
        "warm_requests": opts.warmRequests,
        "ttft_cold_s": secs(loadEnd, coldFirst ?? stamps[0]),
        "ttft_cold_definition": "end of model load -> first token id of the process's first request (native: engine creation + MLX prefill + handoff)",
        "peak_mem_bytes": Memory.peakMemory,
        "peak_mem_definition": "MLX allocator peak (load + prefill); native buffers: native_kv_cache_bytes; whole process: phys_footprint_peak_bytes",
        "active_mem_bytes_end": Memory.activeMemory,
        "cache_mem_bytes_end": Memory.cacheMemory,
        "token_times_ms": stamps.map { Double($0 &- tStart) / 1e6 },
        "token_ids": ids,
        "output_tokens_sha256": probeSHA256Ints(ids),
        "inflight": opts.inflight,
        "native_dispatches_per_step_one_pass": runner.plan.dispatchesOnePass,
        "native_dispatches_per_step_two_pass": runner.plan.dispatchesTwoPass,
        "native_command_buffers": runner.commandBuffers,
        "native_kernel_compile_s": ctx.compileSeconds,
        "native_engine_init_s": engineInit,
        "native_metal_math": ctx.mathMode,
        "native_weights_no_copy": e.weights.noCopy,
        "native_weights_path": e.weights.noCopy ? "mmap+makeBuffer(bytesNoCopy:)" : "fallback one-time copy",
        "native_kv_cache_bytes": e.kvCacheBytes,
        "native_kv_mode": e.kvMode.rawValue,
        "phys_footprint_peak_bytes": physFootprintBytes().map { $0.peak as Any } ?? NSNull(),
        "phys_footprint_end_bytes": physFootprintBytes().map { $0.now as Any } ?? NSNull(),
        "native_max_context": maxContext,
        "native_gpu_architecture": ctx.device.architecture.name,
    ]
    for (k, v) in facts { r["native_" + k] = v }
    // EXP-0062: switches in effect and the memory accounting (PLAN section 2 definitions in memory_definitions).
    for (k, v) in weightFacts { r["native_" + k] = v }
    r["memory_switches"] = Dictionary(uniqueKeysWithValues: memorySwitchNames.compactMap { n in env[n].map { (n, $0) } })
    r["native_mlx_cache_limit_bytes"] = mlxCacheLimit ?? NSNull()
    r["native_weights_mapping_bytes"] = e.weights.mappingLength
    r["native_weights_file_bytes"] = e.weights.fileSize
    for (k, v) in memEntry.record("mem_entry_") { r[k] = v }
    if let fr = MemoryResidency.fileResidentBytes(path: modelFile) {
        r["mem_entry_file_resident_after_engine"] = fr.resident  // page cache after the factory's pread load + engine
    }
    for (k, v) in memAfterEngine.record("mem_after_engine_") { r[k] = v }
    for (k, v) in memAfterWeights.record("mem_after_weights_") { r[k] = v }
    for (k, v) in memBeforeRequest.record("mem_before_request_") { r[k] = v }
    for (k, v) in memAfterRequest.record("mem_after_request_") { r[k] = v }
    for (k, v) in ProcessMemorySnapshot.delta(memBeforeRequest, memAfterRequest, "mem_request_delta_") { r[k] = v }
    for (k, v) in hostBeforeRequest.record("host_before_request_") { r[k] = v }
    for (k, v) in hostAfterRequest.record("host_after_request_") { r[k] = v }
    if let s = sampled {
        r["mem_request_max_phys_footprint"] = s.maxFootprint
        r["mem_request_max_physical_estimate"] = s.maxPhysicalEstimate ?? NSNull()
        r["mem_request_min_weights_resident"] = s.minWeightsResident ?? NSNull()
        r["mem_request_max_weights_resident"] = s.maxWeightsResident ?? NSNull()
        r["mem_request_max_compressed"] = s.maxCompressed
        r["mem_request_samples"] = s.samples
        r["mem_request_residency_samples"] = s.residencySamples
        // EXP-0048 field name kept so its summaries read these records too.
        r["phys_footprint_request_max_bytes"] = s.maxFootprint
    }
    if stamps.count > 34 {  // EXP-0062: decode rate without the first 32 tokens (compare pressure_second_*)
        r["decode_tps_after_32"] = Double(stamps.count - 33) / secs(stamps[32], stamps[stamps.count - 1])
    }
    r["memory_definitions"] = ProcessMemorySnapshot.definitions
    if let st = selfTest { r["mlx_alias_selftest"] = st }
    if let probe = pressureProbe {
        for (k, v) in try nativePressureProbe(
            probe, model: prefillModel, engine: e, runner: runner, spec: spec, prompt: prompt, firstIds: ids,
            device: ctx.device)
        {
            r[k] = v
        }
    }
    for (k, v) in ctx.stages.totals { r["native_stage_" + k + "_s"] = v }
    if stamps.count > 1 { r["native_stage_first_native_step_s"] = secs(stamps[0], stamps[1]) }
    // EXP-0035: speculation fields (counts; per-trial accepted tokens per pass, passes, width histogram).
    r["spec"] = opts.spec
    if let s = spec, let st = specStats {
        func hist(_ h: [Int]) -> [String: Int] {
            Dictionary(uniqueKeysWithValues: h.enumerated().filter { $0.element > 0 }.map { (String($0.offset), $0.element) })
        }
        r["loop"] = "native-spec-lookup"
        r["spec_width"] = s.width
        r["spec_ngram_max"] = s.ngramMax
        r["spec_ngram_min"] = s.ngramMin
        r["spec_passes"] = st.passes
        r["spec_draft_passes"] = st.draftPasses
        r["spec_drafted"] = st.drafted
        r["spec_accepted"] = st.accepted
        r["spec_rollback_passes"] = st.rollbackPasses
        r["spec_emitted"] = st.emitted
        r["spec_plain"] = opts.specPlain
        r["spec_policy"] = opts.specPolicy
        if let pol = s.lastPolicy {
            r["spec_policy_probes"] = pol.probes
            r["spec_policy_acceptance_by_bucket"] = zip(pol.succ, pol.fail).map { $0 / ($0 + $1) }
            r["spec_policy_cost_by_width"] = (1 ... s.width).map { pol.cost($0) }
        }
        if let p2 = s.lastPolicy2 {
            // EXP-0045 adaptive2 diagnostics: decisions [plain, W2, W4, W8, W16, stop-stretch, continue-stretch].
            r["spec_policy2_decisions"] = p2.decisions
            r["spec_policy2_ledger"] = p2.ledger
            r["spec_policy2_worst_slack"] = p2.worstSlack
            r["spec_policy2_shadow_observations"] = p2.shadowObservations
            r["spec_policy2_cost_table"] = [
                "t0": s.costModel.t0, "t1": s.costModel.t1, "h": s.costModel.h, "r0": s.costModel.r0,
                "r1": s.costModel.r1, "r2": s.costModel.r2, "sigma": s.costModel.sigma,
                "two_pass_keys": Double(s.costModel.twoPassKeys), "row_scale": s.costModel.rowScale,
            ]
        }
        if s.recordTrace {
            // EXP-0045: [kind, at, rows, drafted, accepted, offered, match_length, plain_tokens] per event.
            r["spec_trace"] = s.lastTrace.map {
                [$0.kind, $0.at, $0.rows, $0.drafted, $0.accepted, $0.offered, $0.matchLength, $0.plainTokens] as [Any]
            }
        }
        r["spec_plain_stretches"] = st.plainStretches
        r["spec_plain_tokens"] = st.plainTokens
        r["spec_plain_gpu_s_total"] = st.plainGPUSeconds
        r["spec_tokens_per_pass"] = Double(st.emitted - st.plainTokens) / Double(max(st.passes, 1))
        r["spec_tokens_per_forward"] = Double(st.emitted) / Double(max(st.passes + st.plainTokens, 1))
        r["spec_accepted_per_pass"] = Double(st.accepted) / Double(max(st.passes, 1))
        r["spec_accept_rate"] = st.drafted > 0 ? Double(st.accepted) / Double(st.drafted) as Any : NSNull()
        r["spec_width_histogram"] = hist(st.widthHistogram)
        r["spec_accept_histogram"] = hist(st.acceptHistogram)
        r["spec_gpu_s_total"] = st.gpuSeconds
        r["spec_draft_s_total"] = st.draftSeconds
        r["native_command_buffers"] = st.passes + st.plainTokens
        r["spec_definition"] =
            "prompt lookup (n-gram nMax..nMin over prompt + output) drafts up to width-1 tokens, one M-row native "
            + "forward verifies [last] + draft, GPU accept, rollback = cache length; passes after the MLX first token; "
            + "draft-free stretches: static plan with --inflight steps in flight (spec_plain plan) or one-row verify "
            + "passes (verify); tokens_per_pass = tokens emitted by verify passes / passes; tokens_per_forward = "
            + "(gen_len - 1) / (passes + plain steps); accepted_per_pass = accepted drafts / passes"
    }
    if let widths = opts.specCost {
        // EXP-0035 development diagnostic (never a result): GPU time of an M-row verify forward at cache length C =
        // prompt length vs one static-plan decode step at the same C, both fed the greedy continuation, interleaved
        // per rep (3 warm-up reps). c_n(M) = median verify(M) / median plan step.
        let C = prompt.count
        let v = try spec?.verifier ?? VerifyRunner(model: e, maxM: costRows)
        var fed = ids.prefix(costRows).map { UInt32($0) }
        while fed.count < costRows { fed.append(UInt32(1000 + fed.count)) }
        var planGPU: [Double] = [], planWall: [Double] = []
        var verGPU: [Int: [Double]] = [:], verWall: [Int: [Double]] = [:]
        for rep in 0 ..< (3 + opts.specCostReps) {
            e.setPosition(C)
            let w0 = now()
            try runner.run(first: fed[0], steps: 1, forced: { _ in nil }, onResult: { _, _, _ in true })
            let w1 = now()
            if rep >= 3 {
                planGPU.append(runner.gpuSeconds)
                planWall.append(secs(w0, w1))
            }
            for M in widths {
                e.setPosition(C)
                let v0 = now()
                try v.forward(Array(fed[0 ..< M]))
                let v1 = now()
                if rep >= 3 {
                    verGPU[M, default: []].append(v.lastGPUSeconds)
                    verWall[M, default: []].append(secs(v0, v1))
                }
            }
        }
        e.setPosition(C)
        func med(_ x: [Double]) -> Double {
            let s = x.sorted()
            return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
        }
        let p = med(planGPU)
        var cn: [String: Double] = [:], gm: [String: Double] = [:], wm: [String: Double] = [:]
        for M in widths {
            let g = med(verGPU[M]!)
            gm[String(M)] = g
            wm[String(M)] = med(verWall[M]!)
            cn[String(M)] = g / p
        }
        r["spec_cost_cache_len"] = C
        r["spec_cost_reps"] = opts.specCostReps
        r["spec_cost_plan_step_gpu_s_median"] = p
        r["spec_cost_plan_step_wall_s_median"] = med(planWall)
        r["spec_cost_verify_gpu_s_median"] = gm
        r["spec_cost_verify_wall_s_median"] = wm
        r["spec_cost_c_n"] = cn
        r["spec_cost_definition"] =
            "development diagnostic, not a result: median GPU time of one M-row verify forward at cache length "
            + "prompt_len / median GPU time of one static-plan decode step at the same length"
        if opts.specOpRounds > 0 {
            // EXP-0035 revision 1 development diagnostic: per-op-class GPU time of each verify width, rounds interleaved.
            var t: [Int: [String: [Double]]] = [:]
            var n: [String: [String: Int]] = [:]
            for _ in 0 ..< opts.specOpRounds {
                for M in widths {
                    e.setPosition(C)
                    for (op, s, d) in try v.profileOps(m: M, pos: C, reps: opts.specCostReps) {
                        t[M, default: [:]][op, default: []].append(s)
                        n[String(M), default: [:]][op] = d
                    }
                }
            }
            e.setPosition(C)
            var om: [String: [String: Double]] = [:]
            for (M, ops) in t {
                for (op, xs) in ops { om[String(M), default: [:]][op] = med(xs) }
            }
            r["spec_op_gpu_s_median"] = om
            r["spec_op_dispatches"] = n
            r["spec_op_rounds"] = opts.specOpRounds
            r["spec_op_definition"] =
                "development diagnostic, not a result: per op class (all layers) of one M-row verify forward at cache "
                + "length prompt_len, GPU time of spec_cost_reps forwards of that class alone in one serial command "
                + "buffer / spec_cost_reps, median over rounds; all = the whole forward measured the same way"
        }
    }
    return r
}

// MARK: - EXP-0042: MLX's KV cache shared with native decode and speculation (hand back, growth)

/// nativePrefillHandoff (NativeHandoff.swift) that also returns MLX's cache when the engine decodes in it in place
/// (empty otherwise, so the copy path releases MLX's cache exactly as before).
func nativePrefillHandoffKeepingCache(
    model: any LanguageModel, engine e: NativeQwen3, prompt: [Int32], prefillStep: Int
) throws -> (first: Int, facts: [String: Any], cache: [KVCache]) {
    let stages = StageTimes()
    let (first, cache, remCount) = try nativeMLXPrefill(
        model: model, prompt: prompt, prefillStep: prefillStep, stages: stages, engine: e)
    var facts = try nativeHandoffCache(cache, engine: e, expected: prompt.count, stages: stages)
    facts["prepare_remaining_tokens"] = remCount
    facts["first_token_from"] = "mlx (TokenIterator's first step, one call over the prompt remainder)"
    for (name, s) in stages.totals { facts["stage_" + name + "_s"] = s }
    return (first, facts, facts["handoff_path"] as? String == "in-place" ? cache : [])
}

/// One native generation of genLen - 1 tokens after MLX's first token: speculation (spec != nil) or the static plan,
/// tokens passed to `emit` in order. With MLX's cache attached in place (non-empty `cache`):
/// - the attached storage gets a grow handler (mlxGrowInPlaceKV); when the storage cannot hold the rest of the
///   request (only with OSCILLA_KV_PRESIZE, since BaselineBench pre-sizes to the whole request), the generation runs in
///   segments: the first ends `reserve` rows before the end of the storage (so the verify width shrinks near the limit,
///   lossless), the storage grows once to the whole request, and the next segment's first verify window straddles the
///   old capacity. Speculation segments rebuild the lookup index from prompt + emitted tokens (same index).
/// - OSCILLA_KV_HANDBACK_AFTER=N (diagnostic): native decoding stops after N tokens in all (MLX's first included), MLX's
///   cache is handed back (offset := engine length, engine detached) and stock MLX decodes the rest greedily.
/// - handBack: at the end, MLX's cache is handed back the same way (MLX's state consistent with what was decoded).
/// Without an attached cache (copy mode) or without either switch: one call, as before EXP-0042.
func nativeGenerateInPlaceAware(
    model: any LanguageModel, cache: [KVCache], engine e: NativeQwen3, runner: PlanRunner, spec: SpecDecoder?,
    prompt: [UInt32], first: Int, genLen: Int, handBack: Bool, emit: (UInt32) -> Void
) throws -> (specStats: SpecDecoder.Stats?, facts: [String: Any]) {
    var facts: [String: Any] = [:]
    let env = ProcessInfo.processInfo.environment
    var inPlace = !cache.isEmpty
    if inPlace, let s = spec {
        // A verify runner that cannot append to this storage (one without head strides) is not a reason to fail the
        // request: copy MLX's positions 0 ..< length into the engine arena (the EXP-0033 GPU copy) and speculate there.
        do { try s.verifier.checkStorage() } catch NativeError.unsupported(let why) {
            let kv = e.kv
            let src = { (r: BufferRef) in NativeQwen3.HandoffSource(r, headStride: kv.headStride, posStride: kv.posStride) }
            let cb = try e.commitPrefillCopy(n: e.position, keys: kv.keys.map(src), values: kv.values.map(src))
            cb.waitUntilCompleted()
            if let err = cb.error { throw err }
            withExtendedLifetime((kv, cache)) {}
            facts["kv_spec_fallback_reason"] = why
            facts["kv_spec_fallback_path"] = "gpu-copy"
            facts["kv_storage"] = e.kv.label  // the storage decoded in (the prefill handoff's fact named MLX's)
            inPlace = false
        }
    }
    if inPlace {
        e.setKVGrowHandler { [unowned e] need, pos in
            try mlxGrowInPlaceKV(cache, engine: e, minCapacity: need, position: pos)
        }
        facts["kv_presize_capacity"] = e.kvCapacity
    }
    let handBackAfter = inPlace ? env["OSCILLA_KV_HANDBACK_AFTER"].flatMap { Int($0) } : nil
    let nativeEnd = max(1, min(genLen, handBackAfter ?? genLen))
    let reserve = max(1, ((spec?.width ?? 1) + 1) / 2)
    var emitted: [UInt32] = [UInt32(first)]  // MLX's first token, then every emitted token
    emitted.reserveCapacity(genLen)
    var stats: SpecDecoder.Stats? = nil
    var grownTo: [Int] = []
    var segments = 0
    // With OSCILLA_KV_HANDBACK_AFTER the generation is asked for the whole request and STOPPED after nativeEnd tokens,
    // as a stop token would stop it: the stop can fall inside a verify pass's group (the rest of the group is accepted
    // in the cache but dropped) and a plain stretch's steps in flight still run, so the engine's length can exceed
    // the kept tokens and rows above the kept length are dead. The hand back uses the kept length.
    let stopping = nativeEnd < genLen
    while emitted.count < nativeEnd {
        let want = genLen - emitted.count
        var room = e.kvCapacity - e.position  // rows this segment may write: emitting n tokens writes n rows
        if room < want && room <= reserve {
            try e.ensureKVCapacity(prompt.count + genLen)  // grows attached storage; else contextFull, as before
            Memory.clearCache()  // the old storage is unreferenced now: return it instead of keeping it in MLX's pool
            grownTo.append(e.kvCapacity)
            room = e.kvCapacity - e.position
        }
        let n = room >= want ? want : room - reserve
        precondition(n > 0)
        let last = emitted[emitted.count - 1]
        segments += 1
        if let s = spec {
            precondition(e.position == prompt.count + emitted.count - 1)
            let st = try s.generate(
                prompt: emitted.count == 1 ? prompt : prompt + emitted.dropLast(), first: last, count: n,
                onEmit: { toks in
                    for t in toks where emitted.count < nativeEnd {
                        emit(t)
                        emitted.append(t)
                    }
                    return !stopping || emitted.count < nativeEnd
                })
            stats = stats.map { mergeSpecStats($0, st) } ?? st
        } else {
            try runner.run(
                first: last, steps: n, forced: { _ in nil },
                onResult: { _, tok, _ in
                    emit(tok)
                    emitted.append(tok)
                    return !stopping || emitted.count < nativeEnd
                })
        }
        if stopping && emitted.count >= nativeEnd { break }
    }
    // Cache length that matches the kept tokens: prompt + every kept token but the last (MLX's next input).
    let keptLength = prompt.count + emitted.count - 1
    precondition(keptLength <= e.position)
    if inPlace {
        facts["kv_segments"] = segments
        facts["kv_grow_capacities"] = grownTo
        facts["kv_grow_count_engine_total"] = e.kvGrowCount
    }
    if inPlace && (handBack || emitted.count < genLen) {
        if emitted.count < genLen {
            // Diagnostic: rows written above the length (rejected verify rows; pre-sized storage is zeros and plain
            // steps never run past the length) among the next 16 positions, layer 0 K, head 0: the rows stock MLX's
            // continuation must ignore and overwrite.
            let s = e.kv, hd = e.config.head_dim
            let p = (s.keys[0].buffer.contents() + s.keys[0].offset).bindMemory(to: UInt16.self, capacity: 1)
            facts["kv_dead_rows_above_offset"] = (keptLength ..< min(keptLength + 16, s.capacity)).filter { pos in
                (0 ..< hd).contains { p[pos * s.posStride + $0] != 0 }
            }.count
            facts["kv_engine_length_at_handback"] = e.position
        }
        let off = mlxHandBackKV(cache, engine: e, length: keptLength)
        facts["kv_handback_offset"] = off
        facts["kv_handback_after_tokens"] = emitted.count
        if emitted.count < genLen {
            // Mid-turn hand back (diagnostic): stock MLX continues from the shared cache.
            facts["kv_mlx_continued_tokens"] = genLen - emitted.count
            var y = Int(emitted[emitted.count - 1])
            for _ in emitted.count ..< genLen {
                y = mlxGreedyStep(model: model, cache: cache, token: y)
                emit(UInt32(y))
                emitted.append(UInt32(y))
            }
            facts["kv_mlx_offset_end"] = cache.first?.offset ?? -1
        }
    }
    return (stats, facts)
}

/// Hands MLX's cache back from native decode: every layer's offset := `length`, the cache length of the tokens the
/// caller keeps (prompt + kept tokens - 1; at most the engine's length, smaller after a stop inside a verify group or
/// with plain steps in flight). Rows at and above it (rejected verify rows, dropped tokens) are dead in MLX too:
/// KVCacheSimple reads only [..< offset] and its update overwrites from offset. Then the engine detaches (drops its
/// no-copy aliases and the grow handler). Precondition: no native command buffer in flight (generation calls return
/// with none). Returns the offset.
func mlxHandBackKV(_ cache: [KVCache], engine e: NativeQwen3, length n: Int) -> Int {
    precondition(n <= e.position, "hand back length \(n) beyond the engine's length \(e.position)")
    for c in cache {
        guard let s = c as? KVCacheSimple, let k = s.innerState().first else {
            preconditionFailure("in-place cache layers are KVCacheSimple")
        }
        precondition(n <= k.dim(2), "engine length \(n) beyond the storage capacity \(k.dim(2))")
        s.offset = n
    }
    e.detachKV()
    return n
}

/// Grow handler for MLX's cache attached in place: every layer's KVCacheSimple storage is replaced by storage of
/// roundup(minCapacity, step) positions (step = KVCacheSimple.step, 256: MLX's own growth granularity) holding an exact
/// copy of positions 0 ..< position (MLX concatenate of the live rows and zeros; the dead rows above the length are not
/// copied), installed with offset = position, evaluated, and wrapped without a copy (mlxInPlaceStorage). One copy per
/// growth to the whole need, where MLX's update would concatenate a copy of the whole cache every 256 positions.
func mlxGrowInPlaceKV(_ cache: [KVCache], engine e: NativeQwen3, minCapacity: Int, position: Int) throws
    -> (storage: NativeQwen3.KVStorage, holder: Any?)
{
    var arrays: [MLXArray] = []
    for (l, c) in cache.enumerated() {
        let inner = c.innerState()
        guard let s = c as? KVCacheSimple, inner.count == 2, position <= inner[0].dim(2) else {
            throw NSError(domain: "native", code: 6, userInfo: [NSLocalizedDescriptionKey: "layer \(l): cannot grow"])
        }
        let cap = ((minCapacity + s.step - 1) / s.step) * s.step
        var pair: [MLXArray] = []
        for a in inner {
            let tail = MLXArray.zeros([a.dim(0), a.dim(1), cap - position, a.dim(3)], dtype: a.dtype)
            pair.append(concatenated([a[.ellipsis, ..<position, 0...], tail], axis: 2))
        }
        s.state = pair  // offset = cap
        s.trim(cap - position)  // offset = position
        arrays += pair
    }
    eval(arrays)
    switch mlxInPlaceStorage(cache, engine: e, expected: position) {
    case .success(let (storage, hold)): return (storage, hold)
    case .failure(let err):
        throw NSError(domain: "native", code: 7, userInfo: [NSLocalizedDescriptionKey: "grown cache: " + err.message])
    }
}

/// One stock MLX greedy decode step on `cache` (what TokenIterator.step does for greedy: one-token forward, argmax of
/// the last position's logits). Returns the next token.
func mlxGreedyStep(model: any LanguageModel, cache: [KVCache], token: Int) -> Int {
    let t = LMInput.Text(tokens: MLXArray([Int32(token)]))
    let out = withPreparedCache(cache, lengths: t.sequenceLengths) {
        model.nextTokenLogits(t[text: .newAxis], cache: cache, state: nil)
    }
    let y = argMax(out.logits[0, -1], axis: -1)
    eval(y)
    return y.item(Int.self)
}

/// Sum of the counters of two speculation runs (segments of one generation).
func mergeSpecStats(_ a: SpecDecoder.Stats, _ b: SpecDecoder.Stats) -> SpecDecoder.Stats {
    var r = a
    r.passes += b.passes
    r.draftPasses += b.draftPasses
    r.drafted += b.drafted
    r.accepted += b.accepted
    r.rollbackPasses += b.rollbackPasses
    r.emitted += b.emitted
    r.plainStretches += b.plainStretches
    r.plainTokens += b.plainTokens
    for i in r.widthHistogram.indices where i < b.widthHistogram.count { r.widthHistogram[i] += b.widthHistogram[i] }
    for i in r.acceptHistogram.indices where i < b.acceptHistogram.count { r.acceptHistogram[i] += b.acceptHistogram[i] }
    r.gpuSeconds += b.gpuSeconds
    r.plainGPUSeconds += b.plainGPUSeconds
    r.draftSeconds += b.draftSeconds
    return r
}

/// EXP-0033: the process's phys_footprint now and its lifetime peak (task_vm_info ledger), or nil.
func physFootprintBytes() -> (now: Int, peak: Int)? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? (Int(info.phys_footprint), Int(info.ledger_phys_footprint_peak)) : nil
}

// MARK: - EXP-0062 BEGIN single weight copy (MLX parameters as no-copy views of the engine's weights mapping)
// Self-contained block: needs only MLX, MLXNN, MLXLMCommon, MLXLLM, Metal, OscillaCore and the helpers now() / secs()
// (which the iOS app also defines), so the app can take it verbatim (experiments/EXP-0062/NOTES.md, phone handoff;
// the BEGIN / END markers delimit what to copy). Ported from EXP-0048 (bad666f6) onto c578e54e.
// Pinned-MLX traps (experiments/EXP-0048/PLAN.md): wrapping a pointer that is not page-aligned, or a dtype view at an
// offset that is not a multiple of the dtype size, COPIES silently; MLX's active/peak memory counts a wrapped buffer
// like an allocation. So the proof of "no copy" is the pointer check over every parameter (mlxParametersInMapping) and
// phys_footprint, never Memory.activeMemory. And "no copy" is about the CHARGED footprint: the mapped pages are still
// physically resident while decode runs (mem_*_weights_resident).

/// How the MLX model used for prefill holds its weights. env OSCILLA_MLX_WEIGHTS; default copy (unchanged).
///   copy        the factory's loaded copy;
///   alias       after the engine exists, the loaded model's parameters are replaced by views of the engine's mapping
///               and MLX's copies are released (the load still makes the copy transiently);
///   alias-build the prefill model is built directly over the mapping (no copy at any point); in BaselineBench it is
///               also compared with the factory model, whose copy is then released as in alias.
enum MLXWeightsMode: String, Sendable {
    case copy
    case alias
    case aliasBuild = "alias-build"

    static func fromEnvironment(_ env: [String: String] = ProcessInfo.processInfo.environment) throws -> MLXWeightsMode {
        let v = env["OSCILLA_MLX_WEIGHTS"].flatMap { $0.isEmpty ? nil : $0 } ?? "copy"
        guard let m = MLXWeightsMode(rawValue: v) else {
            throw MLXAliasError("OSCILLA_MLX_WEIGHTS=\(v): expected copy, alias or alias-build")
        }
        return m
    }
}

struct MLXAliasError: Error, CustomStringConvertible {
    let description: String
    init(_ s: String) { description = s }
}

func mlxDType(safetensors s: String) -> DType? {
    switch s {
    case "U8": .uint8
    case "I8": .int8
    case "BOOL": .bool
    case "U16": .uint16
    case "I16": .int16
    case "F16": .float16
    case "BF16": .bfloat16
    case "U32": .uint32
    case "I32": .int32
    case "F32": .float32
    case "U64": .uint64
    case "I64": .int64
    case "F64": .float64
    default: nil
    }
}

/// The file's tensors as MLX arrays: ONE uint32 MLXArray wraps the whole page-aligned mapping without a copy
/// (MLXArray(rawPointer:) -> newBuffer(bytesNoCopy:)), one view (slice -> dtype view -> reshape) per tensor. Tensors
/// the plan rejects are absent (the caller keeps its own copy of them). The wrap's finalizer holds `file`, so the
/// mapping outlives every MLX view.
func mlxMappedWeights(file: SafeTensorsFile) throws -> (weights: [String: MLXArray], plan: MappedTensorViewPlan) {
    let plan = try MappedTensorViewPlan(tensors: file.tensors, mappingLength: file.mappingLength)
    let maxLen = file.buffer.device.maxBufferLength
    guard file.mappingLength <= maxLen else {
        // MLX would copy (or fail) rather than wrap: refuse instead of silently holding a second copy.
        throw MLXAliasError("mapping \(file.mappingLength) B exceeds MTLDevice.maxBufferLength \(maxLen) B")
    }
    let whole = MLXArray(rawPointer: file.mappingBase, [plan.wholeWords], dtype: .uint32) {
        withExtendedLifetime(file) {}
    }
    var w: [String: MLXArray] = [:]
    for (name, v) in plan.views {
        guard let dt = mlxDType(safetensors: v.dtype) else { continue }
        var a = whole[v.wordStart ..< (v.wordStart + v.wordCount)]
        if dt != .uint32 { a = a.view(dtype: dt) }
        if a.size != v.elementCount { a = a[0 ..< v.elementCount] }
        w[name] = a.reshaped(v.shape)
    }
    return (w, plan)
}

/// Where an evaluated MLX array's storage starts (nil for empty arrays). No byte is read (Data(bytesNoCopy:)).
func mlxStorageStart(_ a: MLXArray) -> UnsafeRawPointer? {
    let d = a.asData(access: .noCopy)
    return d.data.withUnsafeBytes { $0.baseAddress.map { UnsafeRawPointer($0) } }
}

/// Every parameter of `model`: is its storage inside the engine's mapping? Arrays of <= 14 bytes cannot be checked
/// this way (Foundation stores them inline, i.e. copies them) and are counted separately.
func mlxParametersInMapping(model: any LanguageModel, file: SafeTensorsFile)
    -> (inside: Int, outside: [String], bytesInside: Int, bytesOutside: Int, unverifiable: Int)
{
    var inside = 0, bytesIn = 0, bytesOut = 0, small = 0
    var outside: [String] = []
    for (k, a) in model.parameters().flattened() {
        let n = a.nbytes
        if n <= 14 {
            small += 1
            continue
        }
        if let p = mlxStorageStart(a), file.mappingContains(p, bytes: n) {
            inside += 1
            bytesIn += n
        } else {
            outside.append(k)
            bytesOut += n
        }
    }
    return (inside, outside.sorted(), bytesIn, bytesOut, small)
}

/// A-swap: replaces every parameter of an already-loaded MLX model whose name, shape and dtype match a no-copy view
/// of `file` (after the model's own prepareCheckpoint, i.e. the same sanitize as stock), then evaluates the model,
/// waits for the GPU and clears MLX's buffer cache so the released copies leave the process. Parameters without a
/// matching view keep their copy (reported: the unaligned-file fallback). Returns facts prefixed mlx_alias_.
func mlxAliasWeights(model: any LanguageModel, file: SafeTensorsFile) throws -> [String: Any] {
    let t0 = now()
    let fpBefore = ProcessMemorySnapshot.take().physFootprint
    let activeBefore = Memory.activeMemory
    var steps: [String: Any] = [:]  // footprint after each step (to locate what the swap allocates or keeps)
    func mark(_ s: String) { steps[s] = ProcessMemorySnapshot.take().physFootprint }
    let (mapped, plan) = try mlxMappedWeights(file: file)
    let prepared = try model.prepareCheckpoint(ModelCheckpoint(weights: mapped)).weights
    mark("1_views_prepared")
    var update: [String: MLXArray] = [:]
    var kept: [String] = []
    var keptBytes = 0
    for (k, old) in model.parameters().flattened() {
        if let a = prepared[k], a.shape == old.shape, a.dtype == old.dtype {
            update[k] = a
        } else {
            kept.append(k)
            keptBytes += old.nbytes
        }
    }
    try model.update(parameters: ModuleParameters.unflattened(update), verify: [.shapeMismatch])
    mark("2_updated")
    eval(model)
    mark("3_evaluated")
    // Wait for every in-flight GPU command buffer (they may still hold the released copies), then clear.
    MLX.Stream.gpu.synchronize()
    Memory.clearCache()
    mark("4_cache_cleared")
    let fpAfter = ProcessMemorySnapshot.take().physFootprint
    let chk = mlxParametersInMapping(model: model, file: file)
    return [
        "mlx_alias_s": secs(t0, now()),
        "mlx_alias_mapping_bytes": file.mappingLength,
        "mlx_alias_max_buffer_length": file.buffer.device.maxBufferLength,
        "mlx_alias_plan_views": plan.views.count,
        "mlx_alias_plan_view_bytes": plan.viewBytes,
        "mlx_alias_plan_rejected": plan.rejected.count,
        "mlx_alias_plan_rejected_examples": Array(
            plan.rejected.sorted { $0.key < $1.key }.prefix(3).map { "\($0.key): \($0.value)" }),
        "mlx_alias_offset_alignment_histogram": Dictionary(
            uniqueKeysWithValues: plan.offsetAlignmentHistogram.map { (String($0.key), $0.value) }),
        "mlx_alias_params_replaced": update.count,
        "mlx_alias_params_kept_copy": kept.count,
        "mlx_alias_kept_copy_bytes": keptBytes,
        "mlx_alias_kept_copy_examples": Array(kept.sorted().prefix(3)),
        "mlx_alias_params_inside_mapping": chk.inside,
        "mlx_alias_params_outside_mapping": chk.outside.count,
        "mlx_alias_bytes_inside_mapping": chk.bytesInside,
        "mlx_alias_bytes_outside_mapping": chk.bytesOutside,
        "mlx_alias_outside_examples": Array(chk.outside.prefix(3)),
        "mlx_alias_params_unverifiable_small": chk.unverifiable,
        "mlx_alias_mlx_active_before": activeBefore,
        "mlx_alias_mlx_active_after": Memory.activeMemory,
        "mlx_alias_mlx_cache_after": Memory.cacheMemory,
        "mlx_alias_mlx_active_definition":
            "MLX allocator active bytes; COUNTS the wrapped mapping (make_buffer), so it is not a copy indicator",
        "mlx_alias_footprint_steps": steps,
        "mlx_alias_footprint_before": fpBefore,
        "mlx_alias_footprint_after": fpAfter,
        "mlx_alias_footprint_drop": fpBefore - fpAfter,
    ]
}

/// A-build: the MLX model built directly over the mapping with the factory's own public steps for an LLM
/// (LLMModelFactory._load + loadWeights at mlx-swift-lm f7184693: createModel from config.json, checkpoint with the
/// config's per-layer quantization, prepareCheckpoint (sanitize), quantize the layers that have scales, update with
/// verify .all, prepare(), eval, clearCache). Not replicated, because they do not change the model's arrays or
/// forward: generation_config suppress tokens (sampling only; native's first token is MLX's argmax), tokenizer,
/// chat conventions. Weight components / excluded namespaces are not handled (none for Qwen3; a model that has them
/// fails verify .all loudly). Tensors the plan rejects are missing, so verify .all fails loudly for them too: A-build
/// has no copy fallback (use alias for such files).
func mlxModelOverMapping(directory: URL, file: SafeTensorsFile) async throws -> any LanguageModel {
    let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
    let model = try await LLMModelFactory.shared.typeRegistry.createModel(
        configuration: configData, modelType: base.modelType)
    let (mapped, _) = try mlxMappedWeights(file: file)
    let checkpoint = try model.prepareCheckpoint(
        ModelCheckpoint(weights: mapped, perLayerQuantization: base.perLayerQuantization))
    let weights = checkpoint.weights
    if let plq = checkpoint.perLayerQuantization {
        quantize(model: model) { path, _ in
            guard weights["\(path).scales"] != nil else { return nil }
            return plq.quantization(layer: path)?.asTuple
        }
    }
    try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
    try model.prepare()
    eval(model)
    MLX.Stream.gpu.synchronize()
    Memory.clearCache()
    return model
}

/// Synchronous bridge (runNativeTrial is synchronous), as benchLoadModelSync in the iOS app.
func mlxModelOverMappingSync(directory: URL, file: SafeTensorsFile) throws -> any LanguageModel {
    final class Box: @unchecked Sendable { var r: Result<any LanguageModel, Error>? }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    Task.detached {
        do { box.r = .success(try await mlxModelOverMapping(directory: directory, file: file)) } catch {
            box.r = .failure(error)
        }
        sem.signal()
    }
    sem.wait()
    return try box.r!.get()
}

/// A-build check: the built model must equal the factory's - same parameter names, shapes, dtypes, byte-equal
/// arrays, and the same leaf module types with the same quantization (group size, bits, mode). Facts mlx_build_*.
func mlxCompareModels(_ factory: any LanguageModel, _ built: any LanguageModel) -> [String: Any] {
    let pa = Dictionary(factory.parameters().flattened(), uniquingKeysWith: { x, _ in x })
    let pb = Dictionary(built.parameters().flattened(), uniquingKeysWith: { x, _ in x })
    var mism: [String] = []
    for k in Set(pa.keys).union(pb.keys).sorted() {
        guard let a = pa[k], let b = pb[k] else {
            mism.append("\(k): only in \(pa.keys.contains(k) ? "factory" : "built")")
            continue
        }
        if a.shape != b.shape || a.dtype != b.dtype {
            mism.append("\(k): \(a.shape) \(a.dtype) vs \(b.shape) \(b.dtype)")
        } else if !a.arrayEqual(b).item(Bool.self) {
            mism.append("\(k): values differ")
        }
    }
    func desc(_ m: Module) -> String {
        var s = String(describing: type(of: m))
        if let q = m as? Quantized { s += " g\(q.groupSize) b\(q.bits) \(q.mode)" }
        return s
    }
    let la = Dictionary(factory.leafModules().flattened().map { ($0.0, desc($0.1)) }, uniquingKeysWith: { x, _ in x })
    let lb = Dictionary(built.leafModules().flattened().map { ($0.0, desc($0.1)) }, uniquingKeysWith: { x, _ in x })
    let leafMism = Set(la.keys).union(lb.keys).sorted().filter { la[$0] != lb[$0] }
    return [
        "mlx_build_params_compared": Set(pa.keys).union(pb.keys).count,
        "mlx_build_param_mismatches": mism.count,
        "mlx_build_param_mismatch_examples": Array(mism.prefix(3)),
        "mlx_build_leaf_modules_compared": Set(la.keys).union(lb.keys).count,
        "mlx_build_leaf_mismatches": leafMism.count,
        "mlx_build_leaf_mismatch_examples": Array(leafMism.prefix(3).map { "\($0): \(la[$0] ?? "-") vs \(lb[$0] ?? "-")" }),
    ]
}
// MARK: - EXP-0062 END single weight copy

// MARK: - EXP-0062: self test of the alias route (OSCILLA_MLX_ALIAS_SELFTEST=1)
// The MLX side cannot be unit tested in a SwiftPM test target writable by this role (the MLX code lives in
// BaselineBench; tests/OscillaKernelsTests has no MLX), so it is checked here with real MLX and Metal, on synthetic
// files: (1) a 16-aligned file: every tensor a view inside the mapping, values equal to the file bytes on the CPU and
// after a GPU op; (2) the unaligned-file fallback: a file whose data section starts at 2 mod 4 gives no views (every
// tensor rejected with a reason), the engine's own loader refuses it, and MLX's copy loader reads the same values;
// (3) a mixed file: aligned tensors alias, one U32 at 2 mod 4 is rejected and only it falls back. Throws on any failure.

/// One synthetic tensor (name, dtype, shape, bytes).
private struct SelfTestTensor {
    let name: String
    let dtype: String
    let shape: [Int]
    let bytes: [UInt8]
}

private func selfTestWrite(_ ts: [SelfTestTensor], dataStartMod16: Int, to url: URL) throws {
    var parts: [String] = []
    var off = 0
    for t in ts {
        let shape = t.shape.map(String.init).joined(separator: ",")
        parts.append("\"\(t.name)\":{\"dtype\":\"\(t.dtype)\",\"shape\":[\(shape)],\"data_offsets\":[\(off),\(off + t.bytes.count)]}")
        off += t.bytes.count
    }
    var header = "{" + parts.joined(separator: ",") + "}"
    while (8 + header.utf8.count) % 16 != dataStartMod16 { header += " " }
    var d = Data()
    var n = UInt64(header.utf8.count).littleEndian
    withUnsafeBytes(of: &n) { d.append(contentsOf: $0) }
    d.append(contentsOf: Array(header.utf8))
    for t in ts { d.append(contentsOf: t.bytes) }
    try d.write(to: url)
}

private func selfTestBytes(_ n: Int, seed: UInt8) -> [UInt8] { (0 ..< n).map { UInt8(truncatingIfNeeded: $0 &* 37 &+ Int(seed)) } }

private func mlxBytes(_ a: MLXArray) -> [UInt8] { [UInt8](a.asData(access: .copy).data) }

func mlxAliasSelfTest() throws -> [String: Any] {
    guard let dev = MTLCreateSystemDefaultDevice() else { throw MLXAliasError("self test: no Metal device") }
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("oscilla-e62-selftest-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    var failures: [String] = []
    var facts: [String: Any] = [:]
    // Sizes keep every tensor 16-aligned in the aligned file except the odd-sized ones placed last.
    let aligned = [
        SelfTestTensor(name: "w.u32", dtype: "U32", shape: [4, 8], bytes: selfTestBytes(128, seed: 1)),
        SelfTestTensor(name: "s.bf16", dtype: "BF16", shape: [8, 1], bytes: selfTestBytes(16, seed: 2)),
        SelfTestTensor(name: "f.f32", dtype: "F32", shape: [2, 2], bytes: selfTestBytes(16, seed: 3)),
        // > 14 bytes each: Foundation stores smaller Data inline, so their address could not be checked.
        SelfTestTensor(name: "n.bf16", dtype: "BF16", shape: [9], bytes: selfTestBytes(18, seed: 4)),
        SelfTestTensor(name: "b.u8", dtype: "U8", shape: [17], bytes: selfTestBytes(17, seed: 5)),
    ]
    // 1. aligned file
    let u1 = dir.appendingPathComponent("aligned.safetensors")
    try selfTestWrite(aligned, dataStartMod16: 0, to: u1)
    do {
        let f = try SafeTensorsFile(url: u1, device: dev, requireGPUAlignment: false, mapping: .sharedMapping)
        let (w, plan) = try mlxMappedWeights(file: f)
        // w @0, s @128, f @144, n @160 (18 B: the last word half used, trimmed), b.u8 @178 = 2 mod 4: rejected.
        facts["selftest_aligned_views"] = plan.views.count
        facts["selftest_aligned_rejected"] = plan.rejected.keys.sorted()
        if Set(plan.views.keys) != ["w.u32", "s.bf16", "f.f32", "n.bf16"] || Set(plan.rejected.keys) != ["b.u8"] {
            failures.append("aligned plan views \(plan.views.keys.sorted()) rejected \(plan.rejected.keys.sorted())")
        }
        for t in aligned where w[t.name] != nil {
            let a = w[t.name]!
            if a.shape != t.shape { failures.append("\(t.name) shape \(a.shape)") }
            guard let p = mlxStorageStart(a), f.mappingContains(p, bytes: t.bytes.count) else {
                failures.append("\(t.name) storage outside the mapping (copied)")
                continue
            }
            if p != (try f.rawPointer(t.name)) { failures.append("\(t.name) view at the wrong address") }
            if mlxBytes(a) != t.bytes { failures.append("\(t.name) CPU bytes differ") }
            // A GPU kernel reads the wrapped buffer at the view's offset: integer add of zero is bit-exact (a float
            // add would canonicalise NaN payloads and turn -0 into +0).
            let u = a.view(dtype: a.dtype.size == 2 ? .uint16 : a.dtype.size == 4 ? .uint32 : .uint8)
            let g = u + MLXArray.zeros(like: u)
            eval(g)
            if mlxBytes(g) != t.bytes { failures.append("\(t.name) GPU bytes differ") }
        }
    } catch { failures.append("aligned: \(error)") }
    // 2. unaligned-file fallback: data section at 2 mod 16 -> w, s, f, n at 2 mod 4 (rejected); b.u8 lands at
    //    2 + 178 = 180 = 0 mod 4 and is a view (a byte tensor needs only a word-aligned start).
    let u2 = dir.appendingPathComponent("unaligned.safetensors")
    try selfTestWrite(aligned, dataStartMod16: 2, to: u2)
    do {
        let f = try SafeTensorsFile(url: u2, device: dev, requireGPUAlignment: false, mapping: .sharedMapping)
        let (w, plan) = try mlxMappedWeights(file: f)
        facts["selftest_unaligned_views"] = plan.views.keys.sorted()
        facts["selftest_unaligned_rejected"] = plan.rejected.keys.sorted()
        if Set(w.keys) != ["b.u8"] || Set(plan.rejected.keys) != ["w.u32", "s.bf16", "f.f32", "n.bf16"] {
            failures.append("unaligned: views \(w.keys.sorted()) rejected \(plan.rejected.keys.sorted())")
        }
        if let b = w["b.u8"], mlxBytes(b) != aligned[4].bytes { failures.append("unaligned b.u8 view differs") }
        if plan.rejected.values.contains(where: { !$0.contains("not aligned") }) {
            failures.append("unaligned: unexpected reasons \(plan.rejected)")
        }
        // The fallback copy (what mlxAliasWeights keeps) holds the file's values.
        let copies = try loadArrays(url: u2)
        for t in aligned where mlxBytes(copies[t.name]!) != t.bytes { failures.append("unaligned copy \(t.name) differs") }
        // The engine refuses such a file (c578e54e has no unaligned engine fallback).
        do {
            _ = try SafeTensorsFile(url: u2, device: dev, requireGPUAlignment: true, mapping: .sharedMapping)
            failures.append("engine accepted an unaligned file")
        } catch SafeTensorsError.alignment(_) {
            facts["selftest_unaligned_engine_refused"] = true
        }
    } catch { failures.append("unaligned: \(error)") }
    // 3. mixed: one U32 pushed to 2 mod 4 by a 2-byte tensor before it
    let mixed = [
        SelfTestTensor(name: "w.u32", dtype: "U32", shape: [4, 8], bytes: selfTestBytes(128, seed: 6)),
        SelfTestTensor(name: "pad.bf16", dtype: "BF16", shape: [1], bytes: selfTestBytes(2, seed: 7)),
        SelfTestTensor(name: "late.u32", dtype: "U32", shape: [4], bytes: selfTestBytes(16, seed: 8)),
    ]
    let u3 = dir.appendingPathComponent("mixed.safetensors")
    try selfTestWrite(mixed, dataStartMod16: 0, to: u3)
    do {
        let f = try SafeTensorsFile(url: u3, device: dev, requireGPUAlignment: false, mapping: .privateMapping)
        let (w, plan) = try mlxMappedWeights(file: f)
        facts["selftest_mixed_views"] = plan.views.keys.sorted()
        facts["selftest_mixed_rejected"] = plan.rejected.keys.sorted()
        if Set(plan.views.keys) != ["w.u32", "pad.bf16"] || Set(plan.rejected.keys) != ["late.u32"] {
            failures.append("mixed plan views \(plan.views.keys.sorted()) rejected \(plan.rejected.keys.sorted())")
        }
        for t in mixed where w[t.name] != nil && mlxBytes(w[t.name]!) != t.bytes { failures.append("mixed \(t.name)") }
        let copies = try loadArrays(url: u3)
        if mlxBytes(copies["late.u32"]!) != mixed[2].bytes { failures.append("mixed fallback copy differs") }
    } catch { failures.append("mixed: \(error)") }
    // 4. switch parsing
    if (try? WeightMapMode.fromEnvironment(["OSCILLA_WEIGHTS_MAP": "bogus"])) != nil { failures.append("map switch accepted bogus") }
    if (try? WeightMapMode.fromEnvironment([:])) != .privateMapping { failures.append("map switch default") }
    if (try? MLXWeightsMode.fromEnvironment(["OSCILLA_MLX_WEIGHTS": "aliased"])) != nil { failures.append("mlx switch accepted aliased") }
    if (try? MLXWeightsMode.fromEnvironment([:])) != .copy { failures.append("mlx switch default") }
    facts["selftest_failures"] = failures
    facts["selftest_pass"] = failures.isEmpty
    guard failures.isEmpty else { throw MLXAliasError("alias self test failed: \(failures)") }
    return facts
}

// MARK: - EXP-0062: pressure probe (OSCILLA_PRESSURE_PROBE=none|balloon)

enum PressureProbeMode: String, Sendable {
    case none
    case balloon

    static func fromEnvironment(_ env: [String: String] = ProcessInfo.processInfo.environment) throws -> PressureProbeMode? {
        guard let v = env["OSCILLA_PRESSURE_PROBE"], !v.isEmpty else { return nil }
        guard let m = PressureProbeMode(rawValue: v) else {
            throw MLXAliasError("OSCILLA_PRESSURE_PROBE=\(v): expected none or balloon")
        }
        return m
    }
}

/// H62-P: after the timed request, optionally evict the weights with an anonymous-memory balloon (released before
/// the next step), then run one more identical request and record its latency, page faults and residency. Fields
/// pressure_*. Diagnostic only (EC2 is not a timing machine; numbers are single runs).
func nativePressureProbe(
    _ probe: PressureProbeMode, model: any LanguageModel, engine e: NativeQwen3, runner: PlanRunner, spec: SpecDecoder?,
    prompt: [Int32], firstIds: [Int], device: MTLDevice
) throws -> [String: Any] {
    var f: [String: Any] = ["pressure_probe": probe.rawValue]
    let s0 = ProcessMemorySnapshot.take(weights: e.weights, device: device)
    for (k, v) in s0.record("pressure_before_") { f[k] = v }
    for (k, v) in HostVMSnapshot.take().record("pressure_host_before_") { f[k] = v }
    if probe == .balloon {
        let b = PressureBalloon()
        let cap = max(0, min(Int(ProcessInfo.processInfo.physicalMemory) - (6 << 30), 20 << 30))
        let res = b.inflate(capBytes: cap, weightsResident: { e.weights.residentBytes() })
        f["pressure_balloon_cap_bytes"] = cap
        f["pressure_balloon_stop_reason"] = res.stopReason
        f["pressure_balloon_bytes"] = res.bytes
        f["pressure_balloon_seconds"] = res.seconds
        f["pressure_balloon_weights_resident_start"] = res.weightsResidentStart ?? NSNull()
        f["pressure_balloon_weights_resident_end"] = res.weightsResidentEnd ?? NSNull()
        f["pressure_balloon_steps"] = res.steps
        for (k, v) in ProcessMemorySnapshot.take(weights: e.weights, device: device).record("pressure_inflated_") { f[k] = v }
        for (k, v) in HostVMSnapshot.take().record("pressure_host_inflated_") { f[k] = v }
        b.release()
    }
    let s2 = ProcessMemorySnapshot.take(weights: e.weights, device: device)
    for (k, v) in s2.record("pressure_released_") { f[k] = v }
    let h2 = HostVMSnapshot.take()
    var ids: [Int] = []
    var stamps: [UInt64] = []
    let promptU32 = prompt.map { UInt32(bitPattern: $0) }
    let tStart = now()
    let (first, _, cache) = try nativePrefillHandoffKeepingCache(
        model: model, engine: e, prompt: prompt, prefillStep: opts.prefillStep)
    ids.append(first)
    stamps.append(now())
    _ = try nativeGenerateInPlaceAware(
        model: model, cache: cache, engine: e, runner: runner, spec: spec, prompt: promptU32, first: first,
        genLen: opts.genLen, handBack: true,
        emit: { t in
            ids.append(Int(t))
            stamps.append(now())
        })
    let s3 = ProcessMemorySnapshot.take(weights: e.weights, device: device)
    let h3 = HostVMSnapshot.take()
    for (k, v) in s3.record("pressure_after_second_") { f[k] = v }
    for (k, v) in ProcessMemorySnapshot.delta(s2, s3, "pressure_second_delta_") { f[k] = v }
    f["pressure_second_host_pageins_delta"] = h3.pageins - h2.pageins
    f["pressure_second_ttft_s"] = secs(tStart, stamps[0])
    if stamps.count > 1 {
        f["pressure_second_first_native_step_s"] = secs(stamps[0], stamps[1])
        f["pressure_second_decode_tps"] = Double(stamps.count - 1) / secs(stamps[0], stamps[stamps.count - 1])
    }
    if stamps.count > 34 {
        f["pressure_second_decode_tps_after_32"] = Double(stamps.count - 33) / secs(stamps[32], stamps[stamps.count - 1])
    }
    f["pressure_second_e2e_s"] = secs(tStart, stamps[stamps.count - 1])
    f["pressure_second_token_times_ms_first40"] = stamps.prefix(40).map { Double($0 &- tStart) / 1e6 }
    f["pressure_second_output_tokens_sha256"] = probeSHA256Ints(ids)
    f["pressure_second_equal_first"] = ids == firstIds
    return f
}
