    // The original pipeline remains available for every submission.
    Pipeline shuffledMerge = nil;
    bool shuffleProfile = false, shuffleRequested = false, shuffleAudit = false;
    unsigned auditSteps = 0, auditEligible = 0, auditFallback = 0;
    unsigned auditFirst = 0, auditLast = 0, auditShuffled = 0;

    void prepareShuffle() {
        const char *mode = std::getenv("OS_SHUFFLE_MERGE");
        const char *audit = std::getenv("OS_SHUFFLE_AUDIT");
        shuffleAudit = audit && std::strcmp(audit, "1") == 0;
        shuffleRequested = mode && std::strcmp(mode, "1") == 0;
        // Compile the same two pipelines on both explicitly selected arms.
        if (!shuffleRequested && !(mode && std::strcmp(mode, "0") == 0)) return;
        shuffleProfile = gpu == 's' && [device.name isEqualToString:@"Apple M5 Pro"] &&
                NSProcessInfo.processInfo.physicalMemory == (48ull << 30) &&
                c.yarn_factor == 1.0f && c.context == 40960 && c.layers == 40 &&
                c.heads == 40 && c.kv_heads == 8 && c.hidden == 5120 &&
                c.intermediate == 17408 && c.vocab == 151936 && !c.tied;
        if (!shuffleProfile || device.maxThreadgroupMemoryLength < 16896) return;
        if (@available(macOS 15.0, iOS 18.0, *)) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_1;
            opts.mathMode = MTLMathModeRelaxed;
            opts.preprocessorMacros = @{@"OSCILLA_SDPA_TK4": @1};
            NSString *src = [NSString stringWithUTF8String:R"shuffle(@SHADER@)shuffle"];
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:src options:opts error:&error];
            if (!lib) return;
            auto fn = [lib newFunctionWithName:@"osc_merge_shuffle_d128_bf16"];
            if (!fn) return;
            auto p = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!p || p.threadExecutionWidth != 32 ||
                p.maxTotalThreadsPerThreadgroup < 1024 ||
                p.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) return;
            shuffledMerge = p;
        }
    }

    bool eligibleShuffle(const Params& p, uint32_t step) const {
        return shuffleProfile && !packedCache && !p.prefix && !frequencies &&
            p.capacity == 17664 && p.headStride == 17664 * 128 && p.stride == 128 &&
            p.gqa == 5 && p.blocks == 256 && step < 63 && p.position == 16384 + step &&
            p.count >= 16385 && p.count <= 16447;
    }

    void emitShuffle() {
        if (!shuffleAudit) return;
        shuffleAudit = false;  // One receipt for the first drained generation only.
        std::fprintf(stderr, "OS_SHUFFLE {\"available\":%s,\"eligible\":%u,\"fallback\":%u,"
            "\"first\":%u,\"last\":%u,\"requested\":%s,\"schema\":1,\"shuffled\":%u,\"steps\":%u}\n",
            shuffledMerge ? "true" : "false", auditEligible, auditFallback, auditFirst, auditLast,
            shuffleRequested ? "true" : "false", auditShuffled, auditSteps);
    }
