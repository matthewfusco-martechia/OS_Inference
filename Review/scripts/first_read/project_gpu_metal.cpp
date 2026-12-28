// Disposable MLX 0.33.0 probe, never linked to an ordinary prompt build.
// Retain the first Metal command buffer on the actual Swift MLX stream,
// collect its timestamps after completion and bound the pending queue.
// No private selectors, pointer offsets or dispatch substitutions.
#include "project_gpu_metal.h"
#include <mlx/backend/metal/device.h>
#include <mlx/memory.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <time.h>
#include <vector>

namespace {
using namespace mlx::core;
constexpr int kFlight = 6;
constexpr int kOps = 65536;
constexpr int kMB = 1048576;

uint64_t tick() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

struct Sample {
    int chunk, layer, stage, m;
    uint64_t outputs;
    uint64_t submit, submitted, active, cached, allocated, throttle;
    uint64_t gpuStart, gpuEnd;
};

struct Trace {
    int n = 0, stream = -1;
    bool failed = false;
    bool dispatchCounters = false, stageCounters = false;
    int counterSets = 0, trafficNames = 0;
    uint64_t origin = 0, initial = 0;
    MTL::Device* device = nullptr;
    std::vector<Sample> rows;
    NS::SharedPtr<MTL::CommandBuffer> open;
    std::deque<NS::SharedPtr<MTL::CommandBuffer>> pending;

    auto* buffer() const {
        return metal::get_command_encoder(Stream(stream, Device::gpu)).get_command_buffer();
    }

    void collect() {
        Sample& row = rows[rows.size() - pending.size()];
        auto& cb = pending.front();
        cb->waitUntilCompleted();
        double a = cb->GPUStartTime(), b = cb->GPUEndTime();
        if (cb->status() != MTL::CommandBufferStatusCompleted || !std::isfinite(a)
                || !std::isfinite(b) || a <= 0 || b <= a) {
            failed = true;
        } else {
            row.gpuStart = std::llround(a * 1e9);
            row.gpuEnd = std::llround(b * 1e9);
        }
        pending.pop_front();
    }

    void inventory() {
        dispatchCounters = device->supportsCounterSampling(MTL::CounterSamplingPointAtDispatchBoundary);
        stageCounters = device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary);
        auto* sets = device->counterSets();
        for (size_t i = 0; sets && i < sets->count(); ++i) {
            ++counterSets;
            auto* counters = sets->object<MTL::CounterSet>(i)->counters();
            for (size_t j = 0; counters && j < counters->count(); ++j) {
                auto* name = counters->object<MTL::Counter>(j)->name();
                const char* s = name ? name->utf8String() : nullptr;
                if (s && (strcasestr(s, "bytes") || strcasestr(s, "bandwidth"))) ++trafficNames;
            }
        }
    }
};

Trace trace;
} // namespace

extern "C" int osc_profile_configure() {
    // Keep one asynchronous evaluation together. MLX reads these limits
    // when constructing its device. Refuse inherited overrides. Exclusively
    // used in the diagnostic executable, with a six-buffer queue below.
    return std::getenv("MLX_MAX_OPS_PER_BUFFER") == nullptr
        && std::getenv("MLX_MAX_MB_PER_BUFFER") == nullptr
        && setenv("MLX_MAX_OPS_PER_BUFFER", "65536", 0) == 0
        && setenv("MLX_MAX_MB_PER_BUFFER", "1048576", 0) == 0;
}

extern "C" int osc_profile_begin(int stream, int n, uint64_t origin) try {
    if (trace.n || stream < 0 || (n != 8192 && n != 32704)) return 0;
    auto& backend = mlx::core::metal::device(mlx::core::Device::gpu);
    auto [ops, mb] = backend.get_max_ops_mb_per_buffer();
    if (ops != kOps || mb != kMB) {
        std::fprintf(stderr, "Unexpected MLX command limits %d %d\n", ops, mb);
        return 0;
    }
    trace.stream = stream;
    trace.n = n;
    trace.origin = origin;
    trace.rows.reserve(6400);
    trace.device = trace.buffer()->device();
    if (!trace.device || std::strcmp(trace.device->name()->utf8String(), "Apple M5 Pro")) return 0;
    trace.inventory();
    trace.initial = mlx::core::get_active_memory();
    mlx::core::reset_peak_memory();
    return 1;
} catch (...) { return 0; }

extern "C" int osc_profile_open(int chunk, int layer, int stage, int m, uint64_t outputs) try {
    if (trace.failed || trace.open || trace.rows.size() >= 6400) return 0;
    uint64_t start = tick();
    if (trace.pending.size() >= kFlight) trace.collect();
    if (trace.failed) return 0;
    auto* cb = trace.buffer();
    if (!cb || cb->status() != MTL::CommandBufferStatusNotEnqueued) return 0;
    trace.open = NS::RetainPtr(cb);
    Sample s{};
    s.chunk = chunk;
    s.layer = layer;
    s.stage = stage;
    s.m = m;
    s.outputs = outputs;
    s.throttle = tick() - start;
    s.submit = tick() - trace.origin;
    trace.rows.push_back(s);
    return 1;
} catch (...) { return 0; }

extern "C" int osc_profile_close() try {
    Sample& row = trace.rows.back();
    row.submitted = tick() - trace.origin;
    if (!trace.open || trace.buffer() == trace.open.get()
            || trace.open->status() < MTL::CommandBufferStatusCommitted) return 0;
    trace.pending.emplace_back(std::move(trace.open));
    row.active = mlx::core::get_active_memory();
    row.cached = mlx::core::get_cache_memory();
    row.allocated = trace.device->currentAllocatedSize();
    return 1;
} catch (...) { return 0; }

extern "C" int osc_profile_report(uint64_t end) try {
    if (trace.open || trace.rows.empty() || end <= trace.origin) return 0;
    while (!trace.pending.empty()) trace.collect();
    if (trace.failed) return 0;
    // Expose elapsed clocks only. GPU and CPU clocks have separate origins.
    uint64_t first = trace.rows.front().gpuStart;
    for (const auto& s : trace.rows) first = std::min(first, s.gpuStart);
    std::fprintf(stderr, "PROJECTGPU {\"n\":%d,\"window_ns\":%llu,\"initial_active\":%llu,"
                 "\"peak_active\":%llu,\"max_pending\":%d,\"counter_sets\":%d,"
                 "\"dispatch_sampling\":%s,\"stage_sampling\":%s,\"traffic_counter_names\":%d,"
                 "\"rows\":[", trace.n, end-trace.origin, trace.initial,
                 (uint64_t)mlx::core::get_peak_memory(), kFlight, trace.counterSets,
                 trace.dispatchCounters ? "true" : "false", trace.stageCounters ? "true" : "false",
                 trace.trafficNames);
    bool comma = false;
    for (const auto& s : trace.rows) {
        std::fprintf(stderr, "%s[%d,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]",
                     comma ? "," : "", s.chunk, s.layer, s.stage, s.m, s.outputs,
                     s.submit, s.submitted, s.gpuStart-first, s.gpuEnd-first,
                     s.active, s.cached, s.allocated, s.throttle);
        comma = true;
    }
    std::fprintf(stderr, "]}\n");
    return 1;
} catch (...) { return 0; }
