#include "AdmissionMetrics.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

extern "C" OscMetricResult c_caller(const OscMetricCall*, const OscMetricBounds*);

namespace {
using namespace osc::research;
constexpr uint64_t MiB = 1ull << 20, row = 46080;

void require(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "metrics assertion failed on line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) require((x), __LINE__)

struct Fixture {
    OscMetricCharge parts[12] = {
        {1, 4096 * MiB, OSC_METRIC_MODEL}, {2, 4096 * MiB, OSC_METRIC_MODEL},
        {3, 96 * MiB, OSC_METRIC_FIXED}, {4, 64 * MiB, OSC_METRIC_OTHER},
        {5, 64 * MiB, OSC_METRIC_FOREGROUND}, {6, 768 * MiB, OSC_METRIC_ROUTE}
    };
    OscMetricCall live{};
    OscMetricBounds b{};
    Fixture() {
        live.key = {1,2,3,4,5,6,7,8};
        live.ceiling = 12288 * MiB;
        live.nowNs = 150;
        live.input = {2560 * MiB, 2560 * row, 0, 0, 0, 16384, 32704, 64, 30660, 30660, OSC_KV_CREATE};
        b.charges = parts;
        b.count = 6;
        b.issuedNs = 100;
        b.expiresNs = 200;
        capture();
    }
    void capture() {
        live.accepted = osc_project_budget(&live.input, &live.observed);
        b.key = live.key;
        b.input = live.input;
        b.ceiling = live.ceiling;
        b.verifiedZero = OSC_METRIC_ALL;
        for (size_t i = 0; i < b.count; ++i) b.verifiedZero &= ~parts[i].kind;
    }
    Observation test(OscMetricStatus expected = OSC_METRIC_CONFIRMED) {
        const auto x = observeMemory(live, &b);
        const auto c = c_caller(&live, &b);
        CHECK(x.status == expected && c.status == x.status);
        CHECK(c.run == (x.estimate.admission == Admission::Run));
        CHECK(c.ceiling == x.memory.ceiling && c.residentNonKV == x.memory.residentNonKV &&
              c.otherReserved == x.memory.otherReserved && c.addedScratch == x.addedScratch &&
              c.required == x.estimate.required && c.kv.required_bytes == x.estimate.kv.required_bytes);
        if (expected != OSC_METRIC_CONFIRMED) {
            CHECK(x.estimate.admission == Admission::Invalid && !c.run && !c.required && !c.kv.required_bytes);
            CHECK(!c.ceiling && !c.residentNonKV && !c.otherReserved && !c.addedScratch);
        }
        return x;
    }
};

void caps() {
    Fixture f;
    auto a = f.test();
    CHECK(a.estimate.admission == Admission::Run && a.estimate.kv.required_bytes == 35840 * row);
    CHECK(a.memory.residentNonKV == 8288 * MiB && a.memory.otherReserved == 128 * MiB);
    CHECK(a.addedScratch == 768 * MiB && a.estimate.required == 9184 * MiB + 35840 * row);
    f.live.ceiling = a.estimate.required;
    f.capture();
    CHECK(f.test().estimate.admission == Admission::Run);
    --f.live.ceiling;
    f.capture();
    CHECK(f.live.accepted && f.test().estimate.admission == Admission::Defer);
    ++f.live.ceiling;
    f.live.input.ceiling_bytes = a.estimate.kv.required_bytes - 1;
    f.capture();
    CHECK(!f.live.accepted && f.test().estimate.admission == Admission::Defer);
    f.live.accepted = 1;
    f.test(OSC_METRIC_DRIFT);
}

void foreground() {
    Fixture f;
    const auto seed = f.test();
    auto& q = f.live.input;
    q = {2560 * MiB, 2560 * row, 30720 * row, 2 * 2560 * row + 512 * row,
         2560 * row, 16384, 2048, 256, 0, 0, OSC_KV_CHAT};
    // One of the two agents is replacing its answer. Its old history and
    // the preceding chat stay charged. The pause retains its own scratch.
    ++f.live.key.ledger;
    ++f.live.key.request;
    f.parts[4].kind = OSC_METRIC_ROUTE;
    f.parts[5].kind = OSC_METRIC_PAUSED;
    f.parts[6] = {7, q.held_prefix_bytes, OSC_METRIC_PREFIX};
    f.parts[7] = {8, q.held_private_bytes, OSC_METRIC_PRIVATE};
    f.parts[8] = {9, q.in_flight_bytes, OSC_METRIC_FLIGHT};
    f.b.count = 9;
    f.capture();
    auto t = f.test();
    CHECK(t.estimate.admission == Admission::Run && t.memory.residentNonKV == seed.memory.residentNonKV);
    CHECK(t.memory.otherReserved == 832 * MiB && t.addedScratch == 64 * MiB);
    CHECK(t.estimate.kv.required_bytes == 41472 * row && t.estimate.required == 9184 * MiB + 41472 * row);
    for (int i : {6, 7, 8}) {
        --f.parts[i].bytes;
        f.test(OSC_METRIC_DRIFT);
        ++f.parts[i].bytes;
    }
    f.parts[5].kind = OSC_METRIC_OTHER;
    f.capture();
    f.test(OSC_METRIC_INCOMPLETE);
    f.parts[5].kind = OSC_METRIC_PAUSED;
    f.parts[9] = {10, 64 * MiB, OSC_METRIC_FOREGROUND};
    ++f.b.count;
    f.capture();
    f.test(OSC_METRIC_INCOMPLETE);
}

void invalidation() {
    Fixture f;
    CHECK(!c_caller(nullptr, &f.b).run);
    CHECK(observeMemory(f.live, nullptr).status == OSC_METRIC_MISSING);
    for (auto field : {&OscMetricKey::device, &OscMetricKey::reader, &OscMetricKey::profile,
                       &OscMetricKey::lease, &OscMetricKey::generation, &OscMetricKey::ledger,
                       &OscMetricKey::request, &OscMetricKey::route}) {
        ++(f.live.key.*field);
        f.test(OSC_METRIC_MISMATCH);
        f.live.key.*field = f.b.key.*field = 0;
        f.test(OSC_METRIC_MISMATCH);
        f.live.key.*field = 9;
        f.capture();
    }
    ++f.live.input.output_limit;  // preserves rounded allocation
    f.test(OSC_METRIC_MISMATCH);
    f.capture();
    --f.b.ceiling;
    f.test(OSC_METRIC_MISMATCH);
    f.capture();
    f.live.nowNs = 99;
    f.test(OSC_METRIC_STALE);
    f.live.nowNs = 100;
    f.test();
    f.live.nowNs = 200;
    f.test(OSC_METRIC_STALE);
    f.live.nowNs = 199;
    ++f.live.observed.tail_bytes;
    f.test(OSC_METRIC_DRIFT);
    f.live.input.candidate_rows = 0;
    f.capture();
    f.test(OSC_METRIC_INVALID);
}

void badLedger() {
    Fixture f;
    f.b.verifiedZero ^= OSC_METRIC_FLIGHT;
    f.test(OSC_METRIC_INCOMPLETE);
    f.b.verifiedZero |= OSC_METRIC_MODEL;
    f.test(OSC_METRIC_INCOMPLETE);
    f.capture();
    f.parts[5].id = f.parts[0].id;
    f.test(OSC_METRIC_OVERLAP);
    f.parts[5].id = 6;
    f.parts[0].bytes = UINT64_MAX;
    f.test(OSC_METRIC_INVALID);
    f.parts[0].bytes = UINT64_MAX - f.parts[1].bytes;
    f.test(OSC_METRIC_INVALID);
    f.parts[0].bytes = MiB;
    f.parts[5].bytes = UINT64_MAX;
    f.test(OSC_METRIC_INVALID);
    f.parts[5].bytes = 0;
    f.test(OSC_METRIC_INVALID);
    f.parts[5].bytes = MiB;
    f.parts[5].kind = OSC_METRIC_ROUTE | OSC_METRIC_FIXED;
    f.test(OSC_METRIC_INVALID);
    f.b.count = OSC_METRIC_MAX_CHARGES + 1;
    f.test(OSC_METRIC_INVALID);
    f.b.charges = nullptr;
    f.b.count = 1;
    f.test(OSC_METRIC_INVALID);
}
}  // namespace

int main() {
    caps();
    foreground();
    invalidation();
    badLedger();
    std::puts("PASS C/C++ admission adapter, caps, paused foreground, identity, snapshot and charge checks");
}
