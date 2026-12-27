/* From the repository root, after creating .build:
   c++ -std=c++17 -I Sources/OscillaEngine/include Sources/OscillaEngine/ProjectBudget.cpp \
     tests/project/ProjectBudgetTests.cpp -o .build/project-budget && .build/project-budget
   Prints JSON Lines. Counts describe planned KV allocations, never measured RSS.
*/
#include "OscillaProjectBudget.h"
#include <cstdio>
#include <cstdlib>
#include <inttypes.h>

namespace {
constexpr uint64_t row = 46080, reserve = 2560 * row;
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "Project budget test failed on line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(ok) check((ok), __LINE__)

OscProjectBudgetInput request(uint32_t tokens) {
    OscProjectBudgetInput r{};
    r.ceiling_bytes = UINT64_MAX;
    r.chat_reserve_bytes = reserve;
    r.page_bytes = 16384;
    r.prompt_tokens = tokens;
    r.output_limit = 64;
    r.work = OSC_KV_RUN;
    return r;
}

void invalid(OscProjectBudgetInput r) {
    OscProjectBudget b{};
    b.required_bytes = 1;
    CHECK(!osc_project_budget(&r, &b) && b.required_bytes == 0);
}

void limits() {
    auto r = request(32704);
    r.work = OSC_KV_RESTORE;
    r.shared_rows = 14308;
    r.candidate_rows = 30660;
    r.held_prefix_bytes = 6144 * row;  // stale prefix awaiting replacement
    r.held_private_bytes = 32768 * row;
    OscProjectBudget b{};
    CHECK(osc_project_budget(&r, &b));
    CHECK(b.candidate_bytes == 30720 * row && b.tail_bytes == 18944 * row);
    CHECK(b.peak_bytes == (6144 + 32768 + 30720 + 18944) * row);
    CHECK(b.required_bytes == b.peak_bytes + reserve);
    r.ceiling_bytes = b.required_bytes;
    CHECK(osc_project_budget(&r, &b));
    --r.ceiling_bytes;
    CHECK(!osc_project_budget(&r, &b) && b.required_bytes == r.ceiling_bytes + 1);
    r.output_limit = 0;
    r.shared_rows = 0;
    CHECK(osc_project_budget(&r, &b) && !b.tail_bytes && b.extra_bytes == 30720 * row);

    r = request(32705);
    r.work = OSC_KV_CREATE;
    r.shared_rows = r.candidate_rows = 32704;
    CHECK(osc_project_budget(&r, &b) && b.tail_bytes == 512 * row);
    CHECK(b.chunk_bytes == 2048 * row && b.extra_bytes == (32768 + 2048) * row);

    r = request(2050);
    r.work = OSC_KV_CREATE;
    r.shared_rows = r.candidate_rows = 1025;
    for (uint32_t page = 4096; page <= 16384; page *= 2) {
        r.page_bytes = page;
        CHECK(osc_project_budget(&r, &b));
        CHECK(b.candidate_bytes == (1024 + page / 32) * row && b.tail_bytes == 1536 * row);
    }
}

void fairness() {
    auto bg = request(32704);
    bg.work = OSC_KV_CREATE;
    bg.shared_rows = bg.candidate_rows = 30660;
    bg.held_private_bytes = (32768 + 512) * row; // previous agent and chat
    bg.ceiling_bytes = bg.held_private_bytes + (30720 + 2560) * row + reserve;
    OscProjectBudget b{};
    CHECK(osc_project_budget(&bg, &b) && b.required_bytes == bg.ceiling_bytes);
    auto chat = request(2048);
    chat.work = OSC_KV_CHAT;
    chat.held_private_bytes = bg.held_private_bytes;
    chat.in_flight_bytes = b.extra_bytes;
    chat.ceiling_bytes = bg.ceiling_bytes;
    chat.output_limit = 256;
    CHECK(osc_project_budget(&chat, &b) && b.peak_bytes == chat.ceiling_bytes);
    CHECK(b.required_bytes == b.peak_bytes);
    chat.work = OSC_KV_RUN;
    CHECK(!osc_project_budget(&chat, &b) && b.required_bytes == chat.ceiling_bytes + reserve);
    chat.work = OSC_KV_CHAT;
    --chat.ceiling_bytes;
    CHECK(!osc_project_budget(&chat, &b) && b.required_bytes == chat.ceiling_bytes + 1);
    chat.prompt_tokens = 128;
    chat.output_limit = 64;
    CHECK(osc_project_budget(&chat, &b) && b.tail_bytes == 512 * row);
    chat.output_limit = 257;
    invalid(chat);
    chat.output_limit = 1;
    chat.prompt_tokens = 2049;
    invalid(chat);
}

void malformed() {
    auto r = request(8192);
    OscProjectBudget b{};
    CHECK(!osc_project_budget(nullptr, &b) && !osc_project_budget(&r, nullptr));
    invalid(request(0));
    invalid(request(131072));
    invalid(request(UINT32_MAX));
    invalid(request(131071));
    r.output_limit = UINT32_MAX;
    invalid(r);
    r.output_limit = 0;
    invalid(r);
    r = request(8192);
    r.page_bytes = 0;
    invalid(r);
    r.page_bytes = 16384;
    r.shared_rows = 6144;
    invalid(r); // claimed a prefix without budgeting its mapping
    r.held_prefix_bytes = 6144 * row;
    r.shared_rows -= 1;
    invalid(r);
    r.shared_rows = 6144;
    r.candidate_rows = 2048;
    invalid(r);
    r.work = OSC_KV_RESTORE;
    invalid(r);
    r.work = OSC_KV_CREATE;
    invalid(r);
    r = request(128);
    r.held_prefix_bytes = UINT64_MAX;
    r.held_private_bytes = 1;
    invalid(r);
    r.held_private_bytes = 0;
    r.in_flight_bytes = 1;
    invalid(r);
    r.in_flight_bytes = 0;
    invalid(r); // overflow on new tail
    r.held_prefix_bytes -= 512 * row;
    invalid(r); // peak fits, reserve overflows
    r.held_prefix_bytes = 0;
    r.ceiling_bytes = reserve - 1;
    invalid(r);
}

void simulate(uint32_t n, bool shared) {
    auto r = request(n);
    const uint32_t cap = n == 8192 ? 6144 : 30660;
    const uint64_t prefix = shared ? (n == 8192 ? 6144 : 30720) * row : 0;
    const uint64_t tail = (shared ? 2560 : n == 8192 ? 8704 : 32768) * row;
    r.shared_rows = shared ? cap : 0;
    for (unsigned count = 1; count <= 8; ++count) {
        OscProjectBudget b{};
        r.work = shared && count == 1 ? OSC_KV_CREATE : OSC_KV_RUN;
        r.candidate_rows = r.work == OSC_KV_CREATE ? cap : 0;
        CHECK(osc_project_budget(&r, &b) && b.tail_bytes == tail);
        CHECK(b.peak_bytes == prefix + count * tail && b.required_bytes == b.peak_bytes + reserve);
        r.held_prefix_bytes += b.candidate_bytes;
        r.held_private_bytes += b.tail_bytes;
        if (count & (count - 1)) continue;
        std::printf("{\"tokens\":%u,\"sessions\":%u,\"mode\":\"%s\","
                    "\"kv_bytes\":%" PRIu64 ",\"with_chat_reserve_bytes\":%" PRIu64 "}\n",
                    n, count, shared ? "matching" : "disjoint", b.peak_bytes, b.required_bytes);
    }
}
} // namespace

int main() {
    limits();
    fairness();
    malformed();
    simulate(8192, true);
    simulate(8192, false);
    simulate(32704, true);
    simulate(32704, false);
}
