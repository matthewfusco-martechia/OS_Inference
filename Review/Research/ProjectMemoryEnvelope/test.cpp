#include "MemoryEnvelope.h"

#include <cstdio>
#include <cstdlib>
#include <inttypes.h>

namespace {
using namespace osc::research;
constexpr uint64_t MiB = 1ull << 20, GiB = 1024 * MiB;
constexpr uint64_t row = 46080, reserve = 2560 * row;
// Hypothetical device inputs. Only the KV examples below are archive values.
constexpr Memory device{12 * GiB, 8 * GiB, 256 * MiB};
constexpr uint64_t scratch = 768 * MiB, foreground = 64 * MiB;

void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "memory envelope failure on line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

OscProjectBudgetInput request(uint32_t n, OscProjectWork work = OSC_KV_RUN) {
    OscProjectBudgetInput q{};
    q.ceiling_bytes = 2560 * MiB;
    q.chat_reserve_bytes = reserve;
    q.page_bytes = 16384;
    q.prompt_tokens = n;
    q.output_limit = 64;
    q.work = work;
    return q;
}

bool equal(const OscProjectBudget& x, const OscProjectBudget& y) {
    return x.held_bytes == y.held_bytes && x.candidate_bytes == y.candidate_bytes &&
           x.chunk_bytes == y.chunk_bytes && x.tail_bytes == y.tail_bytes &&
           x.extra_bytes == y.extra_bytes && x.peak_bytes == y.peak_bytes &&
           x.required_bytes == y.required_bytes;
}

Estimate valid(const OscProjectBudgetInput& q, uint64_t rows, Admission expected = Admission::Run) {
    OscProjectBudget original{};
    const bool fits = osc_project_budget(&q, &original);
    Memory m = device;
    const bool nested = q.work == OSC_KV_CHAT && q.in_flight_bytes;
    if (nested) m.otherReserved = device.otherReserved - foreground + scratch;
    const auto e = estimate(q, m, nested ? foreground : scratch);
    CHECK(fits == (expected == Admission::Run));
    CHECK(e.admission == expected && equal(e.kv, original));
    CHECK(e.kv.required_bytes == rows * row && e.required == 9 * GiB + rows * row);
    return e;
}

void invalid(const OscProjectBudgetInput& q, Memory m = device, uint64_t added = scratch) {
    const auto e = estimate(q, m, added);
    CHECK(e.admission == Admission::Invalid && e.required == 0 && equal(e.kv, {}));
}

// Frozen smoke indices 09, 11, 12, 10 per length. Charges are in row units.
struct Case {
    uint32_t n;
    bool shared, interrupt;
    uint64_t first, second, ticket, denied, finalHeld;
};
constexpr Case archived[] = {
    {8192,  false, false, 11264, 19968, 17920,     0, 17920},
    {8192,  true,  false, 11264, 13824, 11776,     0, 11776},
    {8192,  false, true,  11264, 20480,  9216,     0, 17920},
    {8192,  true,  true,  11264, 14336,  9216,     0, 11776},
    {32704, false, false, 35328, 35328, 33280, 68096, 33280},
    {32704, true,  false, 35840, 38400, 36352,     0, 36352},
    {32704, false, true,  35328, 35840, 33280, 68608, 33280},
    {32704, true,  true,  35840, 38912, 33792,     0, 36352},
};

void queue(const Case& c) {
    auto a = request(c.n, c.shared ? OSC_KV_CREATE : OSC_KV_RUN);
    if (c.shared) a.shared_rows = a.candidate_rows = c.n == 8192 ? 6144 : 30660;
    const auto first = valid(a, c.first).kv;
    auto chat = request(c.n == 8192 ? 128 : 160, OSC_KV_CHAT);
    auto b = request(c.n);
    b.shared_rows = a.shared_rows;
    b.held_prefix_bytes = first.candidate_bytes;
    b.held_private_bytes = first.tail_bytes;
    if (c.interrupt) {
        chat.in_flight_bytes = first.extra_bytes;
        b.held_private_bytes += valid(chat, c.ticket).kv.tail_bytes;
    }
    if (c.denied) {
        const auto denied = valid(b, c.denied, Admission::Defer);
        CHECK(denied.required <= device.ceiling && denied.kv.required_bytes > b.ceiling_bytes);
        // Only an explicit, completed owner release makes this second input valid.
        b.held_private_bytes -= first.tail_bytes;
    }
    const auto second = valid(b, c.second).kv;
    uint64_t held = second.held_bytes + second.tail_bytes;
    if (!c.interrupt) {
        chat.held_prefix_bytes = b.held_prefix_bytes;
        chat.held_private_bytes = b.held_private_bytes + second.tail_bytes;
        held += valid(chat, c.ticket).kv.tail_bytes;
    }
    CHECK(held == c.finalHeld * row);
    std::printf("%" PRIu32 " %d%d %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                c.n, c.shared, c.interrupt, c.first, c.second, c.ticket, c.denied, held / row);
}

void replacementAndPause() {
    auto q = request(32704);
    q.shared_rows = 30660;
    q.held_prefix_bytes = 30720 * row;
    q.held_private_bytes = (2 * 2560 + 512) * row;  // both agents and old chat
    const auto e = valid(q, 41472);
    CHECK(e.kv.peak_bytes == 38912 * row && e.kv.extra_bytes == reserve);
    Memory exact = device;
    exact.ceiling = e.required;
    q.ceiling_bytes = e.kv.required_bytes;
    CHECK(estimate(q, exact, scratch).admission == Admission::Run);
    --q.ceiling_bytes;
    auto shortKV = estimate(q, exact, scratch);
    CHECK(shortKV.admission == Admission::Defer && shortKV.required == e.required);
    ++q.ceiling_bytes;
    --exact.ceiling;
    auto shortTotal = estimate(q, exact, scratch);
    CHECK(shortTotal.admission == Admission::Defer && equal(shortTotal.kv, e.kv));
    ++exact.ceiling;

    // A maximum foreground job spends the KV reserve and a separate 64 MiB
    // scratch allowance. The outer call still owns all its unpublished KV.
    auto chat = q;
    chat.work = OSC_KV_CHAT;
    chat.shared_rows = 0;
    chat.prompt_tokens = 2048;
    chat.output_limit = 256;
    chat.in_flight_bytes = e.kv.extra_bytes;
    exact.otherReserved = device.otherReserved - foreground + scratch;
    auto active = estimate(chat, exact, foreground);
    CHECK(active.admission == Admission::Run && active.required == e.required);
    CHECK(active.kv.peak_bytes == active.kv.required_bytes && active.kv.required_bytes == q.ceiling_bytes);
    CHECK(estimate(chat, exact, foreground + 1).admission == Admission::Defer);
    chat.work = OSC_KV_RUN;
    CHECK(estimate(chat, exact, foreground).admission == Admission::Defer);
}

void twoPending() {
    // Synthetic simultaneous reservations. The check neither starts another
    // lane nor assumes the original reader permits nested interruptions.
    auto agent = request(8192);
    auto a = estimate(agent, device, scratch);
    Memory m = device;
    m.otherReserved += scratch;
    agent.in_flight_bytes = a.kv.extra_bytes;
    auto b = estimate(agent, m, scratch);
    CHECK(a.admission == Admission::Run && b.admission == Admission::Run);
    auto chat = request(2048, OSC_KV_CHAT);
    chat.output_limit = 256;
    chat.in_flight_bytes = a.kv.extra_bytes + b.kv.extra_bytes;
    m.otherReserved += scratch - foreground;
    const auto t = estimate(chat, m, foreground);
    CHECK(t.admission == Admission::Run && t.required == b.required);
    CHECK(t.kv.held_bytes == 17408 * row && t.kv.required_bytes == 19968 * row);
}

void reloads() {
    auto r = request(32704, OSC_KV_RESTORE);
    r.held_prefix_bytes = 6144 * row;
    r.held_private_bytes = 512 * row;
    r.candidate_rows = 30660;
    r.shared_rows = 14308;
    const auto hit = valid(r, 58880, Admission::Defer);
    CHECK(hit.kv.candidate_bytes == 30720 * row && hit.kv.tail_bytes == 18944 * row);
    r.shared_rows = r.output_limit = 0;
    const auto map = valid(r, 39936);
    CHECK(!map.kv.tail_bytes && !map.kv.chunk_bytes && map.kv.extra_bytes == 30720 * row);
    Memory twoModels = device;
    twoModels.residentNonKV = 16 * GiB;
    const auto reload = estimate(r, twoModels, scratch);
    CHECK(reload.admission == Admission::Defer && reload.required == map.required + 8 * GiB);
    CHECK(equal(reload.kv, map.kv));

    auto last = request(32705, OSC_KV_CREATE);
    last.shared_rows = last.candidate_rows = 32704;
    const auto seed = valid(last, 37376);
    CHECK(seed.kv.tail_bytes == 512 * row && seed.kv.chunk_bytes == 2048 * row);
    CHECK(seed.kv.extra_bytes == seed.kv.candidate_bytes + seed.kv.chunk_bytes);
}

void boundaries() {
    auto q = request(8192);
    invalid(q, {});
    invalid(q, {0, GiB, 0});
    invalid(q, {GiB, 0, MiB});
    const auto base = valid(q, 11264);
    CHECK(estimate(q, {base.required, 9 * GiB, 0}, 0).admission == Admission::Run);
    Memory huge{UINT64_MAX, UINT64_MAX - base.kv.required_bytes - 16, 8};
    const auto full = estimate(q, huge, 8);
    CHECK(full.admission == Admission::Run && full.required == UINT64_MAX);
    invalid(q, huge, 9);
    invalid(q, {UINT64_MAX, UINT64_MAX, 0}, 0);
    invalid(q, {UINT64_MAX, 1, UINT64_MAX}, 0);
    q.ceiling_bytes = reserve;  // invalid arithmetic takes precedence over deferral
    invalid(q, device, UINT64_MAX);
    q.held_private_bytes = UINT64_MAX;
    invalid(q);
    q = request(8192);
    q.shared_rows = 6144;
    invalid(q);  // no prefix held
    q.work = OSC_KV_CREATE;
    q.candidate_rows = q.shared_rows = 6143;
    invalid(q);  // inside a chunk
    q.work = OSC_KV_RESTORE;
    q.shared_rows = 6144;
    q.candidate_rows = 2048;
    invalid(q);
    q = request(2049, OSC_KV_CHAT);
    invalid(q);
    q.prompt_tokens = 128;
    q.output_limit = 257;
    invalid(q);
}
}  // namespace

int main() {
    for (auto c : archived) queue(c);
    replacementAndPause();
    twoPending();
    reloads();
    boundaries();
    std::puts("PASS 8 matched queues, replacement, foreground, reloads, cap edges and invalid requests");
}
