// Static KV planning on v9's actual portable allocator. No inference or GPU.
#include "OscillaProjectBudget.h"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
using Bytes = uint64_t;
constexpr Bytes MiB = 1 << 20, ceiling = 2560 * MiB, reserve = 2560 * 46080;
constexpr unsigned limit = 64;

void check(bool condition, int line) {
    if (condition) return;
    std::fprintf(stderr, "Unexpected capacity result at line %d\n", line);
    std::exit(1);
}
#define CHECK(x) check((x), __LINE__)

// The pinned balanced prompt schedule reserves the last ID for logits.
unsigned width(unsigned n) {
    const unsigned chunks = (n - 1 + 2047) / 2048;
    return (n - 1 + chunks - 1) / chunks;
}

struct State {
    Bytes mapping, branches;

    OscProjectBudget plan(OscProjectWork work, unsigned n, unsigned outputs,
                          unsigned matched = 0, Bytes paused = 0) const {
        OscProjectBudgetInput r{};
        r.work = work;
        r.ceiling_bytes = ceiling;
        r.chat_reserve_bytes = reserve;
        r.held_prefix_bytes = mapping;
        r.held_private_bytes = branches;
        r.in_flight_bytes = paused;
        r.page_bytes = 16384;
        r.prompt_tokens = n;
        r.output_limit = outputs;
        r.shared_rows = matched;
        r.candidate_rows = work == OSC_KV_CREATE ? matched : 0;
        OscProjectBudget b{};
        const bool accepted = osc_project_budget(&r, &b);
        CHECK(b.required_bytes && accepted == (b.required_bytes <= ceiling));
        CHECK(b.held_bytes == mapping + branches + paused);
        return b;
    }
};

double mib(Bytes bytes) { return double(bytes) / MiB; }

void scenario(unsigned n, unsigned agents, unsigned oldChat) {
    const unsigned step = width(n), cap = n == 8192 ? 6144 : 30660;
    const auto seed = State{}.plan(OSC_KV_CREATE, n, limit, cap);
    const auto ticket = State{}.plan(OSC_KV_CHAT, oldChat, oldChat == 41 ? limit : 256);
    CHECK(seed.candidate_bytes == (n == 8192 ? 6144 : 30720) * Bytes(46080));
    CHECK(seed.tail_bytes == reserve && ticket.tail_bytes == (oldChat == 41 ? reserve / 5 : reserve));
    const State live{seed.candidate_bytes, agents * seed.tail_bytes + ticket.tail_bytes};
    const auto next = live.plan(OSC_KV_RUN, n, limit, cap);
    CHECK(next.held_bytes <= ceiling);
    // Retain the old slot and old chat. A paused replacement keeps its
    // preflight charge, and the foreground ticket spends the one reserve.
    const auto nested = live.plan(OSC_KV_CHAT, 2048, 256, 0, next.extra_bytes);
    CHECK(nested.required_bytes == next.required_bytes);
    CHECK(next.required_bytes == next.held_bytes + 2 * reserve);

    // The old public mapping survives an edit. Threshold 1 replaces one
    // original branch. Threshold 2 permits replacing any branch again once
    // every branch has the same larger private suffix. Keep chat unchanged.
    int first = -1, repeat = -1;
    for (unsigned hit = 0; hit <= cap; hit += step) {
        const auto edited = live.plan(OSC_KV_RUN, n, limit, hit);
        const State allEdited{live.mapping, agents * edited.tail_bytes + ticket.tail_bytes};
        const auto again = allEdited.plan(OSC_KV_RUN, n, limit, hit);
        if (first < 0 && edited.required_bytes <= ceiling) first = int(hit);
        if (repeat < 0 && again.required_bytes <= ceiling) repeat = int(hit);
    }
    CHECK((first < 0) == (next.required_bytes > ceiling));
    CHECK((repeat < 0) == (first < 0) && repeat >= first);

    // The complete prior answer is appended to the supplied prompt. A new
    // width forces zero reuse even when every public ID remains identical.
    const unsigned longer = n + limit;
    CHECK(width(n + 1) == step && width(n + 2) != step && width(longer) != step);
    const auto miss = live.plan(OSC_KV_RUN, longer, limit);
    const auto newReader = State{}.plan(OSC_KV_RUN, longer, limit);
    CHECK(miss.required_bytes == next.held_bytes + newReader.required_bytes);
    CHECK(newReader.required_bytes <= ceiling);
    if (n == 32704 && agents == 2 && oldChat == 41) {
        const auto mid = live.plan(OSC_KV_RUN, n, limit, 16352);
        const State oneEdit{live.mapping, live.branches - seed.tail_bytes + mid.tail_bytes};
        const auto second = oneEdit.plan(OSC_KV_RUN, n, limit, 16352);
        CHECK(first == 14308 && repeat == 26572);
        CHECK(mib(next.held_bytes) == 1597.5 && mib(next.required_bytes) == 1822.5);
        CHECK(mib(mid.required_bytes) == 2452.5 && mib(second.required_bytes) == 3082.5);
        CHECK(mib(miss.required_bytes) == 3172.5 && mib(newReader.required_bytes) == 1575);
        CHECK(mib(live.mapping + newReader.required_bytes) == 2925);
    }
    std::printf("%u,%u,%s,%u,%.1f,%.1f,%.1f,%s,%d,%d,%u,%.1f,%.1f\n", n, agents,
                agents <= 2 ? "v9" : "hypothetical", oldChat, mib(next.held_bytes),
                mib(next.peak_bytes), mib(next.required_bytes),
                next.required_bytes <= ceiling ? "admit" : "defer", first, repeat,
                width(longer), mib(miss.required_bytes), mib(newReader.required_bytes));
}
} // namespace

int main() {
    std::puts("prompt_ids,agents,slot_support,old_chat_ids,held_mib,replace_mib,"
              "replace_and_reserve_mib,decision,min_hit_once,min_hit_repeat,"
              "width_plus_64,miss_plus_64_mib,empty_private_plus_64_mib");
    for (unsigned n : {8192, 32704})
        for (unsigned agents : {1, 2, 4, 8})
            for (unsigned chat : {41, 2048}) scenario(n, agents, chat);
}
