#include "ColdAdmission.h"
#include "ColdSlots.h"
#include <cstdlib>
#include <iostream>

using namespace osc::research::cold;
namespace {
constexpr Bytes MiB = 1ULL << 20, GiB = 1ULL << 30;
unsigned tests = 0;
void expect(bool yes, int line) {
    if (!yes) {
        std::cerr << "Failed check at " << line << '\n';
        std::exit(1);
    }
    ++tests;
}
#define CHECK(x) expect((x), __LINE__)

Request request(const Slot& s) {
    const auto& p = osc::evidence::profiles[s.profile];
    Request r{};
    r.slot = s.slot;
    r.binding = {s.ticket, 1, 2, 100+s.slot, 3, 4, 5, maxKV, processStop, p.ramBytes};
    r.host = p.host;
    r.power = p.power;
    r.ram = p.ramBytes;
    r.plan = p.plan;
    r.execution = p.execution;
    r.checkpoint = p.checkpoint;
    r.tokenizer = p.tokenizer;
    r.prompt = (s.logbook ? p.logbook : p.dictionary).prompt;
    r.route = s.current ? p.current : p.original;
    r.nowNs = 50;
    r.allocated = p.allocatedKV;
    r.width = p.width;
    r.group = 64;
    r.bits = 4;
    r.kv.ceiling_bytes = maxKV;
    r.kv.chat_reserve_bytes = chat;
    r.kv.page_bytes = 16384;
    r.kv.work = OSC_KV_RUN;
    r.kv.prompt_tokens = p.n;
    r.kv.output_limit = 64;
    r.cold = r.forced64 = r.authorized = r.serial = r.unspent = r.pressureOK = true;
    return r;
}

Scenario illustration(const Request& r) {
    Scenario s{};
    s.binding = r.binding;
    s.issuedNs = 40;
    s.expiresNs = 60;
    s.origin = Origin::Scenario;
    // Entirely fictitious independent simultaneous components. Not a claim
    // about the model files, the child process, Metal memory or a real host.
    const Bytes amounts[Classes] = {4*GiB,4*GiB,256*MiB,128*MiB,256*MiB,1024*MiB,
                                    960*MiB,64*MiB,r.allocated,chat};
    for (unsigned i=0; i<Classes; ++i) s.costs[i] = {i+1,amounts[i]};
    return s;
}
void test(const Slot& s) {
    Request r = request(s);
    const auto unbounded = inspect(r);
    CHECK(unbounded.finding == Finding::NotBounded && unbounded.reason == Reason::NoProof);
    CHECK(unbounded.active == (r.kv.prompt_tokens + 63)*row);
    CHECK(unbounded.observation >= s.peak && unbounded.observation >= s.rss);
    CHECK(unbounded.allocated - unbounded.plannerTail == 45*MiB);
    CHECK(unbounded.kvRequired == unbounded.allocated+chat);
    CHECK(unbounded.hostFloor == unbounded.processFloor+chat);
    auto a = illustration(r);
    const auto v = inspect(r,&a);
    CHECK(v.finding == Finding::ScenarioOnly);
    CHECK(v.model == 8*GiB && v.processScenario == 9856*MiB+r.allocated);
    CHECK(v.hostScenario == v.processScenario + GiB + chat);
    CHECK(v.processScenario < v.hostScenario);
    auto unknown = a;
    unknown.origin = Origin::Observation;
    CHECK(inspect(r,&unknown).finding == Finding::NotBounded);
    for (unsigned i=0; i<Classes; ++i) {
        auto partial = a;
        partial.costs[i] = {};
        CHECK(inspect(r,&partial).finding == Finding::NotBounded);
        auto alias = a;
        alias.costs[i].backing = alias.costs[(i+1)%Classes].backing;
        CHECK(inspect(r,&alias).reason == Reason::Overlap);
    }
    // An exact inclusive host limit, inclusive KV limit and strict process
    // cutoff. Removing one byte from each in isolation vetoes the scenario.
    auto exact = r;
    exact.binding.hostLimit = v.hostScenario;
    exact.binding.processExclusive = v.processScenario+1;
    exact.kv.ceiling_bytes = exact.binding.kvLimit = v.kvRequired;
    auto under = [](Request q) {
        auto costs = illustration(q);
        return inspect(q,&costs);
    };
    CHECK(under(exact).finding == Finding::ScenarioOnly);
    auto low = exact;
    --low.binding.hostLimit;
    CHECK(under(low).reason == Reason::HostLimit);
    low = exact;
    --low.binding.processExclusive;
    CHECK(under(low).reason == Reason::ProcessLimit);
    low = exact;
    low.kv.ceiling_bytes = --low.binding.kvLimit;
    CHECK(under(low).reason == Reason::KVLimit);
    low = r;
    low.binding.processExclusive = v.observation;
    CHECK(inspect(low).reason == Reason::ProcessLimit);
    ++low.binding.processExclusive;
    CHECK(inspect(low).finding == Finding::NotBounded);
    low = r;
    low.binding.hostLimit = unbounded.hostFloor-1;
    CHECK(inspect(low).reason == Reason::HostLimit);
    // Hypothetical host quota with separately known 1 GiB commitment but
    // unknown child initialization. Only the longer alternative exceeds it.
    low = r;
    low.binding.hostLimit = processStop;
    auto partial = illustration(low);
    partial.costs[Initialization] = {};
    auto held = inspect(low,&partial);
    CHECK(held.finding == (s.current && s.profile==1 ? Finding::TooSmall : Finding::NotBounded));
    CHECK(held.hostFloor == v.observation + GiB + chat);

    // A sample-level veto cannot be masked by unrelated reservations.
    auto shortfall = a;
    const auto remainder = v.processScenario - v.observation;
    CHECK(remainder < shortfall.costs[RouteScratch].bytes);
    shortfall.costs[RouteScratch].bytes -= remainder + 1;
    CHECK(inspect(r,&shortfall).reason == Reason::BoundBelowObservation);
    ++shortfall.costs[RouteScratch].bytes;
    CHECK(inspect(r,&shortfall).finding == Finding::ScenarioOnly);

    for (auto slot : {ShardA, Fixed, Initialization, RouteScratch, OtherHost, ChatScratch}) {
        auto overflow = a;
        overflow.costs[slot].bytes = UINT64_MAX-(slot == ShardA ? 16383 : 0);
        CHECK(inspect(r,&overflow).reason == Reason::Overflow);
    }
    // Overflow only when adding the CLI's 1,024 extra rows.
    auto pitch = a;
    pitch.costs[Fixed].bytes = UINT64_MAX-(v.hostScenario-v.fixed)+1;
    CHECK(inspect(r,&pitch).reason == Reason::Overflow);

    auto reject = [&](auto disturb) {
        auto q = r;
        auto x = a;
        disturb(q,x);
        CHECK(inspect(q,&x).finding == Finding::Invalid);
    };
    reject([](auto& q, auto&){ q.unspent = false; });
    reject([](auto& q, auto&){ q.cold = false; });
    reject([](auto& q, auto&){ q.serial = false; });
    reject([](auto& q, auto&){ q.authorized = false; });
    reject([](auto& q, auto&){ q.forced64 = false; });
    reject([](auto& q, auto&){ q.nowNs = 60; });
    reject([](auto&, auto& x){ x.issuedNs = 51; });
    reject([](auto&, auto& x){ ++x.binding.generation; });
    reject([](auto&, auto& x){ ++x.binding.ledger; });
    reject([](auto&, auto& x){ ++x.binding.request; });
    reject([](auto&, auto& x){ ++x.binding.owner; });
    reject([](auto&, auto& x){ ++x.binding.lease; });
    reject([](auto&, auto& x){ --x.binding.processExclusive; });
    reject([](auto&, auto& x){ x.costs[PrivateKV].bytes -= 45*MiB; });
    reject([](auto&, auto& x){ x.costs[ChatKV].bytes = 1; });
    reject([](auto& q, auto&){ q.slot = 1; });
    reject([](auto& q, auto&){ q.group = 32; });
    reject([](auto& q, auto&){ q.bits = 8; });
    reject([](auto& q, auto&){ q.route.config = "wrong"; });
    reject([](auto& q, auto&){ q.plan = "other"; });
    reject([](auto& q, auto&){ q.host = "other"; });
    reject([](auto& q, auto&){ q.power = "battery"; });
    reject([](auto& q, auto&){ q.reused = 1024; });
    reject([](auto& q, auto&){ q.kv.held_private_bytes = 1; });
    reject([](auto& q, auto&){ q.kv.in_flight_bytes = 1; });
    reject([](auto& q, auto&){ q.kv.shared_rows = 6144; });
    reject([](auto& q, auto&){ q.kv.output_limit = 63; });
    reject([](auto& q, auto&){ q.kv.work = OSC_KV_CHAT; });
    reject([](auto& q, auto&){ --q.kv.chat_reserve_bytes; });
    reject([](auto& q, auto&){ ++q.binding.processExclusive; });
    reject([](auto& q, auto&){ q.allocated -= 45*MiB; });
    reject([](auto& q, auto&){ q.binding.ticket = "wrong"; });
    auto pressured = r;
    pressured.pressureOK = false;
    CHECK(inspect(pressured,&a).reason == Reason::Pressure);
    for (const auto& sibling : slots) {
        if (sibling.slot == s.slot) continue;
        // No fallback, repetition or paired job inherits the first reservation.
        CHECK(inspect(request(sibling),&a).reason == Reason::Scope);
    }
    std::cout << s.slot << ' ' << unbounded.active << ' ' << unbounded.allocated << ' '
              << unbounded.kvRequired << ' ' << unbounded.processFloor << ' '
              << unbounded.hostFloor << ' ' << held.hostFloor << '\n';
}
}
int main() {
    for (const auto& s : slots) test(s);
    std::cout << "checks " << tests << '\n';
}
