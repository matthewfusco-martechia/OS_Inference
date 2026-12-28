// A synthetic trusted host for the CPU reference. All live handles are local.
#include "CompatibleOrder.hpp"
#include <iostream>
using namespace compatible;

namespace {
Ticket ticket(const Grant& g, uint32_t id, uint32_t length) {
    return {g.scope, id, id % 2, length, g.cap, 100, true, true};
}

template<class F> void rejects(F operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::logic_error("accepted an invalid host record");
}

void negativeControls() {
    Grant g{{1, 2, 3, 4, 5, 6}, 30660, UINT16_MAX};
    auto a = ticket(g, 0, 32679), b = ticket(g, 1, 32676);
    const Pair pair{a, b};
    auto revoked = g;
    revoked.live &= ~2u;
    const auto f = forecast(g, pair);
    require(f.rows == 30645 && f.hit == f.rows && width(a.n) == 2043, "mixed-length hit");
    for (auto& part : b.scope) {
        ++part;
        rejects([&]{ forecast(g, {a, b}); });
        --part;
    }
    for (int field = 0; field < 6; ++field) {
        auto t = b;
        if (field == 0) t.verified = false;
        if (field == 1) t.verifiedRows--;
        if (field == 2) t.publicId = 0;
        if (field == 3) t.slot = 0;
        if (field == 4) t.independent = false;
        if (field == 5) t.n = 131072;
        rejects([&]{ forecast(g, {a, t}); });
    }
    rejects([&]{ blocked(revoked, {a,b}); });
    rejects([&]{ blocked(g, {a,b,a,b}); });
    rejects([&]{ blocked(g, Ready(10,a)); });
    rejects([&]{ budget(OSC_KV_RUN, a.n, outputs, f.seedHeld, f.hit+1); });
    rejects([&]{ budget(OSC_KV_RUN, a.n, outputs, prior(), f.hit); });
    rejects([&]{ budget(OSC_KV_RUN, 10, outputs, {0,UINT64_MAX,1}); });
    const auto edge = budget(OSC_KV_CHAT, 2048, 256, {0,limit-reserve,0});
    const auto over = budget(OSC_KV_CHAT, 2048, 256, {0,limit-reserve,1});
    require(edge.fits && edge.cost.required_bytes == limit &&
            !over.fits && over.cost.required_bytes == limit + 1, "reserve edge");
    auto large = b;
    large.n = 90000;
    rejects([&]{ forecast(g, {a,large}); });

    auto edited = pair;
    ++edited[0].publicId;
    require(forecast(g, edited).hit == 0, "edited public handle");
    ++edited[1].publicId;
    require(forecast(g, edited).seedHeld == f.seedHeld, "equal allocation control");
    Gate live(g, pair);
    require(live.poll(g, true, prior()).action == Action::create, "create");
    const auto hold = live.expected();
    for (Chat chat : {Chat{2,41,64,true}, {1,41,64,false}, {1,2049,1,true},
                      {1,1,257,true}, {1,0,64,true}, {1,10,0,true}})
        rejects([&]{ live.poll(g, true, hold, &chat); });
    rejects([&]{ live.poll(g, true, prior()); });
    rejects([&]{ live.publish(g, {edited,30645,2043,true}); });
    rejects([&]{ live.publish(g, {pair,30645,2043,false}); });
    rejects([&]{ live.publish(g, {pair,30660,2043,true}); });
    rejects([&]{ live.publish(g, {pair,30645,2044,true}); });
    rejects([&]{ live.commit(g, pair); });
    live.publish(g, {pair,30645,2043,true});
    require(live.poll(g, true, f.seedHeld).shared == f.hit, "real hit");
    rejects([&]{ live.commit(g, edited); });
    live.commit(g, pair);
    rejects([&]{ live.release(g, {pair,Owned::receiver,true,prior()}); });
    rejects([&]{ live.release(g, {edited,Owned::both,true,prior()}); });
    live.release(g, {pair,Owned::both,true,prior()});
    rejects([&]{ live.release(g, {pair,Owned::both,true,prior()}); });

    // A gate that observed a revoked grant cannot be revived by a stale copy.
    for (int at = 0; at < 5; ++at) {
        Gate revokedGate(g, pair);
        auto transition = [&](int i, const Grant& grant) {
            switch (i) {
                case 1: revokedGate.publish(grant, {pair,30645,2043,true}); break;
                case 3: revokedGate.commit(grant, pair); break;
                case 4: revokedGate.release(grant, {pair,Owned::both,true,prior()}); break;
                default: revokedGate.poll(grant, true, revokedGate.expected());
            }
        };
        for (int i = 0; i < at; ++i) transition(i,g);
        const auto before = revokedGate.expected();
        rejects([&]{ transition(at, revoked); });
        rejects([&]{ transition(at, g); });
        require(before == revokedGate.expected(), "released on revocation");
    }

    b.n = 32704;
    const Pair miss{a,b};
    const auto lost = forecast(g, miss);
    require(!lost.receiver.fits && lost.hit == 0 && width(b.n) == 2044, "wrong width");
    Gate blockedGate(g, miss);
    blockedGate.poll(g, true, prior());
    blockedGate.publish(g, {miss,30645,2043,true});
    const Release ok{miss,Owned::seed,true,prior()};
    rejects([&]{ blockedGate.release(g, ok); });
    require(blockedGate.poll(g, true, lost.seedHeld).action == Action::refused, "capacity denial");
    rejects([&]{ blockedGate.poll(g, true, prior()); });
    auto stale = miss;
    stale[1].id = 3;
    rejects([&]{ blockedGate.release(g, {stale,Owned::seed,true,prior()}); });
    ++stale[0].scope[4];
    stale[1] = miss[1];
    rejects([&]{ blockedGate.release(g, {stale,Owned::seed,true,prior()}); });
    rejects([&]{ blockedGate.release(g, {miss,Owned::seed,false,prior()}); });
    rejects([&]{ blockedGate.release(g, {miss,Owned::seed,true,lost.seedHeld}); });
    blockedGate.release(g, ok);
    rejects([&]{ blockedGate.release(g, ok); });
    const auto retry = blockedGate.poll(g, true, prior());
    require(retry.action == Action::retry && !retry.shared, "unshared private retry");

    // A mismatch where everything fits must retain both private charges.
    Grant shortGrant{g.scope,6144,g.live};
    auto shortA = ticket(shortGrant, 0, 8192), shortB = ticket(shortGrant, 1, 8193);
    require(forecast(shortGrant,{shortA,shortB}).hit == 6144, "same original width");
    ++shortB.publicId;
    auto privateB = forecast(shortGrant,{shortA,shortB});
    require(privateB.receiver.fits && !privateB.hit &&
            privateB.receiver.cost.tail_bytes == budget(OSC_KV_RUN,8193,outputs,{}).cost.tail_bytes,
            "private suffix or edited descriptor reused");
}

// Try a maximum-size foreground request before each synthetic dispatch,
// during every pause and while waiting for release. No state is allocated.
Decision advance(Gate& gate, const Grant& g, Hold h) {
    const Chat chat{g.scope[0],2048,256,true};
    require(gate.poll(g, false, h, &chat).action == Action::drain, "undrained lane");
    const auto r = gate.poll(g, true, h, &chat);
    require(r.action == Action::chat && !r.shared && r.required <= limit &&
            r.required == h.prefix+h.tails+h.paused+reserve && gate.expected() == h,
            "lost private chat capacity or mutated background");
    return gate.poll(g, true, h);
}

void exercise(const Grant& g, const Pair& p) {
    Gate gate(g, p);
    const auto f = forecast(g, p);
    const auto first = advance(gate, g, prior());
    require(first.action == Action::create && first.shared == f.rows, "seed");
    require(advance(gate, g, {0,prior().tails,f.seed.cost.extra_bytes}).action == Action::busy,
            "double create");
    gate.publish(g, {p, first.shared,width(p[0].n),true});
    const auto second = advance(gate, g, f.seedHeld);
    const bool denied = !f.receiver.fits;
    auto running = f.seedHeld;
    auto final = second;
    if (denied) {
        require(second.action == Action::refused && second.required > limit && !second.shared,
                "unfunded admission");
        require(advance(gate, g, f.seedHeld).action == Action::owner, "retry without release");
        gate.release(g, {p, Owned::seed,true,prior()});
        running = prior();
        final = advance(gate, g, running);
    }
    require(final.action == (denied ? Action::retry : Action::receive) && final.shared == f.hit,
            "wrong receiver");
    running.paused = (denied ? f.retry : f.receiver).cost.extra_bytes;
    require(advance(gate, g, running).action == Action::busy, "duplicate receiver");
    gate.commit(g, p);
    require(advance(gate, g, f.finalHeld).action == Action::owner, "premature reset");
    gate.release(g, {p, denied ? Owned::receiver : Owned::both,true,prior()});
    require(gate.poll(g, true, prior()).action == Action::done, "did not release");
    const auto seed = f.seedHeld.prefix + f.seedHeld.tails;
    const auto retained = std::max(seed, f.finalHeld.prefix + f.finalHeld.tails);
    std::cout << ' ' << p[0].id << ' ' << p[1].id << ' ' << first.shared << ' ' << final.shared
              << ' ' << first.required << ' ' << seed << ' ' << second.required << ' ' << denied
              << ' ' << (denied ? final.required : 0) << ' ' << std::max(first.required, final.required)
              << ' ' << retained;
}
} // namespace

int main() {
    try {
        negativeControls();
        for (uint32_t index = 0; index < 128; ++index) {
            Grant g{{1,2,3,4,5,index+1}, 0,UINT16_MAX};
            require(bool(std::cin >> g.cap), "missing cap");
            Ready jobs;
            uint32_t seen = 0;
            for (size_t j = 0; j < 16; ++j) {
                uint32_t id, n;
                require(bool(std::cin >> id >> n) && id < 16 && !(seen & (1u<<id)), "ticket");
                require(j == 0 || id % 2 != jobs.back().slot, "slot order");
                seen |= 1u << id;
                jobs.push_back(ticket(g,id,n));
            }
            std::cout << index;
            for (size_t i = 0; i < jobs.size();) {
                const Ready ready(jobs.begin()+i, jobs.begin()+std::min(jobs.size(),i+window));
                const auto group = blocked(g,ready);
                for (size_t j = 0; j < group.size(); j += 2) exercise(g, {group[j],group.at(j+1)});
                i += group.size();
            }
            std::cout << '\n';
        }
        std::cin >> std::ws;
        require(std::cin.eof(), "trailing fixture");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
