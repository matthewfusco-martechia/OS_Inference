#include "Transition.h"
#include "ColdSlots.h"
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace osc::research;
using namespace osc::research::transition;
namespace {
unsigned checks = 0;
void expect(bool ok, int line) {
    if (!ok) {
        std::cerr << "failed at line " << line << '\n';
        std::exit(1);
    }
    ++checks;
}
#define CHECK(x) expect((x), __LINE__)
constexpr Bytes MiB = 1ULL << 20, GiB = 1ULL << 30;
constexpr Limits normal{cold::maxKV, cold::processStop, 48*GiB};

struct Inputs {
    cold::Request r{};
    cold::Scenario s{};
    Snapshot initial{}, next{};

    explicit Inputs(const cold::Slot& slot) {
        const auto& p = osc::evidence::profiles[slot.profile];
        r.binding = {slot.ticket, 100, 201, 50, 47, 17, 900, normal.kv,
                     normal.processExclusive, normal.host};
        r.slot = slot.slot;
        r.route = p.current;
        r.host = p.host;
        r.power = p.power;
        r.checkpoint = p.checkpoint;
        r.tokenizer = p.tokenizer;
        r.execution = p.execution;
        r.plan = p.plan;
        r.prompt = p.dictionary.prompt;
        r.ram = p.ramBytes;
        r.nowNs = 20;
        r.allocated = p.allocatedKV;
        r.width = p.width;
        r.group = 64;
        r.bits = 4;
        r.kv.ceiling_bytes = normal.kv;
        r.kv.chat_reserve_bytes = cold::chat;
        r.kv.page_bytes = 16384;
        r.kv.prompt_tokens = p.n;
        r.kv.output_limit = 64;
        r.kv.work = OSC_KV_RUN;
        r.authorized = r.serial = r.unspent = r.cold = r.pressureOK = r.forced64 = true;
        // Fictitious disjoint amounts from the existing cold comparison.
        const Bytes costs[] = {4*GiB,4*GiB,256*MiB,128*MiB,256*MiB,GiB,
                               960*MiB,64*MiB,r.allocated,cold::chat};
        s.binding = r.binding;
        s.issuedNs = 10;
        s.expiresNs = 200;
        s.origin = cold::Origin::Scenario;
        for (unsigned i=0; i<cold::Classes; ++i) s.costs[i] = {i+1,costs[i]};
        initial = {r.binding, 21, true, true, true, false, false};
        next = initial;
        ++next.binding.request;
        ++next.binding.ledger;
        ++next.now;
        next.prefixVerified = true;
    }
};

Release receipt(const Snapshot& origin, unsigned layer, unsigned rows=0) {
    return {origin.binding, layer, 63, rows, true, true, true};
}

Comparison seed(Trial& sim, const Inputs& f, Path path=Path::Tight) {
    const auto& a = f.initial;
    auto c = sim.compare(a, path);
    CHECK(!sim.authority() && c.finding == Finding::Illustration);
    CHECK(sim.begin(a, path, c.pitch) == Finding::Illustration);
    CHECK(!sim.owned() && sim.chargedKV() == c.kv);
    CHECK(!sim.publish(a) && !sim.stage(a,1));
    for (unsigned i=0; i<layers; ++i) CHECK(sim.stage(a,i));
    CHECK(sim.owned() == c.retained && sim.publish(a) && sim.priorIntact());
    CHECK(sim.chargedKV() == c.kv);
    return c;
}

void counterexample(const Inputs& f) {
    const unsigned n = f.r.kv.prompt_tokens;
    const auto& a = f.initial;
    auto g = f.next;
    Trial inquiry(f.r,f.s,normal);
    const auto fresh = inquiry.compare(a,Path::Tight);
    CHECK(fresh.kv == (n == 8192 ? 495*MiB : 15525*MiB/10));
    CHECK(fresh.process == 9856*MiB+fresh.retained);
    CHECK(fresh.host == fresh.process+GiB+cold::chat);
    const Limits exact{fresh.kv,fresh.process+1,fresh.host};
    for (unsigned i=0; i<3; ++i) {
        auto l = exact;
        if (i==0) --l.kv;
        if (i==1) --l.processExclusive;
        if (i==2) --l.host;
        Trial below(f.r,f.s,l);
        CHECK(below.compare(a,Path::Tight).finding == Finding::Defer);
        CHECK(below.begin(a,Path::Tight,fresh.pitch) == Finding::Invalid && !below.owned());
    }
    Trial changed(f.r,f.s,exact);
    CHECK(changed.compare(a,Path::Tight).finding == Finding::Illustration);
    CHECK(changed.begin(a,Path::Stock,fresh.pitch+1024) == Finding::Requote);
    CHECK(!changed.stage(a,0) && !changed.owned());
    CHECK(changed.begin(a,Path::Tight,fresh.pitch) == Finding::Invalid);
    auto stock = changed.compare(a,Path::Stock);
    CHECK(stock.finding == Finding::Defer && stock.kv == fresh.kv + 45*MiB);
    CHECK(!changed.stage(a,0) && !changed.owned());
    Trial arbitrary(f.r,f.s,normal);
    CHECK(arbitrary.compare(a,Path::Tight).finding == Finding::Illustration);
    CHECK(arbitrary.begin(a,Path::Tight,fresh.pitch+1) == Finding::Requote);
    CHECK(!arbitrary.stage(a,0));
    CHECK(arbitrary.compare(a,Path::Stock).finding == Finding::Illustration);
    CHECK(arbitrary.begin(a,Path::Stock,stock.pitch) == Finding::Illustration);
    CHECK(arbitrary.stage(a,0));
    CHECK(arbitrary.begin(a,Path::Tight,fresh.pitch) == Finding::Invalid);
    CHECK(!arbitrary.stage(a,1) && !arbitrary.publish(a));
    CHECK(arbitrary.owned() == stock.retained/layers);
    CHECK(arbitrary.release(a,receipt(a,0)) && !arbitrary.owned());
    Trial expanded(f.r,f.s,normal);
    const auto large = seed(expanded,f,Path::Stock);
    CHECK(expanded.compare(g,Path::AtomicGrowth).finding == Finding::Invalid);
    auto same = expanded.compare(g,Path::InPlace);
    CHECK(same.kv == large.kv && same.oldAtPeak == 0 && same.pitch == large.pitch);
    CHECK(expanded.begin(g,Path::InPlace,same.pitch) == Finding::Illustration);
    CHECK(!expanded.stage(g,0) && expanded.publish(g));
    CHECK(!expanded.release(g,receipt(a,0)) && expanded.owned() == large.retained);

    seed(inquiry,f);
    CHECK(inquiry.compare(g,Path::InPlace).finding == Finding::Invalid);
    auto atomic = inquiry.compare(g,Path::AtomicGrowth);
    CHECK(atomic.kv == atomic.retained + fresh.retained + cold::chat);
    CHECK(atomic.kv == (n == 8192 ? 945 : 3060)*MiB);
    CHECK(atomic.finding == (n == 8192 ? Finding::Illustration : Finding::Defer));
    g.prefixVerified = false;
    CHECK(inquiry.compare(g,Path::Replace).kv == atomic.kv);
    g.surrendered = true;
    CHECK(inquiry.compare(g,Path::Replace).finding == Finding::Invalid);
    CHECK(inquiry.compare(g,Path::SurrenderGrowth).finding == Finding::Invalid);
    g.prefixVerified = true;
    const auto seq = inquiry.compare(g,Path::SurrenderGrowth);
    CHECK(seq.finding == Finding::Illustration && seq.pitch == atomic.pitch);
    CHECK(seq.kv == atomic.retained + fresh.retained / layers + cold::chat);
    CHECK(seq.kv == (n == 8192 ? 9153*MiB/16 : 1656*MiB));
    CHECK(seq.host == seq.process+GiB+cold::chat);
    std::cout << n << ' ' << stock.kv << ' ' << fresh.kv << ' ' << seq.retained+cold::chat
              << ' ' << atomic.kv << ' ' << seq.kv << '\n';

    Trial shortOne(f.r,f.s,{seq.kv-1,normal.processExclusive,normal.host});
    seed(shortOne,f);
    CHECK(shortOne.compare(g,Path::SurrenderGrowth).finding == Finding::Defer);
    Trial serial(f.r,f.s,{seq.kv,seq.process+1,seq.host});
    seed(serial,f);
    CHECK(serial.compare(g,Path::SurrenderGrowth).finding == Finding::Illustration);
    CHECK(serial.begin(g,Path::SurrenderGrowth,seq.pitch) == Finding::Illustration);
    CHECK(!serial.release(g,receipt(a,0,n+63)));
    for (unsigned i=0; i<layers; ++i) {
        CHECK(serial.stage(g,i));
        CHECK(!serial.stage(g,i+1));
        CHECK(!serial.publish(g));
        const auto pending = ((layers-i)*fresh.retained + (i+1)*seq.retained) / layers;
        CHECK(serial.owned() == pending && serial.chargedKV() == seq.kv);
        CHECK((serial.owned()+cold::chat == seq.kv) == (i == layers-1));
        const auto correct = receipt(a,i,n+63);
        for (unsigned bad=0; bad<10; ++bad) {
            auto ack = correct;
            switch (bad) {
            case 0: ++ack.allocation.owner; break;
            case 1: ++ack.allocation.generation; break;
            case 2: ++ack.allocation.lease; break;
            case 3: ack.allocation = g.binding; break;
            case 4: ack.drained = false; break;
            case 5: ack.planeMask ^= 1; break;
            case 6: ack.noAliases = false; break;
            case 7: ack.relinquished = false; break;
            case 8: --ack.verifiedCopyRows; break;
            case 9: ++ack.layer; break;
            }
            CHECK(!serial.release(g,ack) && serial.owned() == pending);
        }
        CHECK(serial.release(g,correct) && !serial.release(g,correct));
        CHECK(!serial.priorIntact());
    }
    CHECK(serial.publish(g) && !serial.publish(g));
    CHECK(serial.owned() == seq.retained && serial.chargedKV() == seq.retained + cold::chat);
    CHECK(!serial.finished() && serial.retire(g));
    for (unsigned i=0; i<layers; ++i) CHECK(serial.release(g,receipt(g,i)));
    CHECK(serial.finished() && !serial.owned() && !serial.authority());
}

void cancellation(const Inputs& f) {
    auto g = f.next;
    Trial moving(f.r,f.s,normal);
    const auto previous = seed(moving,f);
    g.surrendered = true;
    const auto next = moving.compare(g,Path::SurrenderGrowth);
    CHECK(moving.begin(g,Path::SurrenderGrowth,next.pitch) == Finding::Illustration);
    CHECK(moving.stage(g,0) && moving.priorIntact());
    CHECK(moving.release(g,receipt(f.initial,0,f.r.kv.prompt_tokens+63)));
    CHECK(moving.stage(g,1));
    const auto retained = moving.owned();
    auto revoked = g;
    revoked.authorized = false;
    CHECK(!moving.publish(revoked));
    CHECK(!moving.priorIntact() && !moving.stage(g,2) && !moving.publish(g));
    CHECK(moving.owned() == retained && moving.chargedKV() == retained + cold::chat);
    CHECK(moving.retire(g));
    for (unsigned i=1; i<layers; ++i) CHECK(moving.release(g,receipt(f.initial,i)));
    for (unsigned i=0; i<2; ++i) CHECK(moving.release(g,receipt(g,i)));
    CHECK(moving.finished() && !moving.owned());

    if (f.r.kv.prompt_tokens == 8192) {
        for (bool commit : {false,true}) {
            g = f.next;
            g.prefixVerified = false;
            Trial replace(f.r,f.s,normal);
            seed(replace,f);
            auto q = replace.compare(g,Path::Replace);
            CHECK(replace.begin(g,Path::Replace,q.pitch) == Finding::Illustration);
            for (unsigned i=0; i<layers; ++i) CHECK(replace.stage(g,i));
            CHECK(!replace.release(g,receipt(f.initial,0)));
            CHECK(replace.owned() == previous.retained + q.retained);
            if (commit) CHECK(replace.publish(g));
            else replace.cancel();
            CHECK(replace.priorIntact() != commit);
            CHECK(!replace.publish(g) && replace.chargedKV() == q.kv);
            for (unsigned i=0; i<layers; ++i) {
                CHECK(!replace.release(g,receipt(commit?g:f.initial,i)));
                CHECK(replace.release(g,receipt(commit?f.initial:g,i)));
            }
            CHECK(replace.owned() == (commit ? q.retained : previous.retained));
        }
    }
}

void refused(const Inputs& f) {
    for (unsigned k=0; k<6; ++k) {
        auto s=f.s;
        if (k==0) s.origin=cold::Origin::Observation;
        else if (k==1) s.origin=cold::Origin::Unknown;
        else if (k==2) s.costs[cold::RouteScratch]={};
        else if (k==3) s.costs[cold::ChatScratch]={};
        else if (k==4) s.costs[cold::OtherHost].backing=s.costs[cold::ChatKV].backing;
        else s.costs[cold::RouteScratch].bytes=std::numeric_limits<Bytes>::max();
        Trial inert(f.r,s,normal);
        CHECK(inert.compare(f.initial,Path::Tight).finding ==
              (k<4 ? Finding::Unknown : Finding::Invalid));
        CHECK(!inert.authority() && !inert.owned());
    }
    for (unsigned k=0; k<8; ++k) {
        Trial stale(f.r,f.s,normal);
        CHECK(stale.compare(f.initial,Path::Tight).finding == Finding::Illustration);
        auto a = f.initial;
        switch (k) {
        case 0: ++a.binding.owner; break;
        case 1: ++a.binding.ledger; break;
        case 2: ++a.binding.request; break;
        case 3: ++a.binding.generation; break;
        case 4: ++a.binding.lease; break;
        case 5: a.now = f.s.expiresNs; break;
        case 6: a.authorized = false; break;
        case 7: a.pressureOK = false; break;
        }
        CHECK(stale.begin(a,Path::Tight,8704) == Finding::Invalid);
        CHECK(stale.compare(f.initial,Path::Tight).finding == Finding::Invalid);
        CHECK(!stale.stage(f.initial,0) && !stale.owned());
    }
}
}
int main() {
    for (const auto& s : cold::slots) {
        if (!s.current || s.logbook || (s.slot != 3 && s.slot != 13)) continue;
        Inputs f(s);
        counterexample(f);
        cancellation(f);
        refused(f);
    }
    std::cout << "checks " << checks << '\n';
}
