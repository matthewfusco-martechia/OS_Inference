#include "Policy.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
using namespace osc::research::adaptive;
using namespace osc::evidence;
constexpr uint64_t MiB = 1ULL << 20, GiB = 1024 * MiB;
size_t checks = 0;
void check(bool ok, int line) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "adaptive policy check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) check((x), __LINE__)

// Simulated, disjoint bounds. None of these charges is a measurement.
struct Trial {
    const Profile& p;
    Request r{};
    OscMetricBounds a{}, b{};
    OscMetricCharge costs[2][4] = {
        {{1,8*GiB,OSC_METRIC_MODEL}, {2,256*MiB,OSC_METRIC_FIXED},
         {3,64*MiB,OSC_METRIC_FOREGROUND}, {4,1280*MiB,OSC_METRIC_ROUTE}},
        {{5,1536*MiB,OSC_METRIC_ROUTE}, {3,64*MiB,OSC_METRIC_FOREGROUND},
         {2,256*MiB,OSC_METRIC_FIXED}, {1,8*GiB,OSC_METRIC_MODEL}}
    };
    Trial(const Trial&) = delete;
    explicit Trial(const Profile& src, bool dictionary=true) : p(src) {
        auto& h = r.env;
        h.host = p.host; h.power = p.power; h.ramBytes = p.ramBytes; h.chunkWidth = p.width;
        h.checkpoint = p.checkpoint; h.tokenizer = p.tokenizer; h.execution = p.execution;
        h.plan = p.plan; h.prompt = dictionary ? p.dictionary.prompt : p.logbook.prompt;
        h.authorized = h.serialized = h.fallbackChecked = h.offlineReplay = true;
        h.thermalOK = h.pressureOK = h.loaded = h.greedyForced64 = true;
        auto& live = r.live;
        live.key = {1,2,3,4,5,6,7,8};
        live.nowNs = 30;
        live.ceiling = 12*GiB;
        auto& q = live.input;
        q.ceiling_bytes = 2560*MiB;
        q.chat_reserve_bytes = 2560*46080;
        q.page_bytes = 16384; q.prompt_tokens = p.n; q.output_limit = 64;
        q.work = OSC_KV_RUN;
        r.original = {p.original,8,p.allocatedKV,&a,h.prompt,p.original.config};
        r.alternative = {p.current,9,p.allocatedKV,&b,h.prompt,p.current.config};
        sync();
    }
    void sync() {
        auto& l = r.live;
        l.accepted = osc_project_budget(&l.input,&l.observed);
        uint32_t absent = OSC_METRIC_ALL & ~(OSC_METRIC_MODEL|OSC_METRIC_FIXED|
                                             OSC_METRIC_FOREGROUND|OSC_METRIC_ROUTE);
        a = {l.key,20,40,l.ceiling,l.input,costs[0],4,absent};
        b = {l.key,22,38,l.ceiling,l.input,costs[1],4,absent};
        b.key.route = r.alternative.id;
    }
    Execution event(Arm which) const {
        bool alt = which == Arm::Alternative;
        const auto& v = alt ? r.alternative : r.original;
        auto task = p.dictionary.prompt == r.env.prompt ? p.dictionary : p.logbook;
        return {v.bounds->key, v.build, task.prompt, task.predictions, alt ? p.marker : Text{},
                p.allocatedKV,0,64,r.live.nowNs,35,10035};
    }
};

template<typename Edit>
void reject(const Profile& p, Edit edit, Disposition action, Cause cause) {
    Trial t(p);
    edit(t);
    auto d = advise(t.r);
    CHECK(d.action == action && d.cause == cause && d.evidence == nullptr);
}

void rejectRequests(const Profile& p) {
    using D = Disposition;
    using C = Cause;
#define NO(change, act, why) reject(p, [](Trial& t) { t.change; }, D::act, C::why)
    NO(r.env.authorized=false,Denied,Authority);
    NO(r.env.serialized=false,Denied,Authority);
    NO(r.env.fallbackChecked=false,Denied,MissingFallback);
    NO(r.env.offlineReplay=false,ExistingPolicy,Scope);
    NO(r.env.pressureOK=false,Defer,Pressure);
    NO(r.env.thermalOK=false,Defer,Pressure);
    NO(r.env.host="Apple M4",ExistingPolicy,UnknownDevice);
    NO(r.env.power="Battery Power",ExistingPolicy,UnknownDevice);
    NO(r.env.ramBytes=64*GiB,ExistingPolicy,UnknownDevice);
    NO(r.env.tokenizer="altered",ExistingPolicy,Model);
    NO(r.env.plan="new",ExistingPolicy,Model);
    NO(r.env.checkpoint="wrong",ExistingPolicy,Model);
    NO(r.env.execution="K32",ExistingPolicy,Model);
    NO(r.env.prompt="unseen",ExistingPolicy,Request);
    NO(r.env.reused=1,ExistingPolicy,Request);
    NO(r.env.loaded=false,ExistingPolicy,Request);
    NO(r.env.greedyForced64=false,ExistingPolicy,Request);
    NO(r.env.chunkWidth++,ExistingPolicy,Request);
    NO(r.live.input.page_bytes=8192,ExistingPolicy,Request);
    NO(r.live.input.work=OSC_KV_CHAT,ExistingPolicy,Request);
    NO(r.live.input.output_limit--,ExistingPolicy,Request);
    NO(r.live.input.chat_reserve_bytes--,ExistingPolicy,Request);
    NO(r.live.input.chat_reserve_bytes=0,ExistingPolicy,Request);
    NO(r.env.prompt=t.p.logbook.prompt,Denied,Ledger);
    NO(r.alternative.reservedPrompt=t.p.logbook.prompt,Denied,Ledger);
    NO(r.original.reservedConfig=t.p.current.config,Denied,Ledger);
    NO(r.alternative.reservedConfig=t.p.original.config,Denied,Ledger);
    NO(r.live.input.prompt_tokens++,ExistingPolicy,Request);
    NO(r.live.input.held_private_bytes=1,ExistingPolicy,Request);
    NO(r.live.input.held_prefix_bytes=1,ExistingPolicy,Request);
    NO(r.live.input.in_flight_bytes=1,ExistingPolicy,Request);
    NO(r.live.input.shared_rows=2044,ExistingPolicy,Request);
    NO(r.live.input.candidate_rows=2044,ExistingPolicy,Request);
    NO(r.original.build.binary="other",Denied,Original);
    NO(r.original.build.config="other",Denied,Original);
    NO(r.original.id++,Denied,Original);
    NO(r.original.allocatedKV--,Denied,Original);
    NO(r.alternative.allocatedKV--,ExistingPolicy,Alternative);
    NO(r.alternative.build.binary="other",ExistingPolicy,Alternative);
    NO(r.alternative.build.config="other",ExistingPolicy,Alternative);
    NO(r.alternative.build.build="different",ExistingPolicy,Alternative);
    NO(r.alternative.id=8,ExistingPolicy,Alternative);
    NO(r.original.bounds=nullptr,Denied,Unconfirmed);
    NO(r.alternative.bounds=nullptr,Denied,Unconfirmed);
    NO(r.live.ceiling=UINT64_MAX,Denied,Invalid);
    NO(r.live.observed.required_bytes++,Denied,Unconfirmed);
    NO(r.live.accepted=0,Denied,Unconfirmed);
    NO(b.key.ledger++,Denied,Unconfirmed);
    NO(b.key.generation++,Denied,Unconfirmed);
    NO(a.key.lease++,Denied,Unconfirmed);
    NO(a.key.request++,Denied,Unconfirmed);
    NO(b.key.device++,Denied,Unconfirmed);
    NO(b.key.route++,Denied,Unconfirmed);
    NO(a.expiresNs=30,Denied,Unconfirmed);
    NO(b.issuedNs=31,Denied,Unconfirmed);
    NO(costs[0][0].bytes=UINT64_MAX,Denied,Unconfirmed);
    NO(costs[0][1].id=1,Denied,Unconfirmed);
    NO(costs[0][1].id=99,Denied,Ledger);
    NO(costs[1][1].bytes++,Denied,Ledger);
    NO(b.count=0,Denied,Unconfirmed);
#undef NO
}

void mappingFloor(const Profile& p) {
    // The checkpoint identity and the two 16 KiB-rounded shard lengths
    // are independently verified by ProjectRouteBudget.
    constexpr uint64_t floor = 5354389504ULL + 2953527296ULL;
    for (bool dictionary : {false,true}) {
        Trial t(p,dictionary);
        const Decision before = advise(t.r);
        CHECK(before.action == Disposition::Compare);
        const auto originalScratch = t.costs[0][3].bytes;
        const auto alternativeScratch = t.costs[1][0].bytes;
        auto split = [&](uint64_t model) {
            t.costs[0][0].bytes = t.costs[1][3].bytes = model;
            t.costs[0][3].bytes = originalScratch + 8*GiB - model;
            t.costs[1][0].bytes = alternativeScratch + 8*GiB - model;
        };
        split(floor);
        const auto edge = advise(t.r);
        CHECK(edge.action == Disposition::Compare && edge.evidence == &p);
        for (uint64_t missing : {1ULL,16384ULL}) {
            split(floor-missing);
            const auto shortfall = advise(t.r);
            CHECK(shortfall.action==Disposition::Denied && shortfall.cause==Cause::InsufficientBound);
            CHECK(!shortfall.evidence);
            CHECK(shortfall.original.total==before.original.total &&
                  shortfall.alternative.total==before.alternative.total);
            for (auto arm : {Arm::Original,Arm::Alternative})
                CHECK(!audit(t.r,arm,t.event(arm)).consistent);
        }
        split(floor+16384);
        CHECK(advise(t.r).action==Disposition::Compare);
    }
}

void caps(const Profile& p) {
    Trial t(p);
    auto& l = t.r.live;
    const auto d = advise(t.r);
    CHECK(d.action == Disposition::Compare && d.evidence == &p);
    CHECK(d.original.kv == p.allocatedKV + l.input.chat_reserve_bytes);
    CHECK(d.original.kv == d.alternative.kv);
    CHECK(d.original.extraKV == 45*MiB && d.alternative.extraKV == 45*MiB);
    CHECK(d.alternative.total == d.alternative.kv + 8*GiB + (256+64+1536)*MiB);
    CHECK(d.original.total + 256*MiB == d.alternative.total);
    CHECK(d.original.process == 8*GiB + (256+1280)*MiB + p.allocatedKV);
    CHECK(d.alternative.process == 8*GiB + (256+1536)*MiB + p.allocatedKV);
    for (int arm = 0; arm < 2; ++arm) {
        Trial edge(p);
        const auto sample = arm ? p.peakBytes : p.originalPeakBytes;
        auto& scratch = arm ? edge.costs[1][0].bytes : edge.costs[0][3].bytes;
        scratch = sample - (8*GiB + 256*MiB + p.allocatedKV);
        CHECK(advise(edge.r).action == Disposition::Compare);
        --scratch;
        auto below = advise(edge.r);
        CHECK(below.cause == Cause::InsufficientBound && below.action == Disposition::Denied);
        auto limit = arm ? below.alternative : below.original;
        CHECK(limit.total > sample && limit.process == sample-1);
    }
    if (p.n == 8192) {
        Trial hidden(p);
        hidden.costs[0][3].bytes = 800*MiB;
        auto result = advise(hidden.r);
        CHECK(result.cause == Cause::InsufficientBound);
        CHECK(result.original.process == 10145497088ULL);
        CHECK(result.original.total == 10330570752ULL);
    }
    l.ceiling = d.alternative.total;
    l.input.ceiling_bytes = d.alternative.kv;
    t.sync();
    CHECK(advise(t.r).action == Disposition::Compare);
    --l.ceiling;
    t.sync();
    CHECK(advise(t.r).cause == Cause::TotalLimit);
    ++l.ceiling;
    --l.input.ceiling_bytes;
    t.sync();
    CHECK(l.accepted && advise(t.r).cause == Cause::KvLimit);
    l.input.ceiling_bytes -= 45*MiB;
    t.sync();
    CHECK(!l.accepted && advise(t.r).cause == Cause::KvLimit);
    l.input.ceiling_bytes = 2560*MiB;
    l.ceiling = std::max(p.originalPeakBytes,p.peakBytes) - 1;
    t.costs[0][3].bytes = t.costs[1][0].bytes = MiB;
    t.sync();
    CHECK(advise(t.r).cause == Cause::SampleLimit);
    l.ceiling = 12*GiB;
    t.sync();
    CHECK(advise(t.r).cause == Cause::InsufficientBound);
    // The smaller, stock allocation fits in uint64_t. Adding the actual AC
    // padding to the total overflows. The extra 45 MiB cannot disappear.
    t.costs[0][3].bytes = UINT64_MAX - l.observed.required_bytes - 8*GiB - 320*MiB;
    auto overflow = advise(t.r);
    CHECK(overflow.action == Disposition::Denied && overflow.original.status==OSC_METRIC_INVALID);
    CHECK(overflow.original.total == 0);
}

void receipts(const Profile& p, bool dictionary) {
    Trial t(p,dictionary);
    for (Arm arm : {Arm::Original,Arm::Alternative}) {
        const auto original = t.event(arm);
        auto ok = audit(t.r,arm,original);
        CHECK(ok.consistent && ok.firstWaitNs == 10000);
        auto foreign = arm == Arm::Original ? Arm::Alternative : Arm::Original;
        CHECK(!audit(t.r,foreign,original).consistent);
        Execution x;
#define BAD(change) x = original; x.change; CHECK(!audit(t.r,arm,x).consistent)
        BAD(key.device++); BAD(key.reader++); BAD(key.profile++); BAD(key.lease++);
        BAD(key.generation++); BAD(key.ledger++); BAD(key.request++); BAD(key.route++);
        BAD(prompt="other"); BAD(predictions="mismatch"); BAD(marker="wrong");
        BAD(build.config="modified"); BAD(build.binary="modified"); BAD(build.build="other");
        BAD(allocatedKV--); BAD(reused=1); BAD(predicted=63); BAD(admittedNs++);
        BAD(startNs=29); BAD(startNs=38); BAD(startNs=40); BAD(firstNs=35); BAD(firstNs=34);
#undef BAD
    }
}

// The archive supplies 16 timed rows. Host identities, ledger and
// clock origins are synthetic. Only the actual first-ID delta is reused.
void archived() {
    unsigned seen[2][2][2][2]{};
    uint64_t totals[2][2]{};
    for (int i = 0; i < 16; ++i) {
        unsigned length, arm, task, rep;
        std::string prompt, predictions, marker, binary, config, build;
        uint64_t bytes, wait;
        unsigned reuse, predicted;
        CHECK(bool(std::cin >> length >> arm >> task >> rep >> prompt >> predictions >> marker >>
                   binary >> config >> build >> bytes >> reuse >> predicted >> wait));
        CHECK(length < 2 && arm < 2 && task < 2 && rep < 2);
        CHECK(!seen[length][arm][task][rep]++);
        const auto& p = profiles[length];
        auto which = arm ? Arm::Alternative : Arm::Original;
        Trial t(p,!task);
        t.r.live.key.request = 100+i;
        t.sync();
        auto x = t.event(which);
        x.prompt = prompt;
        x.predictions = predictions;
        x.build = {build,binary,config};
        x.marker = marker=="-" ? Text{} : Text(marker);
        x.allocatedKV = bytes;
        x.reused = reuse;
        x.predicted = predicted;
        CHECK(wait && wait <= UINT64_MAX-x.startNs && wait <= UINT64_MAX-totals[length][arm]);
        x.firstNs = x.startNs+wait;
        auto match = audit(t.r,which,x);
        CHECK(match.consistent && match.firstWaitNs == wait);
        totals[length][arm] += match.firstWaitNs;
    }
    std::string extra;
    CHECK(!(std::cin >> extra));
    for (int i=0; i<2; ++i) {
        CHECK(totals[i][0] == profiles[i].originalNs && totals[i][1] == profiles[i].currentNs);
    }
}

} // namespace

int main() {
    CHECK(advise({}).action==Disposition::Denied);
    for (const auto& p : profiles) {
        rejectRequests(p);
        mappingFloor(p);
        caps(p);
        receipts(p,true);
        receipts(p,false);
    }
    archived();
    std::printf("PASS %zu offline checks including 16 archived route records and both TTFT totals\n", checks);
}
