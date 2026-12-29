// No engine, mappings or tokens from a checkpoint. The matcher and chat
// boundary below are exact function bodies extracted by check.py.
#include "Policy.h"
#include "AdmissionHooks.h"
#include <cstdlib>
#include <iostream>

namespace {
using namespace osc::research;
using Input = OscProjectBudgetInput;
using Budget = OscProjectBudget;
using U = uint64_t;
constexpr U MiB = 1ull<<20, normal = 2560*MiB, experimental = 6144*MiB;
constexpr U row = 46080, reserve = 2560*row;

[[noreturn]] void fail(int line) {
    std::cerr << "restore admission check failed at " << line << '\n';
    std::exit(1);
}
#define REQUIRE(x) do { if (!(x)) fail(__LINE__); } while(false)

Budget budget(Input q) {
    Budget d{};
    const bool ran = osc_project_budget(&q,&d);
    REQUIRE(d.required_bytes && ran==(d.required_bytes<=q.ceiling_bytes));
    return d;
}

void invalid(Input q) {
    Budget d{1,1,1,1,1,1,1};
    REQUIRE(!osc_project_budget(&q,&d));
    REQUIRE(!(d.held_bytes|d.candidate_bytes|d.chunk_bytes|d.tail_bytes|
              d.extra_bytes|d.peak_bytes|d.required_bytes));
}

// Exercise the real planner at all three ceilings for identical held state.
Budget edge(Input q) {
    const auto d = budget(q);
    REQUIRE(d.held_bytes == q.held_prefix_bytes+q.held_private_bytes+q.in_flight_bytes);
    REQUIRE(d.peak_bytes == d.held_bytes+d.extra_bytes);
    REQUIRE(d.required_bytes == d.peak_bytes+(q.work==OSC_KV_CHAT ? 0 : reserve));
    for (const U cap : {d.required_bytes-1,d.required_bytes,d.required_bytes+1}) {
        q.ceiling_bytes = cap;
        REQUIRE(budget(q).required_bytes==d.required_bytes);
    }
    return d;
}

void evidence(Input q,Budget d) {
    // The project route must stay outside the AC-02 alternative selector.
    OscMetricCall call{{1,2,3,4,5,6,7,8},20,12ull<<30,q,d,d.required_bytes<=q.ceiling_bytes};
    REQUIRE(osc_observe_memory(&call,nullptr).status==OSC_METRIC_MISSING);
    adaptive::Request r{};
    r.live=call;
    r.env.authorized=r.env.serialized=r.env.fallbackChecked=true;
    r.env.offlineReplay=r.env.loaded=r.env.greedyForced64=r.env.thermalOK=r.env.pressureOK=true;
    auto path = adaptive::advise(r);
    REQUIRE(path.action==adaptive::Disposition::ExistingPolicy && path.cause==adaptive::Cause::Request);

    // These sentinel bytes test disjoint reconciliation only. No real bound.
    std::vector<OscMetricCharge> charges;
    uint32_t zero=0;
    U total=d.required_bytes;
    auto charge = [&](uint32_t kind,U value,bool kv=false) {
        if (!value) { zero|=kind; return; }
        charges.push_back({kind,value,kind});
        if (!kv) total+=value;
    };
    charge(OSC_METRIC_MODEL,101); charge(OSC_METRIC_FIXED,102); charge(OSC_METRIC_OTHER,0);
    charge(OSC_METRIC_ROUTE,103); charge(OSC_METRIC_PAUSED,q.in_flight_bytes ? 104 : 0);
    charge(OSC_METRIC_FOREGROUND,q.work==OSC_KV_CHAT ? 0 : 105);
    charge(OSC_METRIC_PREFIX,q.held_prefix_bytes,true);
    charge(OSC_METRIC_PRIVATE,q.held_private_bytes,true);
    charge(OSC_METRIC_FLIGHT,q.in_flight_bytes,true);
    OscMetricBounds b{call.key,10,30,call.ceiling,q,charges.data(),charges.size(),zero};
    auto test = [&] { return osc_observe_memory(&call,&b); };
    REQUIRE(test().status==OSC_METRIC_CONFIRMED && test().required==total);
    REQUIRE(test().run==call.accepted);
    b.ceiling=call.ceiling=total-1;
    REQUIRE(test().status==OSC_METRIC_CONFIRMED && !test().run);
    b.ceiling=call.ceiling=total;
    REQUIRE(test().run==call.accepted);
    ++b.key.generation;
    REQUIRE(test().status==OSC_METRIC_MISMATCH);
    b.key=call.key;
    const auto last=charges.back();
    charges.back().id=charges.front().id;
    REQUIRE(test().status==OSC_METRIC_OVERLAP);
    charges.back()=last;
    if (d.held_bytes) {
        ++charges.back().bytes;
        REQUIRE(test().status==OSC_METRIC_DRIFT);
    }
}

void gates(size_t n,size_t width,size_t matched) {
    OscModel inert{};
    const auto end = std::min(n-1,matched+width);
    size_t last=matched;
    const auto admit = [&](size_t completed, const char* owner, size_t count,size_t output,bool cancelled=false) {
        return osc_project_admit_chat(&inert,"one",owner,n,width,completed,&last,count,output,cancelled);
    };
    REQUIRE(!admit(end,"two",2048,256) && !admit(end,"one",2048,256,true));
    REQUIRE(!admit(end,"one",2049,1) && !admit(end,"one",1,257));
    REQUIRE(!admit(matched,"one",2048,256) && !admit(end-1,"one",2048,256));
    inert.projectDecoding=true;
    REQUIRE(!admit(end,"one",2048,256));
    inert.projectDecoding=false;
    inert.projectPrepared=false;
    REQUIRE(!admit(end,"one",2048,256));
    inert.projectPrepared=true;
    REQUIRE(last==matched && admit(end,"one",2048,256));
    REQUIRE(last==end && !admit(end,"one",2048,256));
}

void scenario(uint32_t n, bool edited, bool fit) {
    const uint32_t width=n==8192 ? 2048 : 2044, cap=n==8192 ? 6144 : 30660;
    const uint32_t hit=edited ? n/2 : cap;
    // The archive reader sealed hit rows and trimmed its token table even
    // when the stock mapping's allocation still spans the full cap.
    std::vector<uint32_t> a(n,1), b(n,1);
    a[cap]=2;
    b[cap]=3;
    if (edited) a[hit]=b[hit]=4; // Both requests name the same current public revision.
    Prefix prefix;
    prefix.tokens.assign(a.begin(),a.begin()+hit);
    prefix.width=width;
    prefix.loaded=(hit/width)*layers;
    const auto match = [&](const std::vector<uint32_t>& ids) {
        return uint32_t(prefix.match("one",ids.data(),n,cap,width));
    };
    REQUIRE(match(a)==hit && match(b)==hit);
    REQUIRE(!prefix.match("two",a.data(),n,cap,width));
    REQUIRE(!prefix.match("one",a.data(),n,cap,width-1));
    REQUIRE(prefix.match("one",a.data(),n,hit-1,width)==hit-width);
    prefix.sealed=false;
    REQUIRE(!match(b));
    prefix.sealed=true;
    gates(n,width,hit);

    Input request{};
    request.ceiling_bytes=normal;
    request.page_bytes=16384;
    request.chat_reserve_bytes=reserve;
    request.prompt_tokens=n;
    request.work=OSC_KV_RESTORE;
    request.candidate_rows=fit ? hit : cap;
    const auto restored=edge(request);
    REQUIRE(restored.extra_bytes==restored.candidate_bytes && !restored.tail_bytes);
    evidence(request,restored);
    request.held_prefix_bytes=restored.candidate_bytes;
    request.candidate_rows=0;
    request.work=OSC_KV_RUN;
    request.output_limit=64;
    request.shared_rows=match(a);
    const auto first=edge(request);
    REQUIRE(first.extra_bytes==first.tail_bytes && first.required_bytes<=normal);
    evidence(request,first);
    auto chat=request;
    chat.work=OSC_KV_CHAT; chat.prompt_tokens=2048; chat.output_limit=256;
    chat.shared_rows=0; chat.in_flight_bytes=first.extra_bytes;
    const auto ticket=edge(chat);
    REQUIRE(ticket.tail_bytes==reserve && ticket.required_bytes==first.required_bytes);
    evidence(chat,ticket);
    chat.in_flight_bytes=0;
    chat.held_private_bytes=first.tail_bytes;
    REQUIRE(edge(chat).required_bytes==ticket.required_bytes); // Also a direct slot-2 CHAT in v9.

    request.held_private_bytes=first.tail_bytes+ticket.tail_bytes;
    request.shared_rows=match(b);
    const auto second=edge(request);
    REQUIRE(second.extra_bytes==first.extra_bytes);
    REQUIRE(second.held_bytes==ticket.peak_bytes);
    evidence(request,second);
    // Keep the old slot 2 while replacing it during B. When B is deferred
    // at 2560 MiB, exercise this continuation ONLY under the explicit 6 GiB control.
    chat.ceiling_bytes=second.required_bytes<=normal ? normal : experimental;
    auto control=request;
    control.ceiling_bytes=chat.ceiling_bytes;
    const auto admitted=budget(control);
    REQUIRE(admitted.required_bytes<=control.ceiling_bytes);
    chat.held_private_bytes=request.held_private_bytes;
    chat.in_flight_bytes=admitted.extra_bytes;
    auto nextTicket=edge(chat);
    REQUIRE(nextTicket.required_bytes==second.required_bytes && nextTicket.required_bytes<=chat.ceiling_bytes);
    evidence(chat,nextTicket);
    auto replacement=control;
    replacement.held_private_bytes+=admitted.tail_bytes;
    auto nextAgent=edge(replacement);
    REQUIRE(nextAgent.required_bytes==second.required_bytes+first.tail_bytes);
    evidence(replacement,nextAgent);
    // Dropping the displaced private A in advance produces the exact old
    // request and conceals the 32K edited replacement denial.
    if (n==32704 && edited && fit)
        REQUIRE(second.required_bytes<=normal && nextAgent.required_bytes>normal);

    int minRows=-1;
    U noHit=0;
    for (uint32_t i=0;i<=hit;i+=width) {
        auto other=b;
        if (i<hit) other[i]=9;
        auto x=request;
        x.shared_rows=match(other);
        REQUIRE(x.shared_rows==i);
        const auto trial=edge(x);
        if (!i) noHit=trial.required_bytes;
        if (trial.required_bytes<=normal && minRows<0) minRows=int(i);
    }
    auto forged=request;
    forged.shared_rows=cap;
    if (edited && fit) invalid(forged);
    U wrongCap=0;
    if (edited && !fit) {
        // The stock allocation covers more rows than the validated prefix.
        // The byte planner alone cannot reject a false match within that pitch.
        wrongCap=budget(forged).required_bytes;
        REQUIRE(match(b)!=cap && wrongCap<second.required_bytes);
        if (n==32704) REQUIRE(wrongCap<=normal && second.required_bytes>normal);
    }
    auto bad=request;
    --bad.shared_rows;
    invalid(bad);
    bad=request;
    bad.held_prefix_bytes=0;
    invalid(bad);
    bad=request;
    bad.held_private_bytes=UINT64_MAX;
    invalid(bad);
    bad=chat;
    bad.output_limit=257;
    invalid(bad);
    bad=chat;
    bad.prompt_tokens=2049;
    invalid(bad);
    std::cout<<n<<' '<<edited<<' '<<fit<<' '<<hit<<' '<<restored.candidate_bytes<<' '
             <<restored.required_bytes<<' '<<first.required_bytes<<' '<<second.required_bytes<<' '
             <<nextTicket.required_bytes<<' '<<nextAgent.required_bytes<<' '<<noHit<<' '<<minRows
             <<' '<<wrongCap<<'\n';
}
}

int main() {
    for (auto n : {8192u,32704u})
        for (bool edit : {false,true})
            for (bool fit : {false,true}) scenario(n,edit,fit);
}
