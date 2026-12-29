#include "WidthAdmission.h"
#include <cstdlib>
#include <iostream>

using namespace osc::research::width;
namespace {
constexpr uint64_t MiB=1<<20;
constexpr uint64_t G=46080, K=48640;
constexpr uint64_t fixed=512*MiB, model=8192*MiB, scratch=256*MiB, foreground=128*MiB;
constexpr uint64_t other=model+fixed+scratch+foreground;
constexpr uint32_t N=32704, hit=30660;
unsigned checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { std::cerr<<"failed line "<<__LINE__<<'\n'; std::exit(1); } } while(false)

Snapshot snapshot(bool k=true,bool reverse=false) {
    Snapshot s;
    s.current={100,k?202u:201u,k?302u:301u,k?402u:401u,5,6,7,k?802u:801u,
               k?narrow:original,k?(reverse?receiver:sharedKeys):combined};
    const unsigned stride=k?8:4;
    s.layout={16384,40,8,128,4,k?32u:64u,64,unsigned(k?K:G),{64,stride,stride,64,4,4}};
    s.ledger=9; s.nowNs=50;
    s.ceilingKV=2560*MiB;
    s.ceilingTotal=12288*MiB;
    s.serial=true;
    s.owners={41,42,43};
    return s;
}

Call task(const Snapshot& s,uint32_t slot,bool share,bool maximum=false) {
    const bool chat=slot==2;
    const auto work=chat?OSC_KV_CHAT:share && !s.mapping?OSC_KV_CREATE:OSC_KV_RUN;
    Job j{s.current,s.ledger,1000+slot+s.ledger*10,s.current.profile+100,s.owners[slot],200+slot,
          slot,chat?(maximum?2048u:160u):N,maximum?256u:64u,work,share?77u:0u,share?hit:0u};
    return {j,{j,40,60,true}};
}

void publish(Snapshot& s,const Job& j,const Result& r,uint32_t emitted=64) {
    CHECK(r.status==Status::Unknown || r.status==Status::WithinBounds);
    if (j.work==OSC_KV_CREATE) {
        s.mapping=Public{s.current,100,j.publicRevision,
                         r.kv.candidate_bytes,hit,30720,true};
    }
    s.slots[j.slot]=Private{s.current,10000+s.ledger*10+j.slot,j.owner,r.kv.tail_bytes,
                           j.publicRevision,j.tokens,j.limit,emitted,j.sharedRows,
                           uint32_t(r.kv.tail_bytes/r.rowBytes)};
    ++s.ledger;
}

// Fabricated reservations. No model, allocator or device is consulted.
struct Proof {
    OscMetricCharge charges[12]{};
    OscMetricBounds b{};
    Proof(const Snapshot& s,Call& c) {
        const auto& i=s.current;
        const auto raw=inspect(s,c);
        CHECK(raw.status==Status::Unknown || raw.status==Status::KVShort);
        b.key={i.device,i.reader,i.profile,i.lease,i.generation,s.ledger,c.job.request,c.job.route};
        b.input=raw.input;
        b.issuedNs=40; b.expiresNs=60; b.ceiling=s.ceilingTotal;
        b.charges=charges;
        b.verifiedZero=OSC_METRIC_ALL;
        auto add=[&](uint64_t id,uint64_t bytes,uint32_t kind) {
            charges[b.count++]={id,bytes,kind};
            b.verifiedZero&=~kind;
        };
        add(1,model,OSC_METRIC_MODEL);
        add(2,fixed,OSC_METRIC_FIXED);
        add(3,scratch,OSC_METRIC_ROUTE);
        if (c.job.work!=OSC_KV_CHAT) add(4,foreground,OSC_METRIC_FOREGROUND);
        if (s.mapping) add(s.mapping->backing,s.mapping->bytes,OSC_METRIC_PREFIX);
        for (const auto& h : s.slots) if (h) add(h->backing,h->bytes,OSC_METRIC_PRIVATE);
        if (s.paused) {
            add(s.paused->reservation,s.paused->extraBytes,OSC_METRIC_FLIGHT);
            add(5,32*MiB,OSC_METRIC_PAUSED);
        }
        c.bounds=&b;
        c.reservedFor=c.job;
    }
    Proof(const Proof&)=delete;
};

Result full(const Snapshot& s,Call c) {
    Proof proof(s,c);
    return inspect(s,c);
}

void sample(unsigned idx,unsigned order,unsigned slot,const Result& r) {
    const auto& k=r.kv;
    std::cout<<"row "<<idx<<' '<<order<<' '<<slot<<' '<<k.held_bytes<<' '<<k.candidate_bytes<<' '
             <<k.chunk_bytes<<' '<<k.tail_bytes<<' '<<k.extra_bytes<<' '<<k.peak_bytes<<' '
             <<k.required_bytes<<' '<<r.input.in_flight_bytes<<' '<<r.input.chat_reserve_bytes<<' '
             <<r.input.shared_rows<<'\n';
}

void run(unsigned idx,bool share,bool priority,int alone,bool contract,bool natural,bool reverse=false) {
    Snapshot s=snapshot(true,reverse);
    // Deliberately synthetic short outputs for active-length checks.
    const unsigned emitted[3]={natural?17u:64u,natural?31u:64u,natural?7u:64u};
    const unsigned first=alone>=0?unsigned(alone):unsigned(reverse), second=1-first;
    unsigned t=0;
    auto a=task(s,first,share);
    auto base=full(s,a);
    sample(idx,t++,first,base);
    if (priority) {
        s.paused=Paused{a.job,a.grant,200,base.kv.extra_bytes};
        const auto chat=task(s,2,false);
        const auto child=full(s,chat);
        CHECK(child.kv.peak_bytes==child.kv.required_bytes);
        CHECK(child.requiredTotal==child.kv.required_bytes+model+fixed+scratch+32*MiB);
        sample(idx,t++,2,child);
        s.paused.reset();
        publish(s,chat.job,child,emitted[2]);
    }
    // Simulated completion of the already admitted parent, no new decision.
    publish(s,a.job,base,emitted[first]);
    if (alone<0) {
        auto b=task(s,second,share);
        auto next=full(s,b);
        sample(idx,t++,second,next);
        if (!share) {
            CHECK(next.status==Status::KVShort && s.slots[first]);
            s.slots[first].reset(); // explicit owner release after a refusal
            ++s.ledger;
            CHECK(inspect(s,b).status==Status::Invalid);
            b=task(s,second,false);
            next=full(s,b);
            sample(idx,t++,second,next);
        }
        if (contract) {
            CHECK(!s.slots[second]); // no publication of a cancelled attempt
            ++s.ledger;
            CHECK(inspect(s,b).status==Status::Invalid);
            b=task(s,second,true);
            next=full(s,b);
            sample(idx,t++,second,next);
        }
        publish(s,b.job,next,emitted[second]);
        if (!priority) {
            auto chat=task(s,2,false);
            auto ticket=full(s,chat);
            sample(idx,t++,2,ticket);
            publish(s,chat.job,ticket,emitted[2]);
        }
    }
    const auto held=inspect(s,task(s,2,false));
    CHECK(held.status==Status::Unknown);
    std::cout<<"held "<<idx<<' '<<held.storedHeldRows<<' '<<held.activeHeldRows<<'\n';
}

Snapshot ready(bool k) {
    auto s=snapshot(k);
    for (unsigned slot : {0u,2u}) {
        const auto j=task(s,slot,slot==0);
        publish(s,j.job,inspect(s,j),slot==0?28:7);
    }
    return s;
}

void edges(bool k) {
    auto s=ready(k);
    const auto row=k?K:G;
    const auto q=task(s,1,true);
    const auto r=inspect(s,q);
    CHECK(r.status==Status::Unknown && r.rowBytes==row && !r.requiredTotal);
    CHECK(r.storedHeldRows==33792 && r.activeHeldRows==N+27+166);
    CHECK(r.kv.required_bytes==38912*row && r.kv.peak_bytes==36352*row);
    CHECK(r.kv.tail_bytes==2560*row && r.input.chat_reserve_bytes==2560*row);
    for (int change : {-1,0,1}) {
        s.ceilingKV=r.kv.required_bytes+change;
        auto x=full(s,q);
        CHECK(x.proof==OSC_METRIC_CONFIRMED && x.requiredTotal==r.kv.required_bytes+other);
        CHECK(x.status==(change<0?Status::KVShort:Status::WithinBounds));
        s.ceilingKV=r.kv.required_bytes;
        s.ceilingTotal=r.kv.required_bytes+other+change;
        auto y=full(s,q);
        CHECK(y.status==(change<0?Status::TotalShort:Status::WithinBounds));
        s.ceilingTotal=12288*MiB;
    }

    // Full ledger held, including old chat and both slots during replacement.
    s.ceilingKV=2560*MiB;
    publish(s,q.job,r,28);
    auto replace=task(s,0,true);
    auto x=full(s,replace);
    CHECK(x.storedHeldRows==36352 && x.kv.required_bytes==41472*row);
    CHECK(x.replacingBytes==2560*row && x.activeHeldRows==2*(N+27)-hit+166);
    s.ceilingKV=x.kv.required_bytes-1;
    CHECK(full(s,replace).status==Status::KVShort);
    s.ceilingKV=x.kv.required_bytes;
    s.paused=Paused{replace.job,replace.grant,200,x.kv.extra_bytes};
    const auto maxChat=task(s,2,false,true);
    auto child=full(s,maxChat);
    CHECK(child.status==Status::WithinBounds && child.kv.required_bytes==x.kv.required_bytes);
    CHECK(child.replacingBytes==512*row && child.kv.required_bytes==child.kv.peak_bytes);
    CHECK(child.input.in_flight_bytes==x.kv.extra_bytes);
    CHECK(inspect(s,replace).status==Status::Invalid);
    --s.paused->extraBytes;
    CHECK(inspect(s,maxChat).status==Status::Invalid);
    ++s.paused->extraBytes;
    ++s.paused->current.request;
    CHECK(inspect(s,maxChat).status==Status::Invalid);
    --s.paused->current.request;
    s.paused->parent.authorized=false;
    CHECK(inspect(s,maxChat).status==Status::Invalid);

    auto reset=ready(k);
    auto job=task(reset,1,true);
    Proof p(reset,job);
    CHECK(inspect(reset,job).status==Status::WithinBounds);
    ++job.reservedFor->prompt;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --job.reservedFor->prompt;
    ++job.reservedFor->id.binary;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --job.reservedFor->id.binary;
    ++p.b.key.generation;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --p.b.key.generation;
    ++p.b.input.held_private_bytes;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --p.b.input.held_private_bytes;
    ++p.b.input.chat_reserve_bytes;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --p.b.input.chat_reserve_bytes;
    ++p.b.key.route;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --p.b.key.route;
    p.b.expiresNs=reset.nowNs;
    CHECK(inspect(reset,job).status==Status::Invalid);
    p.b.expiresNs=60;
    p.charges[2].id=p.charges[0].id;
    CHECK(inspect(reset,job).status==Status::Invalid);
    p.charges[2].id=3;
    ++p.charges[4].id;
    CHECK(inspect(reset,job).status==Status::Invalid);
    --p.charges[4].id;
    p.charges[0].bytes=UINT64_MAX;
    CHECK(inspect(reset,job).status==Status::Invalid);
    p.charges[0].bytes=UINT64_MAX-fixed-scratch-foreground-38912*row+1;
    CHECK(inspect(reset,job).status==Status::Invalid);
}

void bad() {
    const auto orig=ready(true);
    const auto newJob=task(orig,1,true);
#define NO(expr) {auto s=orig; auto c=newJob; expr; CHECK(inspect(s,c).status==Status::Invalid);}
    NO(s.current.execution=original)
    NO(s.current.scope++)
    NO(s.layout.bytesPerRow=G)
    NO(s.layout.plane[2]=4)
    NO(std::swap(s.layout.plane[2],s.layout.plane[4]))
    NO(s.layout.keyGroup=64)
    NO(s.layout.page=4096)
    NO(s.serial=false)
    NO(s.nowNs=60)
    NO(s.ledger++)
    NO(s.mapping->id.source=receiver)
    NO(s.mapping->id.generation++)
    NO(s.mapping->id.binary++)
    NO(s.mapping->sealed=false)
    NO(s.mapping->revision++)
    NO(s.mapping->active=30720)
    NO(s.mapping->capacity=30660)
    NO(s.mapping->bytes=30720*G)
    NO(s.slots[0]->owner++)
    NO(s.slots[2]->sharedRows=hit)
    NO(s.slots[2]->id.lease++)
    NO(s.slots[2]->backing=s.mapping->backing)
    NO(s.slots[0]->emitted=65)
    NO(s.slots[0]->capacity=2304)
    NO(s.slots[0]->bytes=UINT64_MAX)
    NO(c.grant.authorized=false)
    NO(c.job.prompt++)
    NO(c.job.owner=c.grant.approved.owner=s.owners[0])
    NO(c.job.slot=2)
    NO(c.job.sharedRows=c.grant.approved.sharedRows=16352)
    NO(c.job.tokens=c.grant.approved.tokens=32768)
    NO(c.job.work=c.grant.approved.work=OSC_KV_RESTORE)
    NO(s.ceilingKV+=1)
    NO(s.current.execution=c.job.id.execution=c.grant.approved.id.execution=original)
    NO(s.layout.plane[4]=8)
    NO(s.mapping->id.checkpoint++)
    NO(s.slots[2]->id.execution=original)
    NO(s.slots[0]->publicRevision=0)
#undef NO
}

void contrast() {
    auto s=ready(true);
    s.ceilingKV=1800*MiB;
    auto r=full(s,task(s,1,true));
    auto q=r.input;
    OscProjectBudget naive{};
    CHECK(r.status==Status::KVShort && r.kv.required_bytes==1805*MiB);
    CHECK(osc_project_budget(&q,&naive) && naive.required_bytes==179875*MiB/100);
    q.chat_reserve_bytes=2560*G;
    CHECK(osc_project_budget(&q,&naive) && naive.required_bytes==17925*MiB/10);
    std::cout<<"contrast "<<q.held_prefix_bytes+q.held_private_bytes<<' '
             <<naive.required_bytes<<' '<<r.kv.required_bytes<<'\n';

    for (uint64_t cap : {35328*G-1,35328*G,35328*K-1,35328*K}) {
        auto a=snapshot(false),b=snapshot(true);
        a.ceilingKV=b.ceilingKV=cap;
        auto x=task(a,0,false), y=task(b,0,false);
        Proof p(a,x), q2(b,y);
        auto result=compareFresh(a,x,b,y);
        CHECK(result.comparable);
        CHECK(result.fallback.status==(cap<35328*G?Status::KVShort:Status::WithinBounds));
        CHECK(result.candidate.status==(cap<35328*K?Status::KVShort:Status::WithinBounds));
        std::cout<<"fresh "<<cap<<' '<<result.fallback.kv.required_bytes<<' '
                 <<result.candidate.kv.required_bytes<<'\n';
        ++q2.charges[0].id;
        CHECK(!compareFresh(a,x,b,y).comparable);
        --q2.charges[0].id;
        ++y.grant.approved.id.generation;
        CHECK(!compareFresh(a,x,b,y).comparable);
        --y.grant.approved.id.generation;
        ++b.nowNs;
        CHECK(!compareFresh(a,x,b,y).comparable);
        --b.nowNs;
        ++y.job.prompt;
        ++y.grant.approved.prompt;
        ++y.reservedFor->prompt;
        CHECK(!compareFresh(a,x,b,y).comparable);
        --y.job.prompt;
        --y.grant.approved.prompt;
        --y.reservedFor->prompt;
        x.grant.authorized=false;
        auto denied=compareFresh(a,x,b,y);
        CHECK(!denied.comparable && denied.fallback.status==Status::Invalid);
    }
    auto a=ready(false),b=ready(true);
    auto x=task(a,1,true), y=task(b,1,true);
    Proof p(a,x),z(b,y);
    CHECK(!compareFresh(a,x,b,y).comparable);
}
} // namespace

int main() {
    edges(false);
    edges(true);
    bad();
    contrast();
    // Generated from the fixed synthetic command list. All expected byte
    // counts are computed independently in the Python ledger.
#include "Cases.inc"
    std::cout<<"checks "<<checks<<'\n';
}
