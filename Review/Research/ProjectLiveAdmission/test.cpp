#include "LiveAdmission.h"
#include <cstdlib>
#include <iostream>
#include <vector>

extern "C" bool osc_project_budget_k32(const OscProjectBudgetInput*, OscProjectBudget*);
using namespace osc::research::live;
namespace {
constexpr uint64_t MiB=1ULL<<20, G=46080, K=48640, limit=2560*MiB;
constexpr uint64_t rest=(8192+128+32+384+128)*MiB;
constexpr uint32_t N=32704, hit=30660;
unsigned count=0;
#define CHECK(expr) do { ++count; if (!(expr)) { std::cerr<<"failure on line "<<__LINE__<<'\n'; std::abort(); } } while (false)

OscLiveBinding& slot(OscLiveHeld& h,unsigned i) { return i==0?h.a:i==1?h.b:h.chat; }
enum Fault { Normal, Miss, MissingBounds, Stale, Foreign, WrongPrompt, Drift, Failure, NewEpoch,
             WrongFlight, Scratch, Unowned, Overflow, ChangedDevice };
struct Owner final : Authority {
    Snapshot s{};
    OscLiveHeld held{};
    OscMetricBounds b{};
    std::vector<OscMetricCharge> charges;
    std::array<uint32_t,N> prompt{};
    uint64_t next=100,request=100,now=50,revision=100;
    bool inactive=false,childCancelled=false,permission=true,stuck=false,coldHeld=true;
    Fault fault=Normal;
    Ack overrideAck{};
    unsigned debits=0,acknowledgements=0,observations=0;

    explicit Owner(uint64_t row=K,uint64_t kv=limit,uint64_t total=12ULL<<30) {
        const bool k=row==K;
        const unsigned meta=k?8:4;
        s.current={1,2,3,4,5,6,7,8,k?narrow:original,k?sharedKeys:combined};
        s.layout={16384,40,8,128,4,k?32u:64u,64,uint32_t(row),{64,meta,meta,64,4,4}};
        s.ceilingKV=kv; s.ceilingTotal=total; s.ledger=7; s.nowNs=now;
        s.serial=true; s.owners={21,22,23};
        prompt[0]=1337;
    }
    bool holdsReader(const Snapshot&) noexcept override { return coldHeld; }
    OscLiveRequest incoming(unsigned i,bool shared=true,bool big=false) {
        OscLiveRequest n{};
        n.held=held;
        n.slot=i;
        auto& a=n.input;
        a.ceiling_bytes=s.ceilingKV;
        a.chat_reserve_bytes=2560ULL*s.layout.bytesPerRow;
        a.held_prefix_bytes=held.prefix.bytes;
        a.held_private_bytes=held.a.bytes+held.b.bytes+held.chat.bytes;
        a.in_flight_bytes=s.paused?s.paused->extraBytes:0;
        a.page_bytes=16384;
        a.prompt_tokens=i==2?(big?2048:160):N;
        a.output_limit=big?256:64;
        a.shared_rows=i!=2 && shared?hit:0;
        a.candidate_rows=a.shared_rows && !s.mapping?hit:0;
        a.work=i==2?OSC_KV_CHAT:a.candidate_rows?OSC_KV_CREATE:OSC_KV_RUN;
        (s.layout.bytesPerRow==K?osc_project_budget_k32:osc_project_budget)(&a,&n.budget);
        return n;
    }
    bool observe(const OscLiveRequest& n,const uint32_t *ids,bool consuming,Evidence& v) noexcept override {
        ++observations;
        if (ids[0]!=1337 || (consuming && fault==Miss)) return false;
        v.state=s;
        auto& x=v.state;
        x.nowNs=now;
        if (consuming && fault==NewEpoch) x.ledger+=2;
        if (consuming && fault==ChangedDevice) x.current.device++;
        const auto& q=n.input;
        const uint32_t slot=n.slot;
        const Job j{x.current,x.ledger,request,70+slot,x.owners[slot],ids[0],slot,
                    q.prompt_tokens,q.output_limit,q.work,q.shared_rows?revision:0,q.shared_rows};
        v.call={j,{j,40,90,true}};
        v.assets={next,next+1u*(q.candidate_rows!=0),next+2};
        if (!q.candidate_rows) v.assets.prefix=0;
        if (consuming && fault==Stale) v.call.grant.expiresNs=now;
        if (consuming && fault==Foreign) v.call.job.owner++;
        if (consuming && fault==WrongPrompt) {
            v.call.grant.approved.prompt++;
            v.call.job.prompt++;
        }
        if (consuming && fault==Unowned) v.assets.tail++;
        if (fault==MissingBounds) return true;
        charges={{11,8192*MiB,OSC_METRIC_MODEL},{12,128*MiB,OSC_METRIC_FIXED},{13,32*MiB,OSC_METRIC_OTHER}};
        if (consuming && fault==Drift) charges[0].id++;
        if (fault==Overflow) charges[0].bytes=UINT64_MAX;
        if (x.paused) {
            charges.push_back({14,384*MiB,OSC_METRIC_PAUSED});
            if (fault==Scratch) charges.back().bytes=1;
            charges.push_back({15,128*MiB,OSC_METRIC_ROUTE});
            if (fault==WrongFlight) x.paused->reservation++;
            charges.push_back({x.paused->reservation,x.paused->extraBytes,OSC_METRIC_FLIGHT});
        } else {
            charges.push_back({14,384*MiB,OSC_METRIC_ROUTE});
            if (slot!=2) charges.push_back({15,128*MiB,OSC_METRIC_FOREGROUND});
        }
        if (held.prefix.id) charges.push_back({held.prefix.id,held.prefix.bytes,OSC_METRIC_PREFIX});
        for (const auto& h:{held.a,held.b,held.chat})
            if (h.id) charges.push_back({h.id,h.bytes,OSC_METRIC_PRIVATE});
        uint32_t empty=OSC_METRIC_ALL;
        for (auto& c:charges) empty&=~c.kind;
        b={{x.current.device,x.current.reader,x.current.profile,x.current.lease,x.current.generation,
            x.ledger,j.request,j.route},42,92,x.ceilingTotal,n.input,charges.data(),charges.size(),empty};
        v.call.bounds=&b;
        v.call.reservedFor=j;
        return true;
    }
    bool acquire(const Claim& c,const Evidence&,const Result& r) noexcept override {
        CHECK(r.status==Status::WithinBounds && c.total==r.requiredTotal);
        // The implementation may not consult borrowed charge storage again.
        b={};
        std::vector<OscMetricCharge>().swap(charges);
        if (fault==Failure) return false;
        ++debits;
        next+=10;
        return true;
    }
    uint64_t current(const Claim& c) noexcept override {
        return inactive || (childCancelled && c.grant.approved.slot==2)?0:now;
    }
    bool mayDetach(const Identity&,const OscLiveHeld&,uint32_t) noexcept override { return permission; }
    Ack settle(const Identity& i,const Settlement& r) noexcept override {
        ++acknowledgements;
        if (stuck) return {};
        if (overrideAck.serial) return overrideAck;
        s.ledger=r.ledger+1;
        return {i.reader,i.generation,r.serial,s.ledger,r.pendingBytes};
    }
    OscLiveHeld proposed(const OscLiveTicket& t,const OscLiveRequest& n,unsigned generated) {
        auto after=held;
        if (t.prefix) after.prefix={t.prefix,n.budget.candidate_bytes,hit,30720,0};
        slot(after,n.slot)={t.tail,n.budget.tail_bytes,n.input.prompt_tokens+generated-1-n.input.shared_rows,
                            uint32_t(n.budget.tail_bytes/s.layout.bytesPerRow),n.input.shared_rows};
        return after;
    }
    void update() {
        s.mapping.reset();
        if (held.prefix.id) s.mapping=Public{s.current,held.prefix.id,revision,held.prefix.bytes,hit,30720,true};
        for (unsigned i=0;i<3;++i) {
            const auto h=slot(held,i); s.slots[i].reset();
            if (!h.id) continue;
            const bool big=i==2 && h.capacity>512;
            const uint32_t tokens=i==2?(big?2048:160):N;
            s.slots[i]=Private{s.current,h.id,s.owners[i],h.bytes,h.shared?revision:0,tokens,big?256u:64u,
                               h.active+h.shared-tokens+1,h.shared,h.capacity};
        }
    }
};

struct Reader {
    Owner owner;
    OscLiveGate gate;
    explicit Reader(uint64_t width=K,uint64_t kv=limit,uint64_t ceiling=12ULL<<30)
        :owner(width,kv,ceiling),gate(owner,owner.s) {
        CHECK(!osc_live_bind(&gate,width==K?G:K,kv,16384));
        CHECK(osc_live_bind(&gate,width,kv,16384));
        CHECK(!osc_live_bind(&gate,width,kv,16384));
    }
    int begin(const OscLiveRequest& n,OscLiveTicket& t,bool fresh=true) {
        if (fresh) ++owner.request;
        return osc_live_begin(&gate,&n,owner.prompt.data(),n.input.prompt_tokens,&t);
    }
    void publish(OscLiveTicket t,const OscLiveRequest& n,unsigned generated) {
        auto next=owner.proposed(t,n,generated);
        CHECK(osc_live_publish(&gate,t,&next));
        owner.held=next;
        owner.update();
        CHECK(!osc_live_publish(&gate,t,&next) && !osc_live_abort(&gate,t));
    }
    void pause() {
        auto& a=gate.pending().outer;
        owner.s.paused=Paused{a.grant.approved,a.grant,a.assets.flight,a.kv};
    }
    void seed(bool maxChat=false) {
        OscLiveTicket a{},chat{},nil{};
        auto n=owner.incoming(0);
        CHECK(begin(n,a)==OSC_LIVE_BEGIN);
        CHECK(n.budget.required_bytes==uint64_t(35840)*owner.s.layout.bytesPerRow);
        pause();
        auto q=owner.incoming(2,false,maxChat);
        CHECK(begin(q,chat)==OSC_LIVE_BEGIN);
        CHECK(q.budget.required_bytes==q.budget.peak_bytes);
        CHECK(!osc_live_current(&gate,a) && !osc_live_abort(&gate,a));
        CHECK(begin(q,nil)==OSC_LIVE_DENY && !gate.settle());
        publish(chat,q,7);
        CHECK(begin(owner.incoming(2),nil)==OSC_LIVE_DENY);
        owner.s.paused.reset();
        CHECK(osc_live_current(&gate,a));
        publish(a,n,28);
        CHECK(gate.pending().pendingBytes==0);
    }
};

void lifecycle(uint64_t row) {
    Reader r(row);
    auto& o=r.owner;
    auto& g=r.gate;
    r.seed();
    auto n=o.incoming(1);
    CHECK(n.budget.required_bytes==38912*row);
    OscLiveTicket b{},retry{},next{};
    CHECK(r.begin(n,b)==OSC_LIVE_BEGIN);
    CHECK(osc_live_abort(&g,b) && g.pending().pendingBytes==2560*row && !o.held.b.id);
    CHECK(g.pending().after.chat.id==o.held.chat.id && g.pending().after.a.id==o.held.a.id);
    o.stuck=true;
    CHECK(r.begin(n,retry)==OSC_LIVE_DEFER && !retry.serial);
    o.stuck=false;
    CHECK(r.begin(n,retry)==OSC_LIVE_BEGIN && retry.serial!=b.serial);
    CHECK(!osc_live_abort(&g,b));
    r.publish(retry,n,28);
    const auto old=o.held;
    auto a=o.incoming(0);
    CHECK(a.budget.required_bytes==41472*row);
    CHECK(r.begin(a,next)==OSC_LIVE_BEGIN);
    r.publish(next,a,28);
    CHECK(g.pending().pendingBytes==2560*row && o.held.a.id!=old.a.id);
    CHECK(!osc_live_detach(&g,&old,11));
    CHECK(!osc_live_detach(&g,&o.held,8)); // cannot drop a referenced mapping
    o.permission=false;
    CHECK(!osc_live_detach(&g,&o.held,11));
    o.permission=true;
    const auto oldAck=Ack{2,5,g.pending().serial,g.pending().ledger+1,g.pending().pendingBytes};
    CHECK(osc_live_detach(&g,&o.held,11));
    CHECK(g.pending().pendingBytes==(30720+3*2560)*row); // includes displaced A
    o.held=g.pending().after; o.update();
    CHECK(o.held.chat.id && !o.held.prefix.id && !o.held.a.id && !o.held.b.id);
    const auto q=o.incoming(0);
    o.overrideAck=oldAck;
    CHECK(r.begin(q,next)==OSC_LIVE_DEFER);
    const auto& p=g.pending();
    o.overrideAck={2,5,p.serial,p.ledger+1,p.pendingBytes-1};
    CHECK(!g.settle());
    o.overrideAck={};
    const auto stale=o.s.ledger;
    CHECK(g.settle());
    auto calls=o.acknowledgements;
    CHECK(g.settle() && o.acknowledgements==calls);
    o.s.ledger=stale;
    CHECK(r.begin(q,next)==OSC_LIVE_DENY);
    o.s.ledger=stale+1;
    o.revision++;
    CHECK(r.begin(q,next)==OSC_LIVE_BEGIN);
    CHECK(q.budget.held_bytes==512*row);
    r.publish(next,q,28);
    CHECK(g.settle());
    osc_live_revoke(&g);
    CHECK(g.pending().pendingBytes==33792*row && !g.pending().after.chat.id);
    o.stuck=true;
    CHECK(!g.settle());
    o.stuck=false;
    CHECK(g.settle() && r.begin(q,next)==OSC_LIVE_DENY);
}

void negative() {
    Owner unavailable;
    unavailable.coldHeld=false;
    OscLiveGate refused(unavailable,unavailable.s);
    CHECK(!osc_live_bind(&refused,K,limit,16384));
    Reader r;
    auto& o=r.owner;
    OscLiveTicket t{};
    auto q=o.incoming(0);
    for (auto f:{Miss,MissingBounds,Stale,Foreign,WrongPrompt,Drift,Failure,Unowned,Overflow,ChangedDevice}) {
        o.fault=f;
        CHECK(r.begin(q,t)!=OSC_LIVE_BEGIN && !t.serial && !o.debits);
        o.fault=Normal;
        if (f!=MissingBounds && f!=Overflow) CHECK(r.begin(q,t,false)==OSC_LIVE_DENY);
    }
    auto broken=q; broken.budget.chunk_bytes++;
    CHECK(r.begin(broken,t)==OSC_LIVE_DENY);
    CHECK(osc_live_begin(&r.gate,&q,nullptr,N,&t)==OSC_LIVE_DENY);
    CHECK(osc_live_begin(&r.gate,&q,o.prompt.data(),N-1,&t)==OSC_LIVE_DENY);
    CHECK(r.begin(q,t)==OSC_LIVE_BEGIN);
    auto stolen=t;
    stolen.reader++;
    CHECK(!osc_live_current(&r.gate,stolen) && !osc_live_abort(&r.gate,stolen));
    stolen=t;
    stolen.scope++;
    CHECK(!osc_live_abort(&r.gate,stolen));
    stolen=t;
    stolen.generation++;
    CHECK(!osc_live_abort(&r.gate,stolen) && osc_live_current(&r.gate,t));
    auto bad=o.proposed(t,q,28);
    bad.a.bytes-=K;
    CHECK(!osc_live_publish(&r.gate,t,&bad));
    bad.a.bytes+=K;
    CHECK(!osc_live_publish(&r.gate,t,&bad) && osc_live_abort(&r.gate,t));
    CHECK(r.begin(q,t)==OSC_LIVE_BEGIN);
    o.now=90;
    CHECK(!osc_live_current(&r.gate,t));
    o.now=60;
    CHECK(!osc_live_current(&r.gate,t) && osc_live_abort(&r.gate,t));
    CHECK(r.begin(q,t)==OSC_LIVE_DENY);
    Reader closed;
    CHECK(closed.begin(q,t)==OSC_LIVE_BEGIN);
    osc_live_revoke(&closed.gate);
    CHECK(!osc_live_current(&closed.gate,t) && osc_live_abort(&closed.gate,t));
    CHECK(closed.begin(q,t)==OSC_LIVE_DENY);
}

void interrupted() {
    Reader r;
    OscLiveTicket a{},chat{};
    auto& o=r.owner;
    auto& g=r.gate;
    CHECK(r.begin(o.incoming(0),a)==OSC_LIVE_BEGIN);
    r.pause();
    for (auto f:{WrongFlight,Scratch}) {
        o.fault=f;
        CHECK(r.begin(o.incoming(2),chat)==OSC_LIVE_DENY);
    }
    o.fault=Normal;
    CHECK(r.begin(o.incoming(2),chat)==OSC_LIVE_BEGIN);
    o.childCancelled=true;
    CHECK(!osc_live_current(&g,chat) && osc_live_abort(&g,chat));
    o.childCancelled=false;
    o.s.paused.reset();
    CHECK(osc_live_current(&g,a));
    r.publish(a,o.incoming(0),28);
    CHECK(g.pending().pendingBytes==512*K && !o.held.chat.id);
    Reader z;
    auto q=z.owner.incoming(0);
    CHECK(z.begin(q,a)==OSC_LIVE_BEGIN);
    z.pause();
    z.owner.fault=NewEpoch;
    CHECK(z.begin(z.owner.incoming(2),chat)==OSC_LIVE_DENY);
    CHECK(z.gate.pending().ledger==9 && !osc_live_current(&z.gate,a));
    CHECK(osc_live_abort(&z.gate,a));
    const auto& p=z.gate.pending();
    z.owner.overrideAck={2,5,p.serial,8,p.pendingBytes};
    CHECK(!z.gate.settle()); // generation 8 is newer than A's 7 but older than 9
    z.owner.overrideAck={};
    CHECK(z.gate.settle());
    z.owner.s.paused.reset();
    z.owner.s.ledger=8;
    CHECK(z.begin(q,a)==OSC_LIVE_DENY);
}

void boundaries() {
    Reader safe(K,38912*K,rest+38912*K);
    safe.seed();
    auto b=safe.owner.incoming(1);
    OscLiveTicket t{};
    CHECK(safe.begin(b,t)==OSC_LIVE_BEGIN);
    CHECK(osc_live_abort(&safe.gate,t));
    Reader low(K,38912*K-1);
    low.seed();
    CHECK(low.begin(low.owner.incoming(1),t)==OSC_LIVE_DEFER);
    Reader whole(K,limit,rest+38912*K-1);
    whole.seed();
    CHECK(whole.begin(whole.owner.incoming(1),t)==OSC_LIVE_DEFER);
    Reader bug(K,1800*MiB);
    bug.seed();
    auto q=bug.owner.incoming(1);
    auto naive=q.input; naive.chat_reserve_bytes=2560*G;
    OscProjectBudget wrong{};
    CHECK(osc_project_budget(&naive,&wrong) && wrong.required_bytes<1800*MiB);
    CHECK(q.budget.required_bytes==1805*MiB && bug.begin(q,t)==OSC_LIVE_DEFER);
    q.budget=wrong;
    CHECK(bug.begin(q,t)==OSC_LIVE_DENY);
    auto rev=bug.owner.revision++;
    bug.owner.update();
    CHECK(bug.begin(bug.owner.incoming(1),t)==OSC_LIVE_DENY);
    bug.owner.revision=rev;
    Reader max;
    max.seed(true);
    CHECK(max.owner.held.chat.capacity==2560);
    auto order=max.owner.incoming(2,false,true);
    CHECK(max.begin(order,t)==OSC_LIVE_BEGIN);
    max.publish(t,order,256);
    CHECK(max.gate.pending().pendingBytes==2560*K);
}
} // namespace

#if defined(OSC_LIVE_SWIFT_TEST)
#include "BridgeTest.h"

// CPU fixture only. Never link this file into a reader.
static Reader *sample=nullptr;
extern "C" OscLiveGate* osc_test_two_agents(uint64_t row, uint64_t cap, OscLiveRequest *second) {
    CHECK(!sample && second && (row==G || row==K));
    sample=new Reader(row,cap);
    sample->seed();
    CHECK(sample->gate.settle());
    ++sample->owner.request;
    *second=sample->owner.incoming(1);
    return &sample->gate;
}
extern "C" bool osc_test_finish(OscLiveGate *g, unsigned expectedDebits) {
    CHECK(sample && g==&sample->gate);
    const bool ok=sample->owner.debits==expectedDebits && g->settle() && g->settle();
    delete sample;
    sample=nullptr;
    return ok;
}
extern "C" void osc_test_cpp_checks() {
#else
int main() {
#endif
    lifecycle(G);
    lifecycle(K);
    negative();
    interrupted();
    boundaries();
    std::cout<<"passed "<<count<<" host boundary checks\n";
}
