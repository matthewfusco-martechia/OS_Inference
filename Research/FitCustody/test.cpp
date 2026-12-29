// CPU-only. The operator builds this separately, never in a model binary.
#include "FitCustody.h"
#include <cassert>
#include <cstdio>
#include <type_traits>

using namespace osc::research::fit;
namespace {
constexpr U fixed=8*1024*MiB + 2*MiB + 3*MiB; // invented model, host and chat scratch
constexpr U need=cli+reserve;
constexpr U extra(Writer m) { return accounted(m)+MiB; } // synthetic, not a bound
static_assert(!Estimate::authorized && !std::is_copy_constructible_v<Custody>);
static_assert(row==48640 && delta==49807360 && need==1768161280 && cli+need==3411804160);
static_assert(accounted(Writer::Fit)==187433984 && accounted(Writer::Off)==1402368);
static_assert(accounted(Writer::Shadow)==19994624);
constexpr Opening opened{1,2,4,5,10,11,99,50};
Binding make(Writer m=Writer::Fit,unsigned question=0,U ledger=100,bool retry=false) {
    const U v=retry ? 20 : 0;
    return {{1,2+v,3+v,4+v,5+v,ledger,6+v,7},10,11,12+v,13+v,14+v,
            m,question,probe,checkpoint,profiles[static_cast<unsigned>(m)],prompts[question],33792,0};
}
Grant valid(const Binding& a) { return {a,40,300,true}; }
End complete(const Binding& a) {
    const auto& r=answers[a.question][static_cast<unsigned>(a.mode)];
    return {a,r.prefill,r.prefill,r.finalState,r.all64,a.mode==Writer::Off?0u:4480u,
        r.proposals,a.mode==Writer::Fit?r.proposals:0,r.changedPrefill,r.changedDecode,32767,64,680,63,true};
}
Retired retired(const Binding& a,U ledger) {
    return {a,ledger,cli,extra(a.mode),80,true,true,true};
}

struct Trial {
    Binding a;
    OscMetricCall call{};
    std::array<OscMetricCharge,8> records{};
    size_t count=4;
    U issued=40, grantFrom=40;
    explicit Trial(Binding b) : a(b) {
        call.key=a.key;
        call.ceiling=processExclusive-1;
        call.nowNs=60;
        auto& q=call.input;
        q.ceiling_bytes=kvMax;
        q.chat_reserve_bytes=reserve;
        q.work=OSC_KV_RUN; q.page_bytes=16384; q.prompt_tokens=32704; q.output_limit=64;
        records[0]={101,8*1024*MiB,OSC_METRIC_MODEL};
        records[1]={102,2*MiB,OSC_METRIC_FIXED};
        records[2]={103,3*MiB,OSC_METRIC_FOREGROUND};
        records[3]={a.scratch,extra(a.mode),OSC_METRIC_ROUTE};
    }
    void prior(const Binding& old) {
        records[count++]={old.allocation,cli,OSC_METRIC_PRIVATE};
        records[count++]={old.scratch,extra(old.mode),OSC_METRIC_OTHER};
        call.input.held_private_bytes=cli;
    }
    Estimate inspect(Custody& owner, bool proof=true) {
        uint32_t zero=OSC_METRIC_ALL;
        for (size_t i=0;i<count;i++) zero &= ~records[i].kind;
        call.accepted=osc_project_budget(&call.input,&call.observed);
        OscMetricBounds b{call.key,issued,200,call.ceiling,call.input,records.data(),count,zero};
        auto g=valid(a);
        g.from=grantFrom;
        return owner.observe(a,g,call,proof ? &b : nullptr);
    }
    Code inspect(bool proof=true) {
        Custody once(opened);
        return inspect(once,proof).code;
    }
};

void proofAndPrices() {
    for (unsigned i=0;i<4;i++) for (auto m:{Writer::Off,Writer::Shadow,Writer::Fit}) {
        Custody owner(opened);
        const auto a=make(m,i);
        Trial t(a);
        const auto price=fixed+extra(m)+need;
        t.call.ceiling=price;
        t.call.input.ceiling_bytes=need;
        const auto r=t.inspect(owner);
        assert(t.call.accepted && r.kv==need && r.total==price && r.code==Code::ShadowOnly);
        assert(t.inspect(owner).code==Code::Invalid);
        assert(owner.pendingKV()==cli && owner.pendingScratch()==extra(m));
        assert(!owner.reconcile(retired(a,101)));
        auto rec=complete(a);
        assert(owner.finish(a,valid(a),70,rec));
        assert(!owner.finish(a,valid(a),70,rec) && !owner.cancel(a));
        assert(owner.state()==State::Finished && owner.pendingKV()==cli);
        assert(owner.reconcile(retired(a,101)) && !owner.reconcile(retired(a,102)));
        assert(!owner.pendingKV() && !owner.pendingScratch() && owner.state()==State::Closed);
        t.call.input.ceiling_bytes=need-1;
        assert(t.inspect()==Code::KVShort && t.call.accepted); // 512-rounded planner alone misses
        t.call.input.ceiling_bytes=need;
        --t.call.ceiling;
        assert(t.inspect()==Code::TotalShort);
        assert(!authentic(a,complete(make(m==Writer::Fit ? Writer::Off : Writer::Fit,i))));
        rec.produced.grant++;
        assert(!authentic(a,rec));
        rec=complete(a); rec.all64.back()^=1;
        assert(!authentic(a,rec));
        rec=complete(a); rec.promptAfter[1]^=1;
        assert(!authentic(a,rec));
        rec=complete(a); --rec.verifiedWrites;
        assert(!authentic(a,rec));
        rec=complete(a); --rec.consumed;
        assert(!authentic(a,rec));
        rec=complete(a); ++rec.changedDecode;
        assert(!authentic(a,rec));
        rec=complete(a); ++rec.selected;
        assert(!authentic(a,rec));
        rec=complete(a); rec.drained=false;
        assert(!authentic(a,rec));
    }
    assert(answers[1][0].all64==answers[1][2].all64);
    assert(answers[1][0].prefill!=answers[1][2].prefill);
    assert(answers[0][0].prefill==answers[0][1].prefill && profiles[0]!=profiles[1]);
    const auto a=make();
    Trial t(a);
    auto q=t.call.input;
    q.work=OSC_KV_CREATE; q.shared_rows=q.candidate_rows=30660;
    OscProjectBudget k{};
    assert(osc_project_budget(&q,&k) && k.chunk_bytes==2048*row && k.candidate_bytes==30720*row);
    assert(k.tail_bytes==2560*row && k.required_bytes==(30720+2560+2560)*row);
    assert(k.required_bytes+k.chunk_bytes==(30720+2560+2560+2048)*row);
    t.call.input=q; assert(t.inspect()==Code::Invalid);
}
void misuse() {
    auto a=make();
    assert(Trial(a).inspect(false)==Code::Missing);
    Trial t(a); t.records[3].bytes=accounted(a.mode);
    assert(t.inspect()==Code::Missing);
    t.records[3].bytes=UINT64_MAX; assert(t.inspect()==Code::Invalid);
    t.records[3].bytes=UINT64_MAX-fixed-logicalTail-reserve;
    assert(t.inspect()==Code::Invalid); // logical sum fits, actual does not
    t=Trial(a); t.records[2].id=a.scratch; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.records[1].id=a.allocation; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.records[2].kind=OSC_METRIC_OTHER; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.nowNs=200; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.input.chat_reserve_bytes--; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.input.ceiling_bytes++; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.ceiling++; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.input.shared_rows=2044; assert(t.inspect()==Code::Invalid);
    t=Trial(a); t.call.key.route++; assert(t.inspect()==Code::Invalid);
    for (int i=0;i<11;i++) {
        auto bad=a;
        switch(i) {
          case 0: bad.pitch=32768; break;
          case 1: bad.usedPrefix=30660; break;
          case 2: bad.mode=Writer::Off; break;
          case 3: bad.binary[1]^=1; break;
          case 4: bad.checkpoint[0]^=1; break;
          case 5: bad.key.generation--; break;
          case 6: bad.key.lease++; break;
          case 7: bad.key.ledger--; break;
          case 8: bad.owner++; break;
          case 9: bad.question=4; break;
          default: bad.mode=static_cast<Writer>(3);
        }
        assert(Trial(bad).inspect()==Code::Invalid);
    }
    for (int i=0;i<7;i++) {
        Custody c(opened); assert(Trial(a).inspect(c).code==Code::ShadowOnly);
        auto g=valid(a); auto end=complete(a);
        if (i==0) g.valid=false;
        if (i==1) g.job.key.generation++;
        if (i==2) end.produced.mode=Writer::Off;
        if (i==5) g.from++;
        if (i==6) g.through++;
        assert(!c.finish(a,g,i==3?200:i==4?59:70,end));
        assert(c.state()==State::Cancelled && c.pendingKV()==cli);
        assert(!c.finish(a,valid(a),71,complete(a)));
    }
}
void fallback() {
    const auto a=make();
    Custody c(opened);
    assert(Trial(a).inspect(c).code==Code::ShadowOnly);
    auto f=make(Writer::Off,0,101,true);
    assert(!c.cancel(f) && c.cancel(a) && !c.cancel(a));
    assert(!c.finish(a,valid(a),62,complete(a)));
    assert(Trial(f).inspect(c).code==Code::Invalid); // hidden old owners
    f.key.ledger++;
    Trial hidden(f); hidden.prior(a);
    hidden.records[5].id=999;
    assert(hidden.inspect(c).code==Code::Invalid);
    f.key.ledger++;
    Trial both(f); both.prior(a);
    const auto overlap=both.inspect(c);
    assert(overlap.code==Code::KVShort && overlap.kv==cli+need);
    assert(overlap.total==fixed+cli+need+extra(a.mode)+extra(f.mode));
    assert(!c.reconcile(retired(a,103)));
    auto late=retired(a,104); late.viewsGone=false;
    assert(!c.reconcile(late) && !c.reconcile(retired(a,104)));
    late=retired(a,105); late.commandsDrained=false;
    assert(!c.reconcile(late));
    late=retired(a,106); late.scratchGone=false;
    assert(!c.reconcile(late));
    late=retired(a,107); late.kvBytes--;
    assert(!c.reconcile(late));
    assert(c.pendingKV()==cli && c.pendingScratch()==extra(a.mode));
    late=retired(a,108); late.job.owner++;
    assert(!c.reconcile(late));
    assert(c.reconcile(retired(a,109)) && !c.reconcile(retired(a,110)));
    assert(c.state()==State::Discarded && !c.pendingScratch() && !c.pendingKV());
    f.key.ledger=109; assert(Trial(f).inspect(c).code==Code::Invalid);
    f.key.ledger=110;
    for (int i=0;i<8;i++) {
        auto bad=f;
        switch(i) {
          case 0: bad.owner++; break;
          case 1: bad.key.generation=a.key.generation; break;
          case 2: bad.key.reader=a.key.reader; break;
          case 3: bad.grant=a.grant; break;
          case 4: bad.scratch=a.allocation; break;
          case 5: bad.key.lease=a.key.lease; break;
          case 6: bad.prompt=prompts[1]; break;
          default: bad=make(Writer::Fit,0,110,true);
        }
        assert(Trial(bad).inspect(c).code==Code::Invalid);
    }
    Trial early(f); early.call.nowNs=90;
    assert(early.inspect(c).code==Code::Invalid); // deadline does not renew a denied grant
    ++f.key.ledger;
    early=Trial(f); early.call.nowNs=90; early.grantFrom=81;
    assert(early.inspect(c).code==Code::Invalid); // independent ledger also must be new
    ++f.key.ledger;
    Trial still(f); still.call.nowNs=90; still.grantFrom=still.issued=81; still.prior(a);
    assert(still.inspect(c).code==Code::Invalid);
    f.key.ledger++;
    Trial fresh(f); fresh.call.nowNs=90; fresh.grantFrom=fresh.issued=81;
    assert(fresh.inspect(c).code==Code::ShadowOnly && !c.reconcile(retired(a,114)));
    auto g=valid(f); g.from=81;
    assert(c.finish(f,g,95,complete(f)) && !c.reconcile(retired(f,114)));
    auto done=retired(f,115); done.observedAt=100;
    assert(c.reconcile(done));
    assert(c.state()==State::Closed && Trial(make(Writer::Off,0,116,true)).inspect(c).code==Code::Invalid);
}
}
int main() {
    proofAndPrices();
    misuse();
    fallback();
    std::puts("PASS CPU-only prices, writer provenance, custody, holds and release. No dispatch.");
}
