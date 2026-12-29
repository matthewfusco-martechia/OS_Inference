#include "LiveAdmission.h"
#include <algorithm>

namespace osc::research::live {
namespace {
constexpr uint64_t cap=2560ULL<<20;
using Binding=OscLiveBinding;
using Held=OscLiveHeld;
Binding& slot(Held& h, unsigned i) { return i==0?h.a:i==1?h.b:h.chat; }
bool eq(Binding x,Binding y) {
    return x.id==y.id && x.bytes==y.bytes && x.active==y.active &&
           x.capacity==y.capacity && x.shared==y.shared;
}
bool eq(const Held& x,const Held& y) {
    return eq(x.prefix,y.prefix) && eq(x.a,y.a) && eq(x.b,y.b) && eq(x.chat,y.chat);
}
uint64_t bytes(const Held& h) {
    // Only internal, already verified rows bounded by the native ceiling.
    return h.prefix.bytes+h.a.bytes+h.b.bytes+h.chat.bytes;
}
Held inventory(const Snapshot& s) {
    Held r{};
    if (s.mapping) {
        const auto& m=*s.mapping;
        r.prefix={m.backing,m.bytes,m.active,m.capacity,0};
    }
    for (unsigned i=0;i<3;++i) if (s.slots[i]) {
        const auto& b=*s.slots[i];
        slot(r,i)={b.backing,b.bytes,b.tokens+b.emitted-b.sharedRows-1,b.capacity,b.sharedRows};
    }
    return r;
}
bool same(const Identity& x,const Identity& y) {
    return x.device==y.device && x.reader==y.reader && x.profile==y.profile && x.lease==y.lease &&
           x.generation==y.generation && x.scope==y.scope && x.checkpoint==y.checkpoint &&
           x.binary==y.binary && x.execution==y.execution && x.source==y.source;
}
bool same(const Grant& x,const Grant& y) {
    const Job& a=x.approved;
    const Job& b=y.approved;
    return same(a.id,b.id) && a.ledger==b.ledger && a.request==b.request && a.route==b.route &&
           a.prompt==b.prompt && a.owner==b.owner && a.slot==b.slot && a.tokens==b.tokens &&
           a.limit==b.limit && a.work==b.work && a.sharedRows==b.sharedRows &&
           a.publicRevision==b.publicRevision && x.authorized && y.authorized &&
           x.issuedNs==y.issuedNs && x.expiresNs==y.expiresNs;
}
bool native(const OscLiveRequest& n,const Result& r) {
    const auto& a=n.input;
    const auto& b=r.input;
    const auto& x=n.budget;
    const auto& y=r.kv;
    return a.ceiling_bytes==b.ceiling_bytes && a.chat_reserve_bytes==b.chat_reserve_bytes &&
           a.held_prefix_bytes==b.held_prefix_bytes && a.held_private_bytes==b.held_private_bytes &&
           a.in_flight_bytes==b.in_flight_bytes && a.prompt_tokens==b.prompt_tokens &&
           a.page_bytes==b.page_bytes && a.output_limit==b.output_limit && a.work==b.work &&
           a.shared_rows==b.shared_rows && a.candidate_rows==b.candidate_rows &&
           x.held_bytes==y.held_bytes && x.tail_bytes==y.tail_bytes && x.chunk_bytes==y.chunk_bytes &&
           x.candidate_bytes==y.candidate_bytes && x.extra_bytes==y.extra_bytes &&
           x.peak_bytes==y.peak_bytes && x.required_bytes==y.required_bytes;
}
bool exact(const OscMetricCharge* list,size_t size,const OscMetricBounds& fresh,bool transfer) {
    // A suspended parent's scratch stays owned. Its reserved foreground
    // scratch becomes the child's route budget, with identical ID and size.
    if (fresh.count!=size+size_t(transfer)) return false;
    for (size_t i=0;i<size;++i) {
        auto c=list[i];
        if (transfer) {
            if (c.kind==OSC_METRIC_ROUTE) c.kind=OSC_METRIC_PAUSED;
            else if (c.kind==OSC_METRIC_FOREGROUND) c.kind=OSC_METRIC_ROUTE;
        }
        if (std::none_of(fresh.charges,fresh.charges+fresh.count,[&](OscMetricCharge d) {
            return c.kind==d.kind && c.id==d.id && c.bytes==d.bytes;
        })) return false;
    }
    return true;
}
bool identifiers(Assets x,const Result& result,const OscMetricBounds& bounds,uint64_t high) {
    if (x.flight<=high || x.tail<=high || x.flight==x.tail ||
        (result.kv.candidate_bytes ? x.prefix<=high : x.prefix!=0) ||
        x.prefix==x.tail || x.prefix==x.flight) return false;
    for (size_t i=0;i<bounds.count;++i) {
        const auto id=bounds.charges[i].id;
        if (x.flight==id || x.prefix==id || x.tail==id) return false;
    }
    return true;
}
OscLiveTicket ticket(const Claim& c) {
    const auto& id=c.grant.approved.id;
    return {c.serial,c.assets.prefix,c.assets.tail,id.reader,id.generation,id.scope};
}
} // namespace

Gate::Gate(Authority& host,const Snapshot& s) noexcept : host_(host),bound_(s),lastNow_(s.nowNs) {
    // This version attaches at empty reader construction only. It cannot
    // reconstruct or forgive resources inherited from an old reader.
    failed_=!s.serial || !s.ledger || !s.nowNs || s.mapping || s.paused ||
            s.slots[0] || s.slots[1] || s.slots[2] || !s.ceilingKV || s.ceilingKV>cap ||
            !s.ceilingTotal || s.ceilingTotal>(12ULL<<30);
}

bool Gate::change() noexcept {
    if (serial_==UINT64_MAX) { failed_=true; return false; }
    transition_.serial=++serial_;
    return true;
}

bool Gate::bind(uint64_t row,uint64_t ceiling,uint32_t page) noexcept {
    const auto& i=bound_.current;
    const auto& l=bound_.layout;
    const auto& owner=bound_.owners;
    const bool stock=i.execution==original && i.source==combined && row==46080;
    const bool keys=i.execution==narrow && i.source==sharedKeys && row==48640;
    const unsigned stride=keys?8:4;
    if (ready_ || failed_ || revoked_ || !i.reader || !i.generation || !i.device || !i.profile ||
        !i.lease || !i.scope || !i.checkpoint || !i.binary || !(stock || keys) ||
        !owner[0] || !owner[1] || !owner[2] || owner[0]==owner[1] ||
        owner[0]==owner[2] || owner[1]==owner[2] ||
        l.layers!=40 || l.heads!=8 || l.dimension!=128 || l.bits!=4 ||
        l.keyGroup!=(keys?32u:64u) || l.valueGroup!=64 ||
        l.plane!=std::array<uint32_t,6>{64,stride,stride,64,4,4} ||
        row!=l.bytesPerRow || ceiling!=bound_.ceilingKV || ceiling<2560*row ||
        page!=16384 || page!=l.page) return false;
    // No host-owned string_view may outlive the callback that supplied it.
    bound_.current.execution=stock?original:narrow;
    bound_.current.source=stock?combined:sharedKeys;
    if (!host_.holdsReader(bound_)) return false;
    ready_=true;
    return true;
}

bool Gate::settle() noexcept {
    if (failed_ || depth_) return false;
    if (!transition_.serial) return true;
    const auto a=host_.settle(bound_.current,transition_);
    if (a.reader!=bound_.current.reader || a.generation!=bound_.current.generation ||
        a.serial!=transition_.serial || a.pendingBytes!=transition_.pendingBytes ||
        a.ledger<=std::max(transition_.ledger,lastLedger_)) return false;
    lastLedger_=a.ledger;
    transition_={};
    outerCount_=0;
    return true;
}

int Gate::begin(const OscLiveRequest& n,const uint32_t *ids,size_t count,OscLiveTicket& out) noexcept {
    out={};
    if (!ready_ || failed_ || revoked_ || n.slot>=3 || !ids || count!=n.input.prompt_tokens ||
        !count || count>32704 || !eq(attached_,n.held) || depth_>=2 || serial_==UINT64_MAX)
        return OSC_LIVE_DENY;
    if (!depth_) {
        if (!settle()) return OSC_LIVE_DEFER;
    } else if (n.slot!=2 || transition_.child.serial || !current(ticket(transition_.outer))) {
        return OSC_LIVE_DENY;
    }

    // Check a proposed reservation, then resolve again from the actual
    // owner immediately before the atomic debit. No caller-provided "fits".
    Claim claim{};
    std::array<OscMetricCharge,OSC_METRIC_MAX_CHARGES> charges{};
    size_t chargeCount=0;
    uint64_t issued=0,expiry=0;
    for (int pass=0; pass<2; ++pass) {
        Evidence e;
        if (!host_.observe(n,ids,pass!=0,e)) return OSC_LIVE_DEFER;
        const auto& s=e.state;
        const auto& c=e.call;
        if (!same(bound_.current,s.current) || s.ledger<std::max(lastLedger_,bound_.ledger) ||
            s.nowNs<lastNow_) return OSC_LIVE_DENY;
        lastNow_=s.nowNs;
        lastLedger_=s.ledger;
        // Nested consumption transfers a reservation within ONE ledger.
        // Once a newer ledger is observed, even a refused child must prevent
        // the older flight from publishing or settling on its old generation.
        if (depth_ && s.ledger!=transition_.ledger) {
            transition_.ledger=s.ledger;
            invalid_|=1;
            return OSC_LIVE_DENY;
        }
        if (s.owners!=bound_.owners || s.ceilingKV!=bound_.ceilingKV ||
            s.ceilingTotal!=bound_.ceilingTotal || s.layout.bytesPerRow!=bound_.layout.bytesPerRow ||
            c.job.slot!=n.slot || bool(s.paused)!=bool(depth_) ||
            (s.mapping ? s.mapping->revision : 0)!=publicRevision_) return OSC_LIVE_DENY;
        const auto result=inspect(s,c);
        if (result.status==Status::Invalid || !native(n,result) || !eq(n.held,inventory(s)))
            return OSC_LIVE_DENY;
        if (result.status!=Status::WithinBounds || result.proof!=OSC_METRIC_CONFIRMED ||
            result.requiredTotal>=(12ULL<<30)) return OSC_LIVE_DEFER;
        const auto& b=*c.bounds;
        if (!identifiers(e.assets,result,b,highAsset_)) return OSC_LIVE_DENY;
        if (depth_) {
            const auto& parent=transition_.outer;
            if (!same(s.paused->parent,parent.grant) || s.paused->reservation!=parent.assets.flight ||
                s.paused->extraBytes!=parent.kv || s.nowNs>=parent.expires ||
                !exact(outerCharges_.data(),outerCount_,b,true) || result.requiredTotal>parent.total)
                return OSC_LIVE_DENY;
        }
        if (!pass) {
            if (c.job.request<=spent_[n.slot]) return OSC_LIVE_DENY;
            // Once offered, a request ID can never be reused after a failed consume.
            spent_[n.slot]=c.job.request;
            claim={c.grant,e.assets,++serial_,std::min(b.expiresNs,c.grant.expiresNs),
                   result.kv.extra_bytes,result.requiredTotal,0};
            claim.grant.approved.id=bound_.current;
            issued=b.issuedNs;
            expiry=b.expiresNs;
            chargeCount=b.count;
            std::copy_n(b.charges,b.count,charges.begin());
            continue;
        }
        if (!same(c.grant,claim.grant) || b.issuedNs!=issued || b.expiresNs!=expiry ||
            !exact(charges.data(),chargeCount,b,false) || e.assets.tail!=claim.assets.tail ||
            e.assets.prefix!=claim.assets.prefix || e.assets.flight!=claim.assets.flight ||
            result.requiredTotal!=claim.total || !host_.acquire(claim,e,result))
            return OSC_LIVE_DENY;
        // acquire may have invalidated every borrow returned by observe.
        // From here on only use the owned claim and copied charge inventory.
        if (!depth_) {
            transition_.before=transition_.after=attached_;
            transition_.ledger=claim.grant.approved.ledger;
            transition_.outer=claim;
            outerCharges_=charges;
            outerCount_=chargeCount;
        } else {
            transition_.child=claim;
        }
        transition_.serial=claim.serial;
        transition_.pendingBytes+=claim.kv;
        highAsset_=std::max({claim.assets.tail,claim.assets.prefix,claim.assets.flight});
        ++depth_;
        out=ticket(claim);
        return OSC_LIVE_BEGIN;
    }
    return OSC_LIVE_DENY;
}

bool Gate::matches(OscLiveTicket t) const noexcept {
    if (failed_ || !depth_) return false;
    const auto target=ticket(depth_==2 ? transition_.child : transition_.outer);
    return t.serial==target.serial && t.tail==target.tail && t.prefix==target.prefix &&
           t.reader==target.reader && t.generation==target.generation && t.scope==target.scope;
}

bool Gate::current(OscLiveTicket t) noexcept {
    if (!matches(t) || revoked_ || invalid_) return false;
    auto active=[&](const Claim& c,unsigned bit) {
        const auto now=host_.current(c);
        if (!now || now<lastNow_ || now>=c.expires) {
            lastNow_=std::max(lastNow_,now);
            invalid_|=bit;
            return false;
        }
        lastNow_=now;
        return true;
    };
    return active(transition_.outer,1) && (depth_==1 || active(transition_.child,2));
}

bool Gate::finish(uint32_t active,const Held& next) noexcept {
    auto& claim=depth_==2?transition_.child:transition_.outer;
    claim.active=active;
    attached_=transition_.after=next;
    transition_.pendingBytes=bytes(transition_.before)+transition_.outer.kv+transition_.child.kv-bytes(next);
    invalid_&=depth_==2?1u:0u;
    --depth_;
    if (revoked_ && !depth_) revoke();
    return true;
}

bool Gate::publish(OscLiveTicket t,const Held& next) noexcept {
    if (!matches(t)) return false;
    const auto& c=depth_==2 ? transition_.child : transition_.outer;
    const auto& j=c.grant.approved;
    Held expected=attached_;
    const uint64_t row=bound_.layout.bytesPerRow;
    if (t.prefix) expected.prefix={t.prefix,30720*row,30660,30720,0};
    const uint32_t min=j.tokens-j.sharedRows;
    const uint32_t capacity=(min+j.limit+511)/512*512;
    const auto active=j.slot==0 ? next.a.active : j.slot==1 ? next.b.active : next.chat.active;
    slot(expected,j.slot)={t.tail,capacity*row,active,capacity,j.sharedRows};
    if (active<min || active>=min+j.limit || !eq(next,expected)) {
        invalid_|=1u<<(depth_-1);
        return false;
    }
    if (!current(t)) return false;
    if (t.prefix) publicRevision_=j.publicRevision;
    return finish(active,next);
}

bool Gate::abort(OscLiveTicket t) noexcept {
    return matches(t) && finish(0,attached_);
}

bool Gate::detach(const Held& before,uint32_t mask) noexcept {
    if (!ready_ || failed_ || revoked_ || depth_ || !mask || mask>15 || !eq(before,attached_)) return false;
    Held next=attached_;
    for (unsigned i=0;i<3;++i) if (mask&(1u<<i)) slot(next,i)={};
    if (mask&OSC_LIVE_PREFIX) {
        if (next.a.shared || next.b.shared) return false;
        next.prefix={};
    }
    if (!host_.mayDetach(bound_.current,before,mask)) return false;
    if (eq(next,before)) return true;
    if (!transition_.serial) {
        transition_.before=before;
        transition_.ledger=lastLedger_;
    }
    if (!change()) return false;
    if (mask&OSC_LIVE_PREFIX) publicRevision_=0;
    transition_.pendingBytes+=bytes(attached_)-bytes(next);
    transition_.after=attached_=next;
    return true;
}

void Gate::revoke() noexcept {
    revoked_=true;
    if (depth_ || !bytes(attached_)) return;
    // Authority loss cannot suppress reader cleanup or attest a deallocation.
    // All remaining bindings stay charged until an external drain receipt.
    if (!transition_.serial) {
        transition_.before=attached_;
        transition_.ledger=lastLedger_;
    }
    if (!change()) return;
    transition_.pendingBytes+=bytes(attached_);
    transition_.after=attached_={};
    publicRevision_=0;
}
} // namespace osc::research::live

extern "C" bool osc_live_bind(OscLiveGate *g,uint64_t row,uint64_t ceiling,uint32_t page) {
    return g && g->bind(row,ceiling,page);
}
extern "C" int osc_live_begin(OscLiveGate *g,const OscLiveRequest *r,const uint32_t *ids,
                             size_t count,OscLiveTicket *t) {
    if (t) *t={};
    return g && r && t ? g->begin(*r,ids,count,*t) : OSC_LIVE_DENY;
}
extern "C" bool osc_live_current(OscLiveGate *g,OscLiveTicket t) { return g && g->current(t); }
extern "C" bool osc_live_publish(OscLiveGate *g,OscLiveTicket t,const OscLiveHeld *n) {
    return g && n && g->publish(t,*n);
}
extern "C" bool osc_live_abort(OscLiveGate *g,OscLiveTicket t) { return g && g->abort(t); }
extern "C" bool osc_live_detach(OscLiveGate *g,const OscLiveHeld *b,uint32_t m) {
    return g && b && g->detach(*b,m);
}
extern "C" void osc_live_revoke(OscLiveGate *g) { if (g) g->revoke(); }
