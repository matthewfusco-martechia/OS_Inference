#include "CreatorOwner.h"

namespace osc::research::custody {
namespace {
bool same(const width::Identity& x,const width::Identity& y) noexcept {
    return x.reader==y.reader && x.device==y.device && x.generation==y.generation &&
        x.scope==y.scope && x.lease==y.lease && x.profile==y.profile && x.binary==y.binary &&
        x.checkpoint==y.checkpoint && x.execution==y.execution && x.source==y.source;
}
bool issued(const live::Claim& x,const live::Claim& y) noexcept {
    const auto& a=x.grant.approved;
    const auto& b=y.grant.approved;
    return x.serial==y.serial && x.expires==y.expires && x.kv==y.kv && x.total==y.total &&
        x.assets.flight==y.assets.flight && x.assets.prefix==y.assets.prefix && x.assets.tail==y.assets.tail &&
        x.grant.authorized && y.grant.authorized && x.grant.issuedNs==y.grant.issuedNs &&
        x.grant.expiresNs==y.grant.expiresNs && same(a.id,b.id) && a.ledger==b.ledger &&
        a.request==b.request && a.route==b.route && a.owner==b.owner && a.prompt==b.prompt &&
        a.slot==b.slot && a.tokens==b.tokens && a.limit==b.limit && a.work==b.work &&
        a.sharedRows==b.sharedRows && a.publicRevision==b.publicRevision;
}
bool matches(const live::Claim& c,OscLiveTicket t) noexcept {
    const auto& i=c.grant.approved.id;
    return c.serial==t.serial && c.assets.prefix==t.prefix && c.assets.tail==t.tail &&
           i.reader==t.reader && i.generation==t.generation && i.scope==t.scope;
}
bool equal(OscLiveBinding a,OscLiveBinding b) noexcept {
    return a.id==b.id && a.bytes==b.bytes && a.capacity==b.capacity &&
           a.active==b.active && a.shared==b.shared;
}
template<typename T>
bool sameOwner(const std::shared_ptr<T>& a,const std::shared_ptr<T>& b) noexcept {
    return a && b && a.use_count()>0 && !a.owner_before(b) && !b.owner_before(a);
}
bool geometry(const Presented& v,uint64_t row) noexcept {
    // Distinct non-overlapping physical intervals, including inactive rows.
    for (size_t i=0;i<v.planes.size();++i) {
        const auto& p=v.planes[i];
        const uint64_t stride=i%3==0 ? 64 : (row==48640 && i%6<3 ? 8 : 4);
        const auto start=reinterpret_cast<uintptr_t>(p.data.get());
        if (!sameOwner(v.owner,p.data) || p.bytes!=8*512*stride ||
            start%4 || start>UINTPTR_MAX-p.bytes) return false;
        for (size_t j=0;j<i;++j) {
            const auto& prior=v.planes[j];
            const auto other=reinterpret_cast<uintptr_t>(prior.data.get());
            if (start<other+prior.bytes && other<start+p.bytes) return false;
        }
    }
    return true;
}
}

bool Permit::cancel(OscLiveTicket t) noexcept {
    Status expected=Status::Current;
    return issued_.grant.approved.slot==0 && matches(issued_,t) &&
           status_.compare_exchange_strong(expected,Status::Cancelled);
}

bool History::fault() noexcept {
    state_=State::Quarantine;
    return false;
}

Grant History::issue(const live::Claim& source) noexcept {
    auto c=source;
    auto& j=c.grant.approved;
    const bool creator=state_==State::Empty;
    const bool g=j.id.execution==width::original && j.id.source==width::combined;
    const bool k=j.id.execution==width::narrow && j.id.source==width::sharedKeys;
    const uint64_t row=k?48640:46080;
    if ((!g && !k) || !c.serial || c.active || !c.assets.tail || !j.owner || !j.ledger ||
        !c.grant.authorized || j.limit!=64 || c.kv!=row*(creator?33280:512) ||
        (creator ? (j.slot!=0 || j.tokens!=32704 || j.sharedRows!=30660 ||
                    j.work!=OSC_KV_CREATE || !c.assets.prefix)
                 : (state_!=State::Creator || j.slot!=2 || j.tokens!=160 || j.sharedRows ||
                    j.work!=OSC_KV_CHAT || c.assets.prefix || j.ledger!=ledger_ || row!=row_ ||
                    !same(j.id,kept_.creator->issued_.grant.approved.id) ||
                    c.serial!=kept_.creator->issued_.serial+1))) {
        fault();
        return {};
    }
    // Freeze canonical source labels. No borrowed host string or MLX pointer
    // from observe/acquire is consulted on later callbacks.
    j.id.execution=k?width::narrow:width::original;
    j.id.source=k?width::sharedKeys:width::combined;
    Grant permit;
    try { permit.reset(new Permit(c)); }
    catch (...) { fault(); return {}; }
    if (creator) {
        ledger_=j.ledger;
        row_=row;
        kept_.creator=permit;
        state_=State::Creator;
    } else {
        kept_.child=permit;
        state_=State::Both;
    }
    return permit;
}

bool History::valid(const Presented& v,const Snapshot& s,bool cancelled) noexcept {
    if (!sameOwner(v.creator,kept_.creator) || v.creator!=kept_.creator ||
        !sameOwner(v.child,kept_.child) || v.child!=kept_.child) return false;
    const auto& a=kept_.creator->issued_;
    const auto& c=kept_.child->issued_;
    const auto& i=a.grant.approved.id;
    const auto& l=s.layout;
    const unsigned stride=row_==48640?8:4;
    if (!s.serial || !same(s.current,i) || s.ledger!=ledger_ ||
        l.bytesPerRow!=row_ || l.page!=16384 || l.layers!=40 || l.heads!=8 ||
        l.dimension!=128 || l.bits!=4 || l.keyGroup!=(row_==48640?32u:64u) ||
        l.valueGroup!=64 || l.plane!=std::array<uint32_t,6>{64,stride,stride,64,4,4} ||
        s.owners[0]!=a.grant.approved.owner || s.owners[2]!=c.grant.approved.owner ||
        s.nowNs<last_ || s.nowNs<a.grant.issuedNs || s.nowNs<c.grant.issuedNs ||
        s.nowNs>=a.expires || s.nowNs>=c.expires || !v.child->current() ||
        v.creator->status_.load()!=(cancelled?Permit::Status::Cancelled:Permit::Status::Current) ||
        v.generation!=i.generation || v.serial!=c.serial || !v.emitted || v.emitted>64 ||
        !equal(v.slot,{c.assets.tail,row_*512,159+v.emitted,512,0})) return false;
    last_=s.nowNs;
    if (state_==State::Both) return geometry(v,row_);
    if (!sameOwner(v.owner,kept_.owner) || v.owner!=kept_.owner || !equal(v.slot,kept_.slot)) return false;
    for (size_t j=0;j<v.planes.size();++j) {
        const auto& p=v.planes[j];
        const auto& q=kept_.planes[j];
        if (p.bytes!=q.bytes || p.data!=q.data || !sameOwner(p.data,q.data)) return false;
    }
    return true;
}

bool History::prepare(const Presented& v,const Snapshot& s,OscLiveTicket child) noexcept {
    const auto& t=bridge_.gate()->pending();
    if (state_!=State::Both || !valid(v,s,false) || !matches(kept_.child->issued_,child) ||
        !issued(kept_.creator->issued_,t.outer) || !issued(kept_.child->issued_,t.child) ||
        t.serial!=child.serial || t.ledger!=ledger_ || t.outer.active || t.child.active ||
        s.mapping || s.slots[0] || s.slots[1] || s.slots[2] || t.after.chat.id) return fault();
    kept_=v;
    state_=State::Prepared;
    return true;
}

bool History::committedSlot(const Presented& v,const Snapshot& s) noexcept {
    if (s.mapping || s.slots[0] || s.slots[1] || !s.slots[2]) return false;
    const auto& p=*s.slots[2];
    return same(p.id,s.current) && p.owner==s.owners[2] && p.backing==v.slot.id &&
           p.tokens==160 && p.limit==64 && p.emitted==v.emitted && p.capacity==512 &&
           !p.sharedRows && !p.publicRevision && p.bytes==v.slot.bytes;
}

bool History::committed(const Presented& v,const Snapshot& s) noexcept {
    const auto& t=bridge_.gate()->pending();
    if (state_!=State::Prepared || !valid(v,s,false) || !committedSlot(v,s) ||
        !issued(kept_.child->issued_,t.child) || !equal(v.slot,t.after.chat) ||
        t.child.active!=v.slot.active || t.outer.active) return fault();
    state_=State::Committed;
    return true;
}

bool History::abortCreator(const Presented& v,const Snapshot& s,OscLiveTicket creator) noexcept {
    if (state_!=State::Committed || !matches(kept_.creator->issued_,creator)) return fault();
    const bool local=valid(v,s,true) && committedSlot(v,s) && !s.paused;
    // Even a generic unwind must end this exact issued flight. Only local
    // cancellation can produce the additional private ownership receipt.
    if (!osc_live_abort(bridge_.gate(),creator) || !local) return fault();
    state_=State::Aborted;
    return true;
}

bool History::canRetain(const Presented& v,const Snapshot& s) noexcept {
    if ((state_!=State::Aborted && state_!=State::Reconcile) || !valid(v,s,true) ||
        !committedSlot(v,s) || s.paused) {
        return fault();
    }
    return true;
}

bool History::beforeAck(const Presented& v,const Snapshot& s,const live::Settlement& t,
                        const prefix::Result& proof,uint64_t proposedLedger) noexcept {
    if (!canRetain(v,s) || &t!=&bridge_.gate()->pending() || t.serial!=kept_.serial ||
        !equal(t.after.chat,v.slot) || t.pendingBytes!=33280*row_ ||
        proof.state!=prefix::State::Retired || proof.retiredPrefix!=30720*row_ ||
        proof.pendingKV!=2560*row_ || proof.attachedKV!=512*row_ || proposedLedger<=ledger_ ||
        (proposed_ && proposedLedger!=proposed_)) return fault();
    proposed_=proposedLedger;
    state_=State::Reconcile;
    return true;
}

bool History::settled(const Presented& v,const Snapshot& s) noexcept {
    if (state_!=State::Reconcile || s.ledger!=proposed_ || s.ledger<=ledger_ || !bridge_.clear()) return fault();
    ledger_=s.ledger;
    if (!valid(v,s,true) || !committedSlot(v,s) || s.paused) return fault();
    state_=State::Attached;
    return true;
}

bool History::detach(const Presented& v,const Snapshot& s,const OscLiveHeld& held) noexcept {
    if (state_!=State::Attached || inDetach_ || !valid(v,s,true) || !committedSlot(v,s) || s.paused ||
        !bridge_.clear() || !equal(held.chat,v.slot) || held.a.id || held.b.id || held.prefix.id)
        return fault();
    inDetach_=true;
    const bool accepted=osc_live_detach(bridge_.gate(),&held,OSC_LIVE_CHAT);
    const bool missing=inDetach_;
    inDetach_=false;
    if (!accepted || missing || state_!=State::Attached) return fault();
    const auto& t=bridge_.gate()->pending();
    if (!equal(t.before.chat,v.slot) || t.after.chat.id || t.pendingBytes!=512*row_)
        return fault();
    state_=State::Detached;
    kept_={};
    return true;
}

bool History::permitsDetach(const Presented& v,const Snapshot& s,const width::Identity& identity,
                            const OscLiveHeld& held,uint32_t mask) noexcept {
    if (!inDetach_ || state_!=State::Attached || mask!=OSC_LIVE_CHAT) return false;
    inDetach_=false;
    return same(identity,s.current) && !s.paused && valid(v,s,true) && committedSlot(v,s) &&
           equal(held.chat,v.slot) && !held.a.id && !held.b.id && !held.prefix.id;
}
} // namespace osc::research::custody
