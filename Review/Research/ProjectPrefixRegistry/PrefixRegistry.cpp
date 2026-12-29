#include "PrefixRegistry.h"
#include <algorithm>

extern "C" bool osc_project_budget_k32(const OscProjectBudgetInput*, OscProjectBudget*);

namespace osc::research::prefix {
namespace {
using Lock=std::lock_guard<std::mutex>;
using Binding=OscLiveBinding;
using Held=OscLiveHeld;

// A public call through the base Authority vtable can otherwise present
// the genuine pending reference while Gate::settle would refuse to enter.
struct Frame {
    Registry* registry;
    const SettlementSource::Notice* notice=nullptr;
    bool entered=false;
};
thread_local Frame *frame=nullptr;

bool same(const Identity& a,const Identity& b) {
    return a.reader==b.reader && a.generation==b.generation && a.scope==b.scope &&
           a.profile==b.profile && a.device==b.device && a.lease==b.lease &&
           a.binary==b.binary && a.checkpoint==b.checkpoint &&
           a.execution==b.execution && a.source==b.source;
}
bool same(OscPrefixKey a,OscPrefixKey b) {
    return a.reader==b.reader && a.generation==b.generation && a.scope==b.scope &&
           a.serial==b.serial && a.prefix==b.prefix && a.bytes==b.bytes;
}
bool same(Binding a,Binding b) {
    return a.id==b.id && a.active==b.active && a.shared==b.shared &&
           a.bytes==b.bytes && a.capacity==b.capacity;
}
bool same(const width::Layout& a,const width::Layout& b) {
    return a.page==b.page && a.layers==b.layers && a.heads==b.heads &&
           a.dimension==b.dimension && a.bits==b.bits && a.keyGroup==b.keyGroup &&
           a.valueGroup==b.valueGroup && a.bytesPerRow==b.bytesPerRow && a.plane==b.plane;
}
bool empty(Binding a) { return same(a,Binding{}); }
bool solo(const Held& h) { return empty(h.a) && empty(h.b) && empty(h.prefix); }
bool tail(Binding b,Binding prefix,uint64_t row) {
    if (!b.id) return empty(b);
    // Only the two approved public matches can be removed with this prefix.
    return b.id!=prefix.id && b.shared==30660 && b.capacity==2560 &&
           b.active>=2044 && b.active<2044+64 && b.bytes==2560*row;
}
bool chat(Binding b) {
    return !b.shared && b.id && b.capacity && b.capacity<=2560 && !(b.capacity%512) &&
           b.active && b.active<b.capacity;
}
} // namespace

Registry::Registry(SettlementSource& host,live::Gate& g,const Snapshot& s) noexcept
    :source_(host),gate_(g),root_(s) {
    // Own only static route labels. Reject wrong initial state permanently.
    auto& id=root_.current;
    if (id.execution==width::original && id.source==width::combined) {
        id.execution=width::original; id.source=width::combined;
    } else if (id.execution==width::narrow && id.source==width::sharedKeys) {
        id.execution=width::narrow; id.source=width::sharedKeys;
    } else {
        id={}; phase_=Phase::Quarantined;
    }
    if (host.bound_ || !s.serial || !s.nowNs || !s.ledger || s.paused || s.mapping ||
        s.slots[0] || s.slots[1] || s.slots[2] || !s.ceilingTotal ||
        s.ceilingTotal>(12ULL<<30) || g.pending().serial) phase_=Phase::Quarantined;
    host.bound_=true;
    connected_=phase_==Phase::Empty;
}

bool Registry::present() noexcept {
    // No user callback or borrowed input between arming and Gate::settle.
    // Do not hold the registry mutex across the host's synchronous callback.
    if (!connected_ || frame) return false;
    Frame local{this};
    frame=&local;
    const bool result=gate_.settle();
    frame=nullptr;
    return result;
}

live::Ack SettlementSource::settle(const Identity& i,const live::Settlement& t) noexcept {
    if (!frame || frame->entered) return {};
    auto& registry=*frame->registry;
    if (&registry.source_!=this || &registry.gate_.pending()!=&t ||
        !same(registry.root_.current,i)) return {};
    frame->entered=true;
    if (registry.independent(t)) return onSettlement(i,t);
    // Never ask the owner to mutate its ledger before qualifying retirement.
    // The observing branch has no Ack channel. Only a separate presentation
    // can reach independent settlement and the usual live gate Ack checks.
    {
        Lock lock(registry.mutex_);
        if (registry.phase_!=Registry::Phase::Tracking) return {};
    }
    const Notice notice(*this,i,t);
    frame->notice=&notice;
    onRetirement(notice);
    frame->notice=nullptr;
    return {};
}

bool Registry::independent(const live::Settlement& t) noexcept {
    Lock lock(mutex_);
    if (phase_==Phase::Waiting || phase_==Phase::Quarantined) return false;
    if (phase_==Phase::Tracking)
        return t.after.prefix.id==live_.key.prefix && t.after.prefix.bytes==live_.key.bytes;
    if (phase_==Phase::Retired && t.serial==window_.transition)
        return t.ledger==window_.ledger && t.pendingBytes==pending_+window_.key.bytes;
    return !t.before.prefix.id && !t.after.prefix.id && !t.outer.assets.prefix;
}

Registration Registry::open(Snapshot s) noexcept {
    // The serialized gate may call the owner. Do not hold the registry lock
    // or keep borrowed host data across that callback.
    if (!connected_ || frame || !same(root_.current,s.current) || s.mapping ||
        s.paused || s.slots[0] || s.slots[1])
        return {};
    s.current=root_.current;
    if (s.slots[2]) {
        if (!same(root_.current,s.slots[2]->id)) return {};
        s.slots[2]->id=root_.current;
    }
    const auto& c=gate_.pending().outer;
    const OscLiveTicket ticket{c.serial,c.assets.prefix,c.assets.tail,
        root_.current.reader,root_.current.generation,root_.current.scope};
    if (!ticket.serial || !ticket.prefix || !gate_.current(ticket)) return {};
    Lock lock(mutex_);
    if ((phase_!=Phase::Empty && phase_!=Phase::Retired) ||
        s.ceilingTotal!=root_.ceilingTotal ||
        s.ceilingKV!=root_.ceilingKV || !same(s.layout,root_.layout) ||
        s.owners!=root_.owners || s.nowNs<root_.nowNs || s.ledger<root_.ledger) return {};
    const auto& t=gate_.pending();
    const auto& a=t.outer;
    const auto& j=a.grant.approved;
    if (j.work!=OSC_KV_CREATE || j.slot>1 || !a.serial || t.serial!=a.serial ||
        a.active || t.child.serial || t.ledger!=s.ledger || a.expires<=s.nowNs ||
        !solo(t.before) || !solo(t.after) || !same(t.before.chat,t.after.chat) ||
        a.assets.prefix<=high_ || a.assets.tail<=high_ || a.assets.flight<=high_ ||
        (window_.transition && (s.ledger<=window_.ledger || a.serial<=window_.transition)))
        return {};
    // Replicate only the authorized physical row plan. No observer, former
    // reservation or synthetic scratch value is a proof of a new total bound.
    const auto r=width::inspect(s,{j,a.grant});
    if (r.status!=width::Status::Unknown || r.proof!=OSC_METRIC_MISSING ||
        r.kv.extra_bytes!=a.kv || t.pendingBytes!=a.kv ||
        r.kv.candidate_bytes!=30720*r.rowBytes) return {};
    Binding prior{};
    if (s.slots[2]) {
        const auto& b=*s.slots[2];
        prior={b.backing,b.bytes,b.tokens+b.emitted-1,b.capacity,0};
    }
    if (!same(t.before.chat,prior)) return {};

    const auto& i=root_.current;
    OscPrefixKey key{i.reader,i.generation,i.scope,a.serial,a.assets.prefix,r.kv.candidate_bytes};
    auto *w=osc_prefix_watch(key);
    if (!w) return {};
    try { live_={key,std::shared_ptr<OscPrefixWatch>(w,osc_prefix_unwatch)}; }
    catch (...) { return {}; } // shared_ptr invoked the deleter on failure
    high_=std::max({a.assets.prefix,a.assets.tail,a.assets.flight});
    initial_=t.before;
    issued_=t.ledger;
    revision_=j.publicRevision;
    extra_=r.kv.extra_bytes;
    window_={};
    pending_=attached_=0;
    phase_=Phase::Tracking;
    return live_;
}

Window Registry::close(const SettlementSource::Notice& notice,uint64_t ledger) noexcept {
    if (!frame || frame->registry!=this || frame->notice!=&notice) return {};
    Lock lock(mutex_);
    const auto& t=notice.change;
    // Actual reference from this gate only. Do not import a detached copy.
    if (phase_!=Phase::Tracking || &notice.source!=&source_ ||
        !same(root_.current,notice.identity) || &t!=&gate_.pending() ||
        ledger!=t.ledger || ledger<issued_ || t.child.serial || !solo(t.after)) return {};
    const auto k=live_.key;
    const auto& b=t.before;
    const auto row=uint64_t(root_.layout.bytesPerRow);
    if (!empty(t.after.chat) && !same(t.after.chat,b.chat)) return {};
    if (!empty(b.chat) && (!chat(b.chat) || b.chat.bytes!=b.chat.capacity*row ||
        b.chat.id==k.prefix || b.chat.id==b.a.id || b.chat.id==b.b.id)) return {};
    uint64_t expected=b.chat.bytes-t.after.chat.bytes;
    if (!t.outer.serial) {
        // Isolated, acknowledged owner detach. Previously replaced branches
        // cannot be merged into this close without independent prior settlement.
        if (ledger<=issued_ || t.serial<=k.serial ||
            !same(b.prefix,{k.prefix,k.bytes,30660,30720,0}) ||
            !tail(b.a,b.prefix,row) || !tail(b.b,b.prefix,row) ||
            (b.a.id && b.a.id==b.b.id)) return {};
        expected+=k.bytes+b.a.bytes+b.b.bytes;
    } else {
        // Never-published create. No nested claim or overwritten private slot.
        const auto& a=t.outer;
        if (t.serial!=k.serial || a.serial!=k.serial || a.active || a.assets.prefix!=k.prefix ||
            a.kv!=extra_ || !solo(b) || !same(initial_.chat,b.chat) ||
            a.grant.approved.publicRevision!=revision_ || ledger!=issued_) return {};
        expected+=extra_;
    }
    if (t.pendingBytes!=expected || expected<k.bytes) return {};
    pending_=expected;
    attached_=t.after.chat.bytes;
    window_={k,ledger,t.serial};
    phase_=Phase::Waiting;
    return window_;
}

bool Registry::matches(const Identity& i,uint64_t current,Window w) const noexcept {
    return window_.transition && current==window_.ledger && w.ledger==current &&
           w.transition==window_.transition && same(root_.current,i) && same(w.key,window_.key);
}

State Registry::cancel(const Identity& i,OscPrefixKey key) noexcept {
    Lock lock(mutex_);
    if (!live_.witness || !same(root_.current,i) || !same(key,live_.key)) return State::Invalid;
    if (phase_==Phase::Retired) return State::Duplicate;
    phase_=Phase::Quarantined;
    return State::Quarantined;
}

Result Registry::collect(const Identity& i,uint64_t ledger,Window w) noexcept {
    Lock lock(mutex_);
    if (!matches(i,ledger,w)) return {};
    Result r{State::Waiting,0,pending_,attached_};
    if (phase_==Phase::Retired) r.state=State::Duplicate;
    else if (phase_==Phase::Quarantined) r.state=State::Quarantined;
    else {
        OscPrefixRecord record{};
        const int status=osc_prefix_take(live_.witness.get(),live_.key,&record);
        if (status==OSC_PREFIX_PENDING) return r;
        if (status==OSC_PREFIX_RELEASED && same(record.key,w.key) && record.taken &&
            record.detached && record.unmapped && record.unmapAttempts==1 &&
            record.bytes==w.key.bytes && !record.mlx.live && !record.metal.live) {
            phase_=Phase::Retired;
            pending_-=record.bytes;
            return {State::Retired,record.bytes,pending_,attached_};
        }
        // Even a clean take by someone else is not proof of our transfer.
        phase_=Phase::Quarantined;
        r.state=State::Quarantined;
    }
    return r;
}

Fallback Registry::fallback(const Identity& i,uint64_t ledger,Window w) noexcept {
    Lock lock(mutex_);
    if (!matches(i,ledger,w)) return {};
    Fallback f;
    auto& q=f.input;
    q.page_bytes=root_.layout.page;
    q.ceiling_bytes=root_.ceilingKV;
    q.chat_reserve_bytes=2560ULL*root_.layout.bytesPerRow;
    q.held_prefix_bytes=phase_==Phase::Retired ? 0 : w.key.bytes;
    q.held_private_bytes=attached_;
    q.in_flight_bytes=pending_-q.held_prefix_bytes;
    q.work=OSC_KV_RUN;
    q.prompt_tokens=32704;
    q.output_limit=64;
    const bool ok=(root_.layout.bytesPerRow==48640 ? osc_project_budget_k32 :
                   osc_project_budget)(&q,&f.budget);
    if (!f.budget.required_bytes || ok!=(f.budget.required_bytes<=q.ceiling_bytes)) return {};
    f.status=ok ? width::Status::Unknown : width::Status::KVShort;
    return f;
}
} // namespace osc::research::prefix
