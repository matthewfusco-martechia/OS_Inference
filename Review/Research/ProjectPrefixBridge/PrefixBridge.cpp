#include "PrefixBridge.h"
#include <atomic>

namespace {
namespace w=osc::research::width;
namespace p=osc::research::prefix;

uint64_t nextLane() {
    static std::atomic<uint64_t> issued{0};
    auto n=issued.load();
    while (n!=UINT64_MAX && !issued.compare_exchange_weak(n,n+1)) {}
    return n==UINT64_MAX ? 0 : n+1;
}
w::Snapshot bound(w::Snapshot s) {
    auto& i=s.current;
    if (i.execution==w::original && i.source==w::combined) {
        i.execution=w::original; i.source=w::combined;
    } else if (i.execution==w::narrow && i.source==w::sharedKeys) {
        i.execution=w::narrow; i.source=w::sharedKeys;
    } else {
        i={}; s.serial=false;
    }
    return s;
}
bool same(const w::Identity& a,const w::Identity& b) {
    return a.reader==b.reader && a.generation==b.generation && a.scope==b.scope &&
           a.profile==b.profile && a.device==b.device && a.lease==b.lease &&
           a.binary==b.binary && a.checkpoint==b.checkpoint &&
           a.execution==b.execution && a.source==b.source;
}
bool same(const w::Layout& a,const w::Layout& b) {
    return a.page==b.page && a.layers==b.layers && a.heads==b.heads &&
           a.dimension==b.dimension && a.bits==b.bits && a.keyGroup==b.keyGroup &&
           a.valueGroup==b.valueGroup && a.bytesPerRow==b.bytesPerRow && a.plane==b.plane;
}
bool same(OscBridgeCursor a,OscBridgeCursor b) {
    return a.phase==b.phase && a.lane==b.lane && a.reader==b.reader &&
           a.generation==b.generation && a.scope==b.scope && a.ledger==b.ledger &&
           a.transition==b.transition;
}
bool same(OscLiveBinding x,OscLiveBinding y) {
    return x.id==y.id && x.bytes==y.bytes && x.active==y.active &&
           x.capacity==y.capacity && x.shared==y.shared;
}
bool same(const OscLiveHeld& x,const OscLiveHeld& y) {
    return same(x.prefix,y.prefix) && same(x.a,y.a) && same(x.b,y.b) && same(x.chat,y.chat);
}
// Check the owner inventory against the completed reader transition before
// asking the registry to consume proof. A chat with equal bytes is not enough.
bool holdings(const w::Snapshot& s,const OscLiveHeld& held,uint64_t revision) {
    if (bool(s.mapping)!=bool(held.prefix.id)) return false;
    if (s.mapping) {
        const auto& m=*s.mapping;
        if (!same(m.id,s.current) || !m.sealed || !revision || m.revision!=revision ||
            !same(held.prefix,{m.backing,m.bytes,m.active,m.capacity,0})) return false;
    }
    const OscLiveBinding slots[]={held.a,held.b,held.chat};
    for (unsigned i=0;i<3;++i) {
        if (bool(s.slots[i])!=bool(slots[i].id)) return false;
        if (!s.slots[i]) continue;
        const auto& h=*s.slots[i];
        if (!same(h.id,s.current) || h.owner!=s.owners[i] || !h.emitted || h.emitted>h.limit ||
            h.publicRevision!=(h.sharedRows ? revision : 0) || h.tokens<=h.sharedRows ||
            (i==2 ? (h.tokens>2048 || h.limit>256) : (h.tokens!=32704 || h.limit!=64)) ||
            h.capacity!=(uint64_t(h.tokens)-h.sharedRows+h.limit+511)/512*512 ||
            !same(slots[i],{h.backing,h.bytes,h.tokens-h.sharedRows+h.emitted-1,h.capacity,h.sharedRows}))
            return false;
    }
    return true;
}
struct Frame {
    bool& busy;
    explicit Frame(bool& flag):busy(flag) { busy=true; }
    ~Frame() { busy=false; }
};
}

OscPrefixBridge::OscPrefixBridge(const Snapshot& s) noexcept
    :root_(bound(s)), gate_(*this,root_), registry_(*this,gate_,root_),
     lane_(nextLane()), lastNs_(s.nowNs) {
    if (!lane_ || !root_.serial) shutdown();
}

bool OscPrefixBridge::valid(Snapshot& s) noexcept {
    if (!snapshot(s) || !s.serial || s.paused || s.ledger!=gate_.pending().ledger ||
        s.ledger<root_.ledger || s.nowNs<lastNs_ || !same(s.current,root_.current) ||
        !same(s.layout,root_.layout) || s.owners!=root_.owners ||
        s.ceilingKV!=root_.ceilingKV || s.ceilingTotal!=root_.ceilingTotal ||
        !holdings(s,gate_.pending().after,revision_)) return false;
    // No borrowed string crosses another authority call.
    s.current=root_.current;
    lastNs_=s.nowNs;
    return true;
}

bool OscPrefixBridge::clear() const noexcept {
    return !inside_ && !stopped_ && !gate_.pending().serial && !window_.transition;
}

OscProjectPrefix *OscPrefixBridge::create(OscLiveTicket t,const OscModel *model,const char *scope,
                                           const uint32_t *ids,size_t count,uint32_t width) noexcept {
    if (inside_ || stopped_ || key_.serial || window_.transition || !t.prefix ||
        !model || !scope || !*scope || !ids || count!=30660 || width!=2044) return nullptr;
    Frame frame(inside_);
    if (!gate_.current(t)) return nullptr;
    const auto claim=gate_.pending().outer;
    if (claim.serial!=t.serial || claim.assets.prefix!=t.prefix ||
        claim.grant.approved.work!=OSC_KV_CREATE || claim.grant.approved.sharedRows!=count ||
        !permitsMapping(claim,model,scope,ids,count,width)) return nullptr;
    Snapshot s{};
    if (!valid(s)) { shutdown(); return nullptr; }
    // Registry::open authenticates the actual pending claim and rechecks its
    // live grant. The temporary strong reference outlives native construction.
    const auto r=registry_.open(s);
    if (!r.witness) return nullptr;
    key_=r.key;
    revision_=claim.grant.approved.publicRevision;
    return osc_prefix_create_observed(model,scope,ids,count,width,r.witness.get(),r.key);
}

void OscPrefixBridge::onRetirement(const Notice& notice) noexcept {
    if (!inside_ || window_.transition || stopped_) { fault_=true; return; }
    window_=registry_.close(notice,notice.change.ledger);
    if (!window_.transition) fault_=true; // unsupported mixed termination
}

OscPrefixBridge::Ack OscPrefixBridge::onSettlement(const Identity& i,const Change& t) noexcept {
    if (!inside_ || stopped_ || fault_) return {};
    if (window_.transition && (t.serial!=window_.transition ||
        proof_.state!=p::State::Retired || proof_.retiredPrefix!=key_.bytes ||
        t.pendingBytes!=proof_.pendingKV+key_.bytes)) {
        fault_=true;
        return {};
    }
    const auto a=reconcile(i,t,proof_);
    // Nonzero but unusable Ack is ambiguous. Never replay a side effect.
    if (a.reader || a.generation || a.serial || a.ledger || a.pendingBytes)
        fault_=true; // cleared only if the real gate accepted this exact Ack
    return a;
}

OscBridgeCursor OscPrefixBridge::cursor() const noexcept {
    const auto& k=window_.key;
    return {lane_,k.reader,k.generation,k.scope,window_.ledger,window_.transition,
            uint32_t(proof_.state==p::State::Retired ? OSC_BRIDGE_PROOF : OSC_BRIDGE_POLL)};
}

bool OscPrefixBridge::progress(OscLiveHeld actual,const OscBridgeCursor *input,OscBridgeReport& out) noexcept {
    // The Swift owner uses this only after returning from a reader operation.
    // A delayed finalizer updates the drainage state, never the owner or gate.
    if (inside_ || stopped_ || (input && (!window_.transition || !same(*input,cursor())))) return false;
    Frame frame(inside_);
    const auto& t=gate_.pending();
    if (!same(actual,t.serial?t.after:settled_)) return false;
    if (!t.serial) {
        if (window_.transition) return false;
        out.status=OSC_BRIDGE_CLEAR;
        return true;
    }
    out.gatePending=t.pendingBytes;
    Snapshot s{};
    if (!valid(s) || (window_.transition && (window_.transition!=t.serial ||
        window_.ledger!=t.ledger || t.pendingBytes!=window_.key.bytes+proof_.pendingKV))) {
        shutdown();
    } else if (!window_.transition || (input && input->phase==OSC_BRIDGE_PROOF)) {
        // Only this synchronous presentation can ask the host to reconcile.
        // The close callback has no Ack channel, even on immediate unmap.
        if (registry_.present()) {
            if (window_.transition) { key_={}; window_={}; proof_={}; revision_=0; }
            settled_=actual;
            fault_=false;
            out.gatePending=0;
            out.status=OSC_BRIDGE_CLEAR;
            return true;
        }
        if (fault_) shutdown();
        if (window_.transition && !stopped_ && proof_.state!=p::State::Retired) {
            proof_={p::State::Waiting,0,t.pendingBytes-key_.bytes,t.after.chat.bytes};
        }
    } else if (input) {
        const auto r=registry_.collect(root_.current,t.ledger,window_);
        if (r.state==p::State::Retired) {
            proof_=r;
            out.observedPrefix=r.retiredPrefix;
        } else if (r.state!=p::State::Waiting) {
            shutdown();
        }
    }
    if (stopped_) {
        out.status=OSC_BRIDGE_STOPPED;
        out.gatePending=gate_.pending().pendingBytes;
    } else if (!window_.transition) {
        out.status=OSC_BRIDGE_HELD;
    } else {
        const auto f=registry_.fallback(root_.current,window_.ledger,window_);
        if (f.status==w::Status::KVShort || f.status==w::Status::Unknown) {
            out.privateFallbackRequired=f.budget.required_bytes;
            out.kvShort=f.status==w::Status::KVShort;
        }
        out.cursor=cursor();
        out.status=out.cursor.phase;
        out.attachedChat=proof_.attachedKV;
        out.otherPending=proof_.pendingKV;
    }
    return true;
}

void OscPrefixBridge::shutdown() noexcept {
    stopped_=true;
    if (key_.serial) (void)registry_.cancel(root_.current,key_);
    gate_.revoke();
}
bool OscPrefixBridge::stop() noexcept {
    if (inside_ || stopped_) return false;
    shutdown();
    return true;
}

extern "C" OscLiveGate *osc_prefix_bridge_gate(OscPrefixBridge *b) { return b ? b->gate() : nullptr; }
extern "C" bool osc_prefix_bridge_clear(OscPrefixBridge *b, OscLiveGate *g) {
    return b && b->gate()==g && b->clear();
}
extern "C" OscProjectPrefix *osc_prefix_bridge_create(OscPrefixBridge *b,OscLiveGate *g,OscLiveTicket t,
    const OscModel *model,const char *scope,const uint32_t *ids,size_t count,uint32_t width) {
    return b && b->gate()==g ? b->create(t,model,scope,ids,count,width) : nullptr;
}
extern "C" bool osc_prefix_bridge_progress(OscPrefixBridge *b,OscLiveGate *g,const OscLiveHeld *held,
    const OscBridgeCursor *expected,OscBridgeReport *out) {
    if (!out) return false;
    const OscBridgeCursor input=expected ? *expected : OscBridgeCursor{};
    *out={};
    return b && b->gate()==g && held && b->progress(*held,expected ? &input : nullptr,*out);
}
extern "C" bool osc_prefix_bridge_stop(OscPrefixBridge *b,OscLiveGate *g) {
    return b && b->gate()==g && b->stop();
}
