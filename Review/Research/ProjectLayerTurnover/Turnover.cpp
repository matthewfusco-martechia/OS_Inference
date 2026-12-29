#include "Turnover.h"
#include "ColdSlots.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace osc::research::turnover {
namespace {
void require(bool ok) {
    if (!ok) throw std::logic_error("turnover invariant");
}
Byte pattern(unsigned layer, unsigned plane, unsigned head, unsigned row, unsigned column) {
    return Byte(73*layer + 91*plane + 39*head + 17*row + 23*(row >> 8) + 7*column);
}
constexpr Byte poison = 0xa5;
constexpr Byte sentinel = 0x3b;
}

Fixture::Plane::Plane(Report& s, Bytes n, Bytes ceiling) : stats(s), size(n) {
    require(n && n <= ceiling/scale && s.live <= ceiling/scale-n);
    bytes.reset(new Byte[n]);
    s.live += n;
    s.peak = std::max(s.peak,s.live);
    ++s.allocated;
}
Fixture::Plane::~Plane() {
    bytes.reset();
    stats.live -= size;
    ++stats.destroyed;
}

bool Fixture::same(const Stamp& a, const Stamp& b) {
    return a.owner==b.owner && a.device==b.device && a.generation==b.generation &&
        a.lease==b.lease && a.ticket==b.ticket && a.ledger==b.ledger && a.request==b.request &&
        a.kvLimit==b.kvLimit && a.processExclusive==b.processExclusive && a.hostLimit==b.hostLimit;
}

bool Fixture::valid(const Snapshot& s, const Snapshot& grant) const {
    // Fixed synthetic timestamps are part of the two fixture stamps.
    return same(s.binding, grant.binding) && s.now == grant.now && s.now < expires_ &&
        s.authorized && s.serial && s.pressureOK && s.prefixVerified == grant.prefixVerified &&
        s.surrendered == grant.surrendered;
}

Fixture::Fixture(const cold::Request& r, const cold::Scenario& scenario, Limits bounds)
    : trial_(r,scenario,bounds), active_((r.kv.prompt_tokens+63)/scale),
      last_(r.kv.prompt_tokens+62), expires_(scenario.expiresNs) {
    require(r.kv.prompt_tokens==8192 || r.kv.prompt_tokens==32704);
    first_ = {r.binding, r.nowNs+1, true, true, true, false, false};
    for (const auto& s : cold::slots) if (s.slot==r.slot) first_.binding.ticket=s.ticket;
    auto c = trial_.compare(first_,Path::Tight);
    require(c.finding==Finding::Illustration && !trial_.authority() &&
            trial_.begin(first_, Path::Tight, c.pitch)==Finding::Illustration);
    follow_ = first_;
    ++follow_.binding.request;
    ++follow_.binding.ledger;
    ++follow_.now;
    follow_.prefixVerified = follow_.surrendered = true;
    require(follow_.now < expires_ && !(c.pitch%scale));
    oldPitch_ = c.pitch/scale;
    require(active_ < oldPitch_ && active_ > 1);
    chat_ = std::make_shared<Plane>(stats_,cold::chat/scale,trial_.chargedKV());
    std::memset(chat_->bytes.get(),sentinel,chat_->size);
    for (unsigned i=0; i<layers; ++i) {
        require(trial_.stage(first_, i));
        allocate(old_[i],i,oldPitch_,true,Fault::None);
        require(exact(old_[i],i,oldPitch_,true));
        reconcile();
    }
    require(trial_.publish(first_));
    state_=Result::Old;
}

unsigned Fixture::width(unsigned p) { return p%3 ? 4 : 64; }

void Fixture::allocate(Layer& layer, unsigned i, unsigned pitch, bool old, Fault fault) {
    for (unsigned p=0;p<6;++p) {
        if (p==3 && fault==Fault::PartialAllocation) throw std::bad_alloc();
        const auto w=width(p);
        require(!layer[p]);
        layer[p]=std::make_shared<Plane>(stats_,8*pitch*w,trial_.chargedKV());
        auto* data=layer[p]->bytes.get();
        std::memset(data,old ? poison : 0,layer[p]->size);
        if (!old) continue;
        for (unsigned h=0;h<8;++h)
            for (unsigned r=0;r<active_;++r)
                for (unsigned j=0;j<w;++j)
                    data[(h*pitch+r)*w+j]=pattern(i,p,h,r+1==active_ ? last_ : r*scale,j);
    }
}

bool Fixture::exact(const Layer& layer, unsigned i, unsigned pitch, bool old) const {
    for (unsigned p=0;p<6;++p) {
        const auto w=width(p);
        if (!layer[p] || layer[p]->size!=8*pitch*w) return false;
        const auto* data=layer[p]->bytes.get();
        for (unsigned h=0;h<8;++h)
            for (unsigned r=0;r<pitch;++r)
                for (unsigned j=0;j<w;++j) {
                    const auto expected = r < active_ ?
                        pattern(i,p,h,r+1==active_ ? last_ : r*scale,j) : old ? poison : 0;
                    if (data[(h*pitch+r)*w+j]!=expected) return false;
                }
    }
    return true;
}

bool Fixture::copy(unsigned i, Fault fault) {
    // Pointers never cross this synchronous scope. Each head has its own pitch.
    if (!exact(old_[i],i,oldPitch_,true)) return false;
    for (unsigned p=0;p<6;++p) {
        const auto w=width(p);
        for (unsigned h=0;h<8;++h) {
            const auto* src=old_[i][p]->bytes.get()+h*oldPitch_*w;
            auto* dst=next_[i][p]->bytes.get()+h*newPitch_*w;
            std::memcpy(dst,src,w*active_);
            if (p==5 && h==7 && fault==Fault::Copy) dst[w*active_-1]^=1;
            if (p==5 && h==7 && fault==Fault::Padding) dst[w*active_]=poison;
            if (std::memcmp(dst,src,w*active_)!=0) return false;
            stats_.checked+=w*active_;
        }
    }
    return exact(next_[i],i,newPitch_,false);
}

bool Fixture::exclusive(const Layer& layer) {
    return std::all_of(layer.begin(),layer.end(),[](const Ref& p){ return !p || p.use_count()==1; });
}

bool Fixture::release(Layer& layer, unsigned i, bool old, bool transferred) {
    if (!exclusive(layer)) return false;
    std::array<std::weak_ptr<Plane>,6> proof;
    for (unsigned p=0;p<6;++p) {
        if (!layer[p]) {
            // Only a cancelled allocation can have confirmed never-started planes.
            require(!old && !transferred && staged_[i]);
            ++stats_.nonstarts;
        }
        proof[p]=layer[p];
    }
    for (auto& p : layer) p.reset();
    for (const auto& w : proof) require(w.expired());
    // All six extents were destroyed synchronously or proved never started.
    // Trial uses logical rows at full pitch. Only stats_.checked represents
    // bytes actually compared here, and the receipt never escapes this fixture.
    const Release ack{old ? first_.binding : follow_.binding,i,63,transferred ? last_+1 : 0,
                      true,true,true};
    require(trial_.release(follow_,ack));
    if (!old) staged_[i]=false;
    ++stats_.releases;
    reconcile();
    return true;
}

void Fixture::reconcile() const {
    require(stats_.live*scale==trial_.owned()+cold::chat &&
            stats_.live*scale<=trial_.chargedKV() && !trial_.authority());
}

Result Fixture::read(const Snapshot& s, Hook* hook) const {
    std::shared_lock<std::shared_mutex> pin(lane_,std::try_to_lock);
    if (!pin) return Result::Busy;
    {
        std::lock_guard<std::mutex> guard(control_);
        if (revoked_ || !valid(s,state_==Result::Old ? first_ : follow_)) return Result::Denied;
        if (state_==Result::Empty) return Result::Empty;
    }
    if (hook) hook->pause(Point::Reading,0);
    const bool old = state_==Result::Old;
    for (unsigned i=0;i<layers;++i)
        require(exact(old ? old_[i] : next_[i],i,old ? oldPitch_ : newPitch_,old));
    std::lock_guard<std::mutex> guard(control_);
    return revoked_ ? Result::Denied : state_;
}

bool Fixture::cancel(const Snapshot& s) {
    std::lock_guard<std::mutex> guard(control_);
    if (!activeMove_ || !valid(s,follow_) || cancelled_ || revoked_) return false;
    cancelled_=true;
    return true;
}
bool Fixture::revoke(const Snapshot& s) {
    std::lock_guard<std::mutex> guard(control_);
    if (revoked_ || !valid(s,follow_)) return false;
    revoked_=true;
    return true;
}

Result Fixture::migrate(const Snapshot& s, Fault fault, unsigned at, Hook* hook) {
    std::unique_lock<std::shared_mutex> lane(lane_,std::try_to_lock);
    if (!lane) return Result::Busy;
    {
        std::lock_guard<std::mutex> guard(control_);
        if (revoked_ || spent_ || state_!=Result::Old || !valid(s,follow_) ||
            (fault!=Fault::None && at>=layers)) return Result::Denied;
        spent_=activeMove_=true;
        auto c=trial_.compare(follow_,Path::SurrenderGrowth);
        if (c.finding==Finding::Defer) { activeMove_=false; return Result::Deferred; }
        require(c.finding==Finding::Illustration && c.pitch%scale==0 &&
                trial_.begin(follow_,Path::SurrenderGrowth,c.pitch)==Finding::Illustration);
        newPitch_=c.pitch/scale;
        state_=Result::Empty; // fail closed even on an unexpected invariant exception
    }
    for (unsigned i=0;i<layers;++i) {
        {
            std::lock_guard<std::mutex> guard(control_);
            if (revoked_ || cancelled_) return fail();
            stats_.before[i]=stats_.live;
            require(trial_.stage(follow_,i));
            staged_[i]=true;
        }
        const auto current = i==at ? fault : Fault::None;
        try { allocate(next_[i],i,newPitch_,false,current); }
        catch (const std::bad_alloc&) {
            std::lock_guard<std::mutex> guard(control_);
            return fail();
        }
        stats_.overlap[i]=stats_.live;
        reconcile();
        const bool sameBytes=copy(i,current);
        if (current==Fault::Alias) alias_=old_[i][2];
        if (hook) hook->pause(Point::Copied,i);
        std::lock_guard<std::mutex> guard(control_);
        if (revoked_ || cancelled_ || !sameBytes || !release(old_[i],i,true,true)) return fail();
        lost_=true;
        stats_.after[i]=stats_.live;
    }
    if (hook) hook->pause(Point::BeforePublish,layers);
    std::lock_guard<std::mutex> guard(control_);
    if (revoked_ || cancelled_) return fail();
    require(trial_.publish(follow_));
    activeMove_=false;
    state_=Result::New;
    reconcile();
    return state_;
}

// Exclusive lane and authorization lock held. No partially migrated state can be read.
Result Fixture::fail() {
    trial_.cancel();
    activeMove_=false;
    // Settle the only possible partially allocated layer before reconciling
    // any other ownership. Its complete six-plane charge was held on entry.
    for (unsigned i=0;i<layers;++i)
        if (staged_[i] && !next_[i][5]) require(release(next_[i],i,false,false));
    if (!lost_ && !revoked_) {
        if (staged_[0]) require(release(next_[0],0,false,false));
        require(trial_.priorIntact());
        state_=Result::Old;
        return Result::Preserved;
    }
    retireLocked();
    return Result::Invalidated;
}

bool Fixture::retireLocked() {
    if (!retiring_) {
        require(trial_.retire(follow_));
        retiring_=true;
    }
    state_=Result::Empty;
    for (unsigned i=0;i<layers;++i) {
        if (old_[i][0]) release(old_[i],i,true,false);
        if (staged_[i]) release(next_[i],i,false,false);
    }
    reconcile();
    return trial_.finished();
}

bool Fixture::retire(const Snapshot& s) {
    std::unique_lock<std::shared_mutex> lane(lane_,std::try_to_lock);
    if (!lane || trial_.finished() || !valid(s,follow_)) return false;
    std::lock_guard<std::mutex> guard(control_);
    return retireLocked();
}

void Fixture::releaseTestAlias() {
    std::unique_lock<std::shared_mutex> lane(lane_);
    alias_.reset();
}

Report Fixture::report() const {
    std::shared_lock<std::shared_mutex> lock(lane_);
    Report r=stats_;
    r.heldFull=trial_.owned();
    r.chargedFull=trial_.chargedKV();
    r.priorIntact=trial_.priorIntact();
    r.retired=trial_.finished();
    r.chatOK=std::all_of(chat_->bytes.get(),chat_->bytes.get()+chat_->size,
                        [](Byte b){return b==sentinel;});
    return r;
}
} // namespace osc::research::turnover
