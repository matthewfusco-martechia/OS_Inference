#include "PrefixDrain.h"
#include <atomic>
#include <cerrno>
#include <mutex>
#include <new>
#include <stdexcept>
#include <sys/mman.h>

namespace {
using Lock=std::lock_guard<std::mutex>;
std::atomic<uint64_t> lost{0}, failures{0}, unresolved{0};
bool equal(OscPrefixKey a,OscPrefixKey b) {
    return a.reader==b.reader && a.generation==b.generation && a.scope==b.scope &&
           a.serial==b.serial && a.prefix==b.prefix && a.bytes==b.bytes;
}
bool bad(const OscPrefixRecord& r) {
    return r.errors || r.createFailed || r.unmapError || r.mlx.failed || r.metal.failed;
}
}

namespace osc::drain {
struct State {
    std::mutex lock;
    OscPrefixRecord r{};
    void *base=nullptr;
    bool unsafe=false;
    explicit State(OscPrefixKey k) { r.key=k; }
    ~State() {
        // No observer retained this attempt through a successful take.
        // Aggregate, identifier-free loss counts never confer release credit.
        if (!r.taken) {
            ++lost;
            if (bad(r)) ++failures;
            if (r.mapped && !r.unmapped) ++unresolved;
        }
    }
    // Called under lock only after owner destruction or final wrapper disposal.
    void retire() noexcept {
        if (!r.mapped || !r.detached || r.mlx.live || r.metal.live ||
            unsafe || r.unmapAttempts) return;
        r.unmapAttempts=1;
        if (::munmap(base,r.bytes)==0) {
            r.unmapped=1;
            base=nullptr;
        } else {
            r.unmapError=errno;
            ++r.errors;
        }
    }
};
} // namespace osc::drain

struct OscPrefixWatch { std::shared_ptr<osc::drain::State> state; };
struct OscPrefixBorrow {
    std::shared_ptr<osc::drain::State> state;
    const void *address;
    size_t bytes;
    bool metal;
    bool result=false, wrapped=false, returned=false;
};

extern "C" OscPrefixWatch *osc_prefix_watch(OscPrefixKey k) {
    if (!k.reader || !k.generation || !k.scope || !k.serial || !k.prefix ||
        !k.bytes || k.bytes>SIZE_MAX) return nullptr;
    try { return new OscPrefixWatch{std::make_shared<osc::drain::State>(k)}; }
    catch (...) { return nullptr; }
}
extern "C" void osc_prefix_unwatch(OscPrefixWatch *w) { delete w; }
extern "C" OscPrefixLosses osc_prefix_losses() {
    return {lost.load(),failures.load(),unresolved.load()};
}

namespace {
int report(const OscPrefixWatch *w,OscPrefixKey key,OscPrefixRecord *out,bool consume) {
    if (!out) return OSC_PREFIX_INVALID;
    *out={};
    if (!w) return OSC_PREFIX_INVALID;
    auto& s=*w->state;
    Lock guard(s.lock);
    auto& r=s.r;
    if (!equal(r.key,key)) return OSC_PREFIX_INVALID;
    int status=OSC_PREFIX_PENDING;
    if (r.taken) status=OSC_PREFIX_ALREADY;
    else if (bad(r)) status=OSC_PREFIX_FAILED;
    else if (r.started && r.mapped && r.detached && r.unmapped &&
             r.unmapAttempts==1 && r.bytes==key.bytes && !r.mlx.live && !r.metal.live &&
             r.mlx.opened==r.mlx.wrapped && r.mlx.wrapped==r.mlx.callbacks &&
             r.metal.opened==r.metal.wrapped && r.metal.wrapped==r.metal.callbacks) {
        status=OSC_PREFIX_RELEASED;
        if (consume) r.taken=1;
    }
    *out=r;
    return status;
}
}
extern "C" int osc_prefix_inspect(const OscPrefixWatch *w,OscPrefixKey k,OscPrefixRecord *out) {
    return report(w,k,out,false);
}
extern "C" int osc_prefix_take(OscPrefixWatch *w,OscPrefixKey k,OscPrefixRecord *out) {
    return report(w,k,out,true);
}

namespace osc::drain {
Owner::Owner(OscPrefixWatch *w,OscPrefixKey key) {
    if (!w) throw std::runtime_error("Missing prefix witness");
    Lock guard(w->state->lock);
    auto& r=w->state->r;
    if (!equal(r.key,key) || r.started) throw std::runtime_error("Stale prefix witness");
    r.started=1;
    state_=w->state;
}
void Owner::plan(size_t bytes) {
    Lock guard(state_->lock);
    auto& r=state_->r;
    if (!bytes || bytes!=r.key.bytes || r.bytes) throw std::runtime_error("Wrong prefix charge");
    r.bytes=bytes;
}
void Owner::mapped(void *address) noexcept {
    Lock guard(state_->lock);
    state_->base=address;
    state_->r.mapped=1;
}
void Owner::mapFailed(int error) noexcept {
    Lock guard(state_->lock);
    state_->r.mapError=error;
}
Owner::~Owner() {
    if (!state_) return;
    Lock guard(state_->lock);
    state_->r.detached=1;
    if (!state_->r.mapped) state_->r.createFailed=1;
    state_->retire();
}
OscPrefixBorrow *Owner::borrow(bool metal,const void *data,size_t bytes) const noexcept {
    auto& s=*state_;
    Lock guard(s.lock);
    auto& r=s.r;
    const auto start=uintptr_t(s.base), p=uintptr_t(data);
    if (!r.mapped || r.detached || !data || !bytes || bytes>r.bytes ||
        p<start || p-start>r.bytes-bytes) {
        ++r.errors;
        return nullptr;
    }
    auto *t=new(std::nothrow) OscPrefixBorrow{state_,data,bytes,metal};
    if (!t) { ++r.errors; return nullptr; }
    auto& h=metal?r.metal:r.mlx;
    ++h.opened;
    ++h.live;
    return t;
}
} // namespace osc::drain

extern "C" void osc_prefix_wrapped(OscPrefixBorrow *t,bool success) {
    if (!t) return;
    auto& s=*t->state;
    Lock guard(s.lock);
    auto& h=t->metal?s.r.metal:s.r.mlx;
    if (t->result) { ++s.r.errors; return; }
    t->result=true;
    t->wrapped=success;
    if (success) ++h.wrapped;
    else ++h.failed;
}

namespace {
void finalizer(OscPrefixBorrow *t,bool metal,const void *address,size_t bytes) noexcept {
    if (!t) return;
    auto& s=*t->state;
    Lock guard(s.lock);
    if (t->metal!=metal || t->returned || address!=t->address || bytes!=t->bytes) {
        ++s.r.errors;
        return;
    }
    t->returned=true;
    auto& h=metal?s.r.metal:s.r.mlx;
    ++h.callbacks;
}
}
extern "C" void osc_prefix_return_mlx(OscPrefixBorrow *t) {
    if (t) finalizer(t,false,t->address,t->bytes);
}
void osc::drain::returned(OscPrefixBorrow *t,const void *address,size_t bytes) noexcept {
    finalizer(t,true,address,bytes);
}

extern "C" void osc_prefix_dispose(OscPrefixBorrow *t) {
    if (!t) return;
    {
        auto& s=*t->state;
        Lock guard(s.lock);
        auto& h=t->metal?s.r.metal:s.r.mlx;
        // A successful no-copy constructor owes exactly one real callback.
        // An absent result is ambiguous, unlike an explicit nil constructor.
        if (!t->result || (t->wrapped && !t->returned)) {
            ++s.r.errors;
            s.unsafe=true;
        }
        --h.live;
        s.retire();
    }
    delete t;
}
