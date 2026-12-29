#pragma once
#include "OscillaEngine.h"
#include "WarmRing.h"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace oscilla::bindings {

// Synchronous call identity only. No global lease table, no owning KV
// reference and no pointer exposed through the C ABI or the active inbox.
struct Key {
    const void *backend, *model, *bridge, *call;
    const OscProjectView *planes;
    uint32_t count, rows, pitch;
    bool valid() const noexcept {
        return backend && model && bridge && call && planes &&
               ((count == 8192 && rows == 6144 && pitch == 6144) ||
                (count == 32704 && rows == 30660 && pitch == 30720));
    }
    bool same(const Key& k) const noexcept {
        return backend == k.backend && model == k.model && bridge == k.bridge &&
               call == k.call && planes == k.planes && count == k.count &&
               rows == k.rows && pitch == k.pitch;
    }
};

inline void ensure(bool condition) {
    if (!condition) throw std::logic_error("Unsafe public binding transition");
}

struct Storage {
    virtual ~Storage() = default;
    virtual size_t size() const noexcept = 0;
};
using Ticket = std::unique_ptr<Storage>;
constexpr size_t planesPerPrefix = 40*6;

// Only the existing read-only public wrappers enter this container. All
// private buffers still follow the ordinary finish/recreate path. Inspection
// must report the actual backing addresses and lengths of the wrappers.
template<class Buffer>
class Public final : public Storage {
    const Key key;
    const std::vector<Buffer>* const origin;
    const void *const base;
    std::vector<Buffer> values;

    Public(const Key& k, const std::vector<Buffer>& actual)
        : key(k), origin(&actual), base(k.planes[0].data) {}

    template<class View>
    void validate(const std::vector<Buffer>& src, View view) const {
        ensure(src.size() == planesPerPrefix && base);
        auto address = reinterpret_cast<uintptr_t>(base);
        ensure(address % 16384 == 0);
        for (size_t i = 0; i < planesPerPrefix; ++i) {
            const auto expected = key.planes[i];
            const auto wrapped = view(src[i]);
            const size_t length = 8ull * key.pitch * (i%3 ? 4 : 64);
            ensure(reinterpret_cast<uintptr_t>(expected.data) == address &&
                   expected.data == wrapped.data && expected.bytes == length &&
                   wrapped.bytes == length && address <= UINTPTR_MAX - length);
            address += length;
        }
    }
public:
    size_t size() const noexcept override { return values.size(); }

    template<class View>
    static Ticket detach(const Key& k, std::vector<Buffer>& active, bool idle, View view) {
        ensure(idle && k.valid());
        std::unique_ptr<Public> hold(new Public(k,active));
        hold->validate(active,view);
        active.swap(hold->values);
        return hold;
    }

    template<class View>
    static void attach(Ticket ticket, const Key& k, std::vector<Buffer>& active, bool idle, View view) {
        // Consume on entry even on mismatch. No in-place partial restoration.
        auto *hold = dynamic_cast<Public*>(ticket.get());
        ensure(hold && idle && k.valid() && hold->origin == &active && active.empty() && hold->key.same(k));
        hold->validate(hold->values,view);
        active.swap(hold->values);
    }
};

// Both arms time the actual finish and subsequent begin. Only one depth-one,
// fully consumed initial segment may hold bindings. A failed callback or a
// throw destroys the local owner before the Swift backing lifetime ends.
class Window final {
    OscDynamicContext& trace;
    Ticket held;
public:
    explicit Window(OscDynamicContext& t) : trace(t) {
        ensure(t.uptime_ns && t.suspend_public <= 1 &&
               (!t.suspend_public || (t.recheck && t.depth == 1)) &&
               !t.release_start_ns && !t.release_end_ns &&
               !t.rebind_start_ns && !t.rebind_end_ns && !t.saved_planes && !t.restored_planes);
    }
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    template<class Suspend>
    void release(uint32_t request, uint32_t emitted, uint32_t limit, uint32_t queued, Suspend suspend) {
        ensure(trace.depth == 1 && trace.recheck == 1 && request == emitted &&
               emitted > 1 && emitted < limit && queued == emitted-1 &&
               trace.initial.submitted == queued && trace.initial.waited == queued &&
               trace.initial.max_inflight == 1 && !trace.release_start_ns && !held);
        trace.release_start_ns = trace.uptime_ns();
        if (trace.suspend_public) {
            held = suspend();
            ensure(held && held->size() == planesPerPrefix);
            trace.saved_planes = static_cast<uint32_t>(held->size());
        }
    }
    void drained() {
        ensure(trace.release_start_ns && !trace.release_end_ns);
        trace.release_end_ns = trace.uptime_ns();
    }
    template<class Begin>
    void begin(bool initial, uint32_t anchor, Begin& start) {
        if (initial || !trace.release_start_ns) {
            ensure(!held && !trace.release_start_ns);
            ensure(start(anchor,Ticket{}) == 0);
            return;
        }
        ensure(trace.release_end_ns && !trace.rebind_start_ns && bool(held) == bool(trace.suspend_public));
        trace.rebind_start_ns = trace.uptime_ns();
        const auto count = start(anchor,std::move(held));
        ensure(count == trace.saved_planes);
        trace.rebind_end_ns = trace.uptime_ns();
        trace.restored_planes = static_cast<uint32_t>(count);
    }
};

} // namespace oscilla::bindings
