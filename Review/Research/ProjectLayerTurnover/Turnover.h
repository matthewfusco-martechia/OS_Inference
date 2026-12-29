#pragma once
#include "Transition.h"

#include <array>
#include <memory>
#include <mutex>
#include <shared_mutex>

namespace osc::research::turnover {
using namespace transition;
constexpr unsigned scale = 512;
using Byte = unsigned char;

enum class Result { Old, New, Busy, Denied, Deferred, Preserved, Invalidated, Empty };
enum class Fault { None, PartialAllocation, Copy, Padding, Alias };
enum class Point { Reading, Copied, BeforePublish };
struct Hook {
    virtual void pause(Point, unsigned) noexcept = 0;
    virtual ~Hook() = default;
};

// Only synthetic byte counters, never a buffer, pointer, iterator or view.
struct Report {
    Bytes live{}, peak{}, allocated{}, destroyed{}, checked{}, releases{}, nonstarts{};
    std::array<Bytes,layers> before{}, overlap{}, after{};
    Bytes heldFull{}, chargedFull{};
    bool chatOK{}, priorIntact{}, retired{};
};

class Fixture final {
public:
    Fixture(const cold::Request&, const cold::Scenario&, Limits);
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    // The request stamps come from the test host. Neither class grants access
    // to any other reader or live engine. Concurrent reads never export aliases.
    Result read(const Snapshot&, Hook* = nullptr) const;
    Result migrate(const Snapshot&, Fault = Fault::None, unsigned at = 0, Hook* = nullptr);
    bool cancel(const Snapshot&);
    bool revoke(const Snapshot&);
    bool retire(const Snapshot&);
    Report report() const;
    // Simulate a real non-reader owner holding an additional CPU reference.
    // This test-only operation can drop that owner but never alter the ledger.
    void releaseTestAlias();

private:
    struct Plane {
        Report& stats;
        Bytes size;
        std::unique_ptr<Byte[]> bytes;
        Plane(Report&, Bytes, Bytes);
        ~Plane();
    };
    using Ref = std::shared_ptr<Plane>;
    using Layer = std::array<Ref,6>;
    using Bank = std::array<Layer,layers>;
    using Stamp = cold::Binding;

    mutable std::shared_mutex lane_;
    mutable std::mutex control_;
    Trial trial_;
    Report stats_{};
    Ref chat_, alias_;
    Bank old_{}, next_{};
    std::array<bool,layers> staged_{};
    Snapshot first_, follow_;
    unsigned active_, last_, oldPitch_{}, newPitch_{};
    Bytes expires_;
    Result state_ = Result::Empty;
    bool activeMove_{}, spent_{}, cancelled_{}, revoked_{}, lost_{}, retiring_{};

    static bool same(const Stamp&, const Stamp&);
    bool valid(const Snapshot&, const Snapshot&) const;
    static bool exclusive(const Layer&);
    static unsigned width(unsigned);
    void allocate(Layer&, unsigned, unsigned, bool, Fault);
    bool exact(const Layer&, unsigned, unsigned, bool) const;
    bool copy(unsigned, Fault);
    bool release(Layer&, unsigned, bool, bool);
    bool retireLocked();
    Result fail();
    void reconcile() const;
};
} // namespace osc::research::turnover
