#pragma once
#if !defined(OS_PROJECT_TENSOR_CUSTODY) || OS_PROJECT_TENSOR_CUSTODY != 1
#error "Only for the isolated tensor custody experiment"
#endif
#include "CreatorOwner.h"
#include <mlx/c/private/array.h>

namespace osc::research::tensor {
using custody::Presented;
using custody::History;

// Handle arrays and supplied native ranges are borrowed synchronously.
// Never import a naked address as an ownership token.
struct Range { const void *data{}; size_t bytes{}; };
struct Book;
class Wrapper final {
    friend class Hold;
    const std::shared_ptr<Book> book_;
    const unsigned plane_;
    Wrapper(std::shared_ptr<Book>,unsigned) noexcept;
public:
    Wrapper(const Wrapper&)=delete;
    Wrapper& operator=(const Wrapper&)=delete;
    // Sender records the actual constructor result. The Metal deallocator
    // captures a strong Wrapper only, never a reader, bridge or ledger.
    [[nodiscard]] bool wrapped(bool success) noexcept;
    void returned(const void *base,size_t bytes) noexcept;
    ~Wrapper();
};

// Only poll() drops this guard's own strong references. No condition
// represents allocator retirement, a private-credit receipt or a grant.
enum class State { Empty, Writing, Sealed, MetalPending, ViewsPending,
                   ArraysPending, LocalDrop, Quarantine };
class Hold final {
    OscPrefixBridge& bridge_;
    History& history_;
    std::shared_ptr<Book> book_;
    State state_=State::Empty;
    bool bad() noexcept;
    bool confirm(const mlx_array*,size_t) noexcept;
public:
    Hold(OscPrefixBridge& b,History& h) noexcept :bridge_(b),history_(h) {}
    Hold(const Hold&)=delete;
    Hold& operator=(const Hold&)=delete;
    [[nodiscard]] State state() const noexcept;
    // Existing independent branch/content or authority checks must explicitly
    // quarantine this holder on failure and stop the parent gate separately.
    void invalidate() noexcept { bad(); }
    // Before the private native call, after MLX evaluation and successful
    // real admission. Native writes are allowed solely in the Writing phase.
    [[nodiscard]] bool start(OscLiveTicket,const mlx_array*,size_t,const Range*,size_t) noexcept;
    [[nodiscard]] std::shared_ptr<Wrapper> borrow(unsigned,Range) noexcept;
    // Only after successful native return and drain. The immutable MLX
    // snapshots must still reference the exact same evaluated descriptors.
    [[nodiscard]] bool seal(const mlx_array*,size_t,bool nativeFinished) noexcept;
    // Compare the actual current branch and fill the existing owner ABI. The
    // caller supplies its own freshly authenticated grants and slot fields.
    [[nodiscard]] bool present(Presented&,const mlx_array*,size_t) noexcept;
    // Re-observe immediately before the separately authorized detach.
    [[nodiscard]] bool detach(Presented&,const mlx_array*,size_t,
                              const width::Snapshot&,const OscLiveHeld&) noexcept;
    [[nodiscard]] State poll() noexcept;
};
} // namespace osc::research::tensor
