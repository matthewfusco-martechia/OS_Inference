#include "TensorCustody.h"
#include <optional>

namespace osc::research::tensor {
namespace detail {
using Array=mlx::core::array;
constexpr unsigned count=240;
enum class Mark { Empty, Offered, Wrapped, Returned, Gone };

struct Binding {
    std::optional<Array> descriptor;
    std::shared_ptr<Array::Data> backing;
    const void *buffer{},*base{};
    size_t bytes{};
    std::atomic<Mark> mark{Mark::Empty};

    // Independent checks on the live descriptor, its allocator owner and
    // the exact address used by the decoder. A newly made view of the same
    // bytes is not the same descriptor.
    bool same(const Array& a) const {
        const auto& data=a.data_shared_ptr();
        return descriptor && descriptor->id()==a.id() && data && data==backing &&
            !data.owner_before(backing) && !backing.owner_before(data) &&
            data->is_owned() && data->buffer().ptr()==buffer &&
            a.buffer_size()==bytes && a.data<uint8_t>()==base;
    }
};

bool geometry(const Array& a,unsigned i,bool keys) {
    const bool codes=i%3==0;
    const unsigned words=codes?16:(keys && i%6<3?4:2);
    const unsigned bytes=8*512*words*(codes?4:2);
    return a.id() && a.is_available() && a.ndim()==4 && a.offset()==0 &&
        a.dtype()==(codes?mlx::core::uint32:mlx::core::bfloat16) &&
        a.shape(0)==1 && a.shape(1)==8 && a.shape(2)==512 && a.shape(3)==int(words) &&
        a.strides(1)==int(512*words) && a.strides(2)==int(words) && a.strides(3)==1 &&
        a.data_size()==8*512*words && a.nbytes()==bytes &&
        a.data_shared_ptr() && a.data_shared_ptr()->is_owned() && a.buffer().ptr() &&
        a.buffer_size()==bytes;
}

template<class A>
bool owner(const std::shared_ptr<A>& a,const std::shared_ptr<Book>& b) {
    return a && b && !a.owner_before(b) && !b.owner_before(a);
}
}
using namespace detail;

struct Book final {
    std::array<Binding,count> planes{};
    std::atomic<bool> invalid{false};
    OscLiveTicket ticket{};
    uint64_t row{};
    bool offered=false;
    bool move(unsigned i,Mark expected,Mark next) noexcept {
        if (invalid.load() || !planes[i].mark.compare_exchange_strong(expected,next)) {
            invalid.store(true);
            return false;
        }
        return true;
    }
};

Wrapper::Wrapper(std::shared_ptr<Book> b,unsigned i) noexcept :book_(std::move(b)),plane_(i) {}
bool Wrapper::wrapped(bool success) noexcept {
    if (!success) book_->invalid.store(true);
    return book_->move(plane_,Mark::Offered,Mark::Wrapped);
}
void Wrapper::returned(const void *p,size_t bytes) noexcept {
    const auto& expected=book_->planes[plane_];
    if (p!=expected.base || bytes!=expected.bytes) book_->invalid.store(true);
    book_->move(plane_,Mark::Wrapped,Mark::Returned);
}
Wrapper::~Wrapper() {
    book_->move(plane_,Mark::Returned,Mark::Gone);
}

bool Hold::bad() noexcept {
    if (book_) book_->invalid.store(true);
    state_=State::Quarantine;
    return false;
}
State Hold::state() const noexcept {
    return (book_ && book_->invalid.load()) || history_.quarantined()?State::Quarantine:state_;
}

bool Hold::start(OscLiveTicket t,const mlx_array *handles,size_t n,
                 const Range *ranges,size_t m) noexcept {
    if (state()!=State::Empty || !handles || !ranges || n!=count || m!=count) return bad();
    const auto& change=bridge_.gate()->pending();
    const auto& child=change.child;
    const auto& job=child.grant.approved;
    const auto& id=job.id;
    const bool keys=id.execution==width::narrow && id.source==width::sharedKeys;
    const uint64_t row=keys?48640:46080;
    if ((!keys && !(id.execution==width::original && id.source==width::combined)) ||
        !t.serial || t.prefix || t.serial!=child.serial || t.tail!=child.assets.tail ||
        t.reader!=id.reader || t.generation!=id.generation || t.scope!=id.scope ||
        change.serial!=t.serial || change.after.chat.id || child.active || child.kv!=512*row ||
        job.work!=OSC_KV_CHAT || job.tokens!=160 || job.limit!=64 || job.sharedRows ||
        job.slot!=2 || !child.grant.authorized || !osc_live_current(bridge_.gate(),t)) return bad();

    try {
        book_=std::make_shared<Book>();
        book_->ticket=t;
        book_->row=row;
        for (unsigned i=0;i<count;++i) {
            if (!handles[i].ctx) return bad();
            const auto& a=mlx_array_get_(handles[i]);
            if (!geometry(a,i,keys)) return bad();
            auto& p=book_->planes[i];
            p.descriptor.emplace(a);
            p.backing=a.data_shared_ptr();
            p.buffer=a.buffer().ptr();
            p.base=a.data<uint8_t>();
            p.bytes=a.nbytes();
            const uintptr_t address=reinterpret_cast<uintptr_t>(p.base);
            if (!address || address%16384 || address>UINTPTR_MAX-p.bytes ||
                ranges[i].data!=p.base || ranges[i].bytes!=p.bytes || !p.same(a)) return bad();
            for (unsigned j=0;j<i;++j) {
                const auto& q=book_->planes[j];
                const uintptr_t other=reinterpret_cast<uintptr_t>(q.base);
                if (q.buffer==p.buffer || (address<other+q.bytes && other<address+p.bytes))
                    return bad();
            }
        }
    } catch (...) { return bad(); }
    state_=State::Writing;
    return true;
}

std::shared_ptr<Wrapper> Hold::borrow(unsigned i,Range v) noexcept {
    if (state()!=State::Writing || i>=count || book_->planes[i].base!=v.data ||
        book_->planes[i].bytes!=v.bytes || !book_->move(i,Mark::Empty,Mark::Offered)) {
        bad();
        return {};
    }
    try { return std::shared_ptr<Wrapper>(new Wrapper(book_,i)); }
    catch (...) { bad(); return {}; }
}

bool Hold::confirm(const mlx_array *handles,size_t n) noexcept {
    if (!book_ || !handles || n!=count || book_->invalid.load()) return bad();
    try {
        for (unsigned i=0;i<count;++i) {
            if (!handles[i].ctx) return bad();
            const auto& a=mlx_array_get_(handles[i]);
            const auto& p=book_->planes[i];
            if (p.mark.load()<Mark::Wrapped || !geometry(a,i,book_->row==48640) ||
                !p.same(a)) return bad();
        }
    } catch (...) { return bad(); }
    return !book_->invalid.load();
}

bool Hold::seal(const mlx_array *handles,size_t n,bool nativeFinished) noexcept {
    if (state()!=State::Writing || !nativeFinished || !confirm(handles,n) ||
        !osc_live_current(bridge_.gate(),book_->ticket)) return bad();
    state_=State::Sealed;
    return true;
}

bool Hold::present(Presented& v,const mlx_array *handles,size_t n) noexcept {
    if (state()!=State::Sealed || !confirm(handles,n) ||
        v.slot.id!=book_->ticket.tail || v.generation!=book_->ticket.generation ||
        v.serial!=book_->ticket.serial || !v.creator || !v.child || !v.child->current() ||
        v.slot.bytes!=book_->row*512 || v.slot.capacity!=512 || v.slot.shared ||
        !v.emitted || v.emitted>64 || v.slot.active!=159+v.emitted) return bad();
    if (!book_->offered) {
        if (v.owner || !v.creator->current()) return bad();
        for (const auto& p:v.planes) if (p.data || p.bytes) return bad();
        v.owner=book_;
        for (unsigned i=0;i<count;++i) {
            const auto& p=book_->planes[i];
            v.planes[i]={std::shared_ptr<const void>(book_,p.base),p.bytes};
        }
        book_->offered=true;
    }
    if (!owner(v.owner,book_) || v.owner.get()!=book_.get()) return bad();
    for (unsigned i=0;i<count;++i) {
        const auto& p=book_->planes[i];
        const auto& q=v.planes[i];
        if (!owner(q.data,book_) || q.data.get()!=p.base || q.bytes!=p.bytes) return bad();
    }
    return !book_->invalid.load();
}

bool Hold::detach(Presented& v,const mlx_array *handles,size_t n,
                  const width::Snapshot& s,const OscLiveHeld& held) noexcept {
    if (!present(v,handles,n) || !history_.detach(v,s,held)) return bad();
    // History validated the actual private detach and its pending debit.
    // The reader must now drop its branch. No call here returns any credit.
    state_=State::MetalPending;
    return true;
}

State Hold::poll() noexcept {
    if (state()==State::Quarantine || state_==State::LocalDrop) return state();
    if (state_!=State::MetalPending && state_!=State::ViewsPending && state_!=State::ArraysPending) {
        bad();
        return state();
    }
    const auto& change=bridge_.gate()->pending();
    if (!book_ || change.before.chat.id!=book_->ticket.tail || change.after.chat.id ||
        change.pendingBytes!=512*book_->row) {
        bad();
        return state();
    }
    for (const auto& p:book_->planes) if (p.mark.load()!=Mark::Gone) return state();
    // No new borrows or presentations may be made. Only the serial owner
    // mutates the inventory. Counts can postpone a drop, never prove free.
    if (book_.use_count()!=1) { state_=State::ViewsPending; return state(); }
    if (state_!=State::ArraysPending) {
        for (auto& p:book_->planes) p.descriptor.reset();
        state_=State::ArraysPending;
    }
    for (const auto& p:book_->planes) if (p.backing.use_count()!=1) return state();
    book_.reset();
    state_=State::LocalDrop;
    return state();
}
} // namespace osc::research::tensor
