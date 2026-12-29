#pragma once
// CPU-only stand-in installed in a temporary include tree. This stand-in
// deliberately exposes the same surface used by TensorCustody.cpp.
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>

namespace mlx::core {
inline std::atomic<uint32_t> allocations{0}, highWater{0};
enum Kind { uint32, bfloat16 };
struct Storage {
    unsigned char *ptr;
    explicit Storage(size_t size)
        :ptr(static_cast<unsigned char*>(::operator new(size,std::align_val_t{16384}))) {
        ++allocations;
        if (allocations>highWater) highWater.store(allocations);
    }
    ~Storage() {
        ::operator delete(ptr,std::align_val_t{16384});
        --allocations;
    }
    Storage(const Storage&)=delete;
};
struct array {
    struct Buffer {
        const void *address;
        const void *ptr() const { return address; }
    };
    struct Data {
        std::shared_ptr<Storage> memory;
        bool owned=true;
        bool is_owned() const { return owned; }
        Buffer buffer() const { return {memory.get()}; }
    };
    struct Descriptor {
        std::shared_ptr<Data> storage;
        size_t length=0;
        Kind type=uint32;
        int words=0, step=1, offsetBytes=0;
        bool ready=true;
    };
    std::shared_ptr<Descriptor> d;
    uintptr_t id() const { return reinterpret_cast<uintptr_t>(d.get()); }
    bool is_available() const { return d->ready; }
    size_t ndim() const { return 4; }
    int offset() const { return d->offsetBytes; }
    Kind dtype() const { return d->type; }
    int shape(int i) const { return i==0?1:i==1?8:i==2?512:d->words; }
    int strides(int i) const { return i==0?4096*d->words:i==1?512*d->words:i==2?d->words:d->step; }
    size_t data_size() const { return size_t(4096*d->words); }
    size_t nbytes() const { return data_size()*(dtype()==uint32?4:2); }
    const std::shared_ptr<Data>& data_shared_ptr() const { return d->storage; }
    Buffer buffer() const { return d->storage->buffer(); }
    size_t buffer_size() const { return d->length; }
    template<class T> const T* data() const {
        return reinterpret_cast<const T*>(d->storage->memory->ptr+d->offsetBytes);
    }
};
} // namespace mlx::core
struct mlx_array { void *ctx=nullptr; };
inline mlx::core::array& mlx_array_get_(mlx_array a) {
    return *static_cast<mlx::core::array*>(a.ctx);
}
