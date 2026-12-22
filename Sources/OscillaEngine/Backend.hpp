#pragma once
#include "OscillaEngine.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace oscilla {
inline void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Mapping {
    void *address;
    size_t length, size;
    explicit Mapping(const char *path);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

struct Tensor {
    std::string name;
    size_t shard, offset;
    uint32_t rows, columns;
    bool packed;
};

struct Checkpoint {
    OscConfig config{};
    std::vector<std::unique_ptr<Mapping>> files;
    std::vector<Tensor> tensors;
};
Checkpoint readCheckpoint(const char *path);

// One backend per session. The two queued steps use GPU feedback between steps.
// finish() waits for every outstanding write, including on early stop or errors.
class Backend {
public:
    virtual ~Backend() = default;
    virtual void setYarn(const float *frequencies) = 0;
    virtual void begin(const OscBuffer *kv, uint32_t capacity, uint32_t first, bool packed) = 0;
    virtual void submit(uint32_t position, uint32_t step) = 0;
    virtual uint32_t wait(uint32_t step) = 0;
    virtual void finish() = 0;
};
std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *source);
} // namespace oscilla
