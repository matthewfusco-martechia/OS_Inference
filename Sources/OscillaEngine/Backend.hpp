#pragma once
#include "OscillaEngine.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef OS_PROJECT_WARM
#include "WarmRing.h"
#endif
#ifdef OS_PROJECT_VETO
#include "BeforeCommit.hpp"
#endif

namespace oscilla {
inline void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Mapping {
    void *address;
    size_t length, size;
    uint64_t device = 0, inode = 0;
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

struct ProjectKV {
    const OscProjectView *planes;
    uint32_t capacity, length;
#ifdef OS_PROJECT_COMBINED
    uint32_t resumeRows = 0; // consumed predictions already present in the live suffix
#endif
};
void setProjectError(const std::exception& error);
bool projectDecode(OscModel *model, const ProjectKV& prefix,
                   const uint32_t *prompt, size_t count, const OscBuffer *suffix,
                   size_t kvCount, uint32_t capacity, uint32_t first, uint32_t limit,
                   OscEmit emit, void *context);
#ifdef OS_PROJECT_DYNAMIC
#ifndef OS_PROJECT_WARM
using OscDynamicContext = void;
#endif
bool dynamicDecode(OscModel *, const ProjectKV&, const uint32_t *, size_t, const OscBuffer *,
                   size_t, uint32_t, uint32_t, uint32_t, OscEmit, OscDynamicContext *,
                   bool (*)(void *, uint32_t), bool (*)(void *, uint32_t, uint32_t, bool));
#endif

// One backend per session. The two queued steps use GPU feedback between steps.
// finish() waits for every outstanding write, including on early stop or errors.
class Backend {
public:
    virtual ~Backend() = default;
    virtual void setYarn(const float *frequencies) = 0;
    virtual void prepareProject() = 0;
    virtual void begin(const OscBuffer *kv, uint32_t capacity, uint32_t first, bool packed,
                       const ProjectKV *project) = 0;
    virtual void submit(uint32_t position, uint32_t step) = 0;
#ifdef OS_PROJECT_VETO
    virtual bool submitGuarded(uint32_t position, uint32_t step, dynamic::CommitGate *) = 0;
#endif
    virtual uint32_t wait(uint32_t step) = 0;
    virtual void finish() = 0;
};
std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *source);
} // namespace oscilla
