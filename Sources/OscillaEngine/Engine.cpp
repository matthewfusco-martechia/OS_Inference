#include "Backend.hpp"
#ifdef OS_PROJECT_DYNAMIC
#include "DynamicDecode.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace oscilla;

Mapping::Mapping(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "Cannot open weights");
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 10 || st.st_size > INT64_C(8589869056)) {
        close(fd);
        throw std::runtime_error("Invalid shard or exceeds the MLX word view limit");
    }
    size = size_t(st.st_size);
    device = uint64_t(st.st_dev);
    inode = uint64_t(st.st_ino);
    size_t page = size_t(getpagesize());
    length = (size + page - 1) / page * page;
    address = mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    require(address != MAP_FAILED, "Cannot map weights");
}
Mapping::~Mapping() { munmap(address, length); }

struct OscModel {
    Checkpoint weights;
    std::unique_ptr<Backend> gpu;
    std::vector<uint32_t> prefix;
    bool projectPrepared = false, projectDecoding = false, yarnSet = false;
#ifdef OS_PROJECT_DYNAMIC
    bool dynamicSession = false;
#endif
};
static thread_local std::string error;

void oscilla::setProjectError(const std::exception& e) { error = e.what(); }

bool osc_prepare_project(OscModel *m) {
    try {
        require(m && m->prefix.empty() && !m->projectDecoding && !m->projectPrepared,
                "Expected an unused project session");
        const auto& c = m->weights.config;
        require(c.layers == 40 && c.heads == 40 && c.kv_heads == 8 &&
                c.hidden == 5120 && c.intermediate == 17408 && c.yarn_factor == 4,
                "Expected extended Qwen3-14B for project reuse");
        m->gpu->prepareProject();
        m->projectPrepared = true;
        return true;
    } catch (const std::exception& e) {
        setProjectError(e);
        return false;
    }
}

bool osc_project_matches_source(const OscModel *m, size_t shard,
                                uint64_t device, uint64_t inode, uint64_t bytes) {
    if (!m || !m->projectPrepared || shard >= m->weights.files.size()) return false;
    const auto& file = m->weights.files[shard];
    return file && file->device == device && file->inode == inode && file->size == bytes;
}

bool osc_project_admit_chat(const OscModel *m, const char *owner, const char *scope,
                            size_t background, size_t width, size_t completed,
                            size_t *last, size_t chat, size_t limit, bool cancelled) {
    if (!m || !m->projectPrepared || m->projectDecoding || cancelled || !owner || !*owner ||
        !scope || std::strcmp(owner, scope) != 0 || !last || chat == 0 || chat > 2048 ||
        limit == 0 || limit > 256 || background <= 2048 || background >= m->weights.config.context)
        return false;
    const size_t positions = background - 1;
    const size_t chunks = (positions + 2047) / 2048;
    if (width != (positions + chunks - 1) / chunks || *last >= completed ||
        completed > positions || (completed != positions && completed % width != 0)) return false;
    *last = completed;
    return true;
}

OscModel *osc_open(const char *directory, const char *kernels) {
    try {
        require(directory && kernels, "Missing model directory or kernels");
        auto m = std::make_unique<OscModel>();
        m->weights = readCheckpoint(directory);
        m->gpu = makeMetal(m->weights, kernels);
        return m.release();
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}
const char *osc_error() { return error.c_str(); }
void osc_close(OscModel *m) { delete m; }
OscConfig osc_config(const OscModel *m) { return m->weights.config; }
bool osc_set_yarn(OscModel *m, const float *freqs, size_t count) {
    try {
        require(m && m->weights.config.yarn_factor > 1 && freqs && count == 64 &&
                m->prefix.empty() && !m->projectDecoding && !(m->projectPrepared && m->yarnSet) &&
                std::all_of(freqs, freqs + count, [](float f) {
                    return f > 0 && std::isfinite(f);
                }), "Invalid YaRN frequency table");
        m->gpu->setYarn(freqs);
        m->yarnSet = true;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}
size_t osc_shard_count(const OscModel *m) { return m->weights.files.size(); }
OscBuffer osc_shard(const OscModel *m, size_t i) {
    if (i >= osc_shard_count(m)) return {};
    auto& file = *m->weights.files[i];
    return {file.address, file.length};
}
size_t osc_tensor_count(const OscModel *m) { return m->weights.tensors.size(); }
OscTensor osc_tensor(const OscModel *m, size_t i) {
    if (i >= osc_tensor_count(m)) return {};
    auto& t = m->weights.tensors[i];
    return {t.name.c_str(), t.shard, t.offset, t.rows, t.columns, t.packed};
}

void osc_reset(OscModel *m) { m->prefix.clear(); }
size_t osc_reusable(const OscModel *m, const uint32_t *prompt, size_t count) {
    if (!prompt || !count) return 0;
    // Always evaluate the final prompt token to recover its logits.
    size_t limit = std::min(count - 1, m->prefix.size());
    return std::mismatch(m->prefix.begin(), m->prefix.begin() + limit, prompt).first - m->prefix.begin();
}

static bool generate(OscModel *m, const uint32_t *prompt, size_t count,
                     const OscBuffer *kv, size_t kvCount, uint32_t capacity,
                     uint32_t first, uint32_t limit, OscEmit emit, void *context,
                     const ProjectKV *project) {
    try {
        require(m && prompt && count && limit && emit, "Missing generation input");
        auto c = m->weights.config;
        const size_t reused = project ? project->length : 0;
        require(capacity <= 262144 && reused < count && count - reused <= capacity &&
                limit <= capacity - (count - reused) &&
                count + limit <= c.context, "Request exceeds the cache or model context");
        const bool packed = kvCount == 6 * c.layers;
        require(!project || (packed && m->prefix.empty()), "Expected a dedicated affine4 session");
        require(kv && (packed || kvCount == 2 * c.layers), "Unexpected KV buffer count");
        const size_t rows = size_t(c.kv_heads) * capacity;
        for (size_t i = 0; i < kvCount; ++i) {
            const size_t rowBytes = packed ? (i % 3 == 0 ? 64 : 4) : 256;
            require(kv[i].data && kv[i].bytes == rows * rowBytes, "Invalid cache extent");
        }
        require(first < c.vocab && std::all_of(prompt, prompt + count,
                [c](uint32_t t) { return t < c.vocab; }), "Token outside vocabulary");
        if (!project) m->prefix.assign(prompt, prompt + count);
#ifdef OS_PROJECT_COMBINED
        uint32_t start = uint32_t(count), steps = limit - 1;
        if (project && project->resumeRows) {
            // The first segment drained after exactly 8 or 20 predictions.
            // Its last prediction is the new seed, never a second callback.
            require((project->resumeRows == 7 || project->resumeRows == 19) && limit == 64,
                    "Invalid combined continuation");
            start += project->resumeRows;
            steps -= project->resumeRows;
        } else
#endif
        if (!emit(context, first) || limit == 1) return true;
        auto& gpu = *m->gpu;
        gpu.begin(kv, capacity, first, packed, project);
        uint32_t queued = 0, previous = first;
#ifdef OS_PROJECT_COMBINED
        for (uint32_t i = 0; i < steps; ++i) {
            while (queued < steps && queued < i + 2) {
                gpu.submit(start + queued, queued);
#else
        for (uint32_t i = 0; i < limit - 1; ++i) {
            while (queued < limit - 1 && queued < i + 2) {
                gpu.submit(uint32_t(count) + queued, queued);
#endif
                ++queued;
            }
            uint32_t token = gpu.wait(i);
            require(token < c.vocab, "Invalid greedy token");
            // The prediction itself has no cache row until the next step consumes it.
            if (!project) m->prefix.push_back(previous);
            previous = token;
            if (!emit(context, token)) break;
        }
        gpu.finish();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        if (m) {
            m->prefix.clear();
            try { m->gpu->finish(); } catch (...) {}
        }
        return false;
    }
}

bool osc_generate(OscModel *m, const uint32_t *prompt, size_t count,
                  const OscBuffer *kv, size_t kvCount, uint32_t capacity,
                  uint32_t first, uint32_t limit, OscEmit emit, void *context) {
    if (m && m->projectPrepared) {
        error = "Use the dedicated project route on this model";
        return false;
    }
    return generate(m, prompt, count, kv, kvCount, capacity, first, limit, emit, context, nullptr);
}

bool oscilla::projectDecode(OscModel *m, const ProjectKV& prefix, const uint32_t *prompt,
                            size_t count, const OscBuffer *kv, size_t kvCount, uint32_t capacity,
                            uint32_t first, uint32_t limit, OscEmit emit, void *context) {
    // Reject callbacks that try to reenter before touching the GPU or the
    // outer request's command ring. A normal request drains before return.
    if (!m || !m->projectPrepared || m->projectDecoding) {
        error = "Project decoder is unavailable";
        return false;
    }
    m->projectDecoding = true;
    struct Reset {
        OscModel *model;
        ~Reset() { model->projectDecoding = false; }
    } reset{m};
    return generate(m, prompt, count, kv, kvCount, capacity, first, limit, emit, context, &prefix);
}

#ifdef OS_PROJECT_DYNAMIC
bool oscilla::dynamicDecode(OscModel *m, const ProjectKV& prefix, const uint32_t *prompt,
                            size_t count, const OscBuffer *kv, size_t kvCount, uint32_t capacity,
                            uint32_t first, uint32_t limit, OscEmit emit, OscDynamicContext *input,
                            bool (*pending)(void *, uint32_t),
                            bool (*after)(void *, uint32_t, uint32_t, bool)) {
    try {
#ifdef OS_PROJECT_WARM
        void *context = input ? input->receiver : nullptr;
#else
        void *context = input;
#endif
        require(m && m->projectPrepared && !m->projectDecoding && !m->dynamicSession &&
                m->prefix.empty() && prompt && count && kv && emit && context && pending && after,
                "Invalid dynamic session");
        const auto& c = m->weights.config;
        require(count < c.context && limit && limit <= 256 && limit <= c.context - count &&
                prefix.length < count && kvCount == 6 * c.layers &&
                capacity == (count + limit - prefix.length + 511) / 512 * 512 &&
                std::all_of(prompt, prompt + count, [&](uint32_t id) { return id < c.vocab; }),
                "Invalid dynamic continuation bounds");
        for (size_t i = 0; i < kvCount; ++i)
            require(kv[i].data && kv[i].bytes == size_t(c.kv_heads) * capacity * (i % 3 == 0 ? 64 : 4),
                    "Invalid dynamic suffix");
        auto& gpu = *m->gpu;
        auto begin = [&](uint32_t anchor) { gpu.begin(kv, capacity, anchor, true, &prefix); };
        return dynamic::run(gpu, m->dynamicSession, m->projectDecoding, uint32_t(count), first, limit,
                            c.vocab, begin, [&](uint32_t token) { return emit(context, token); },
                            [&](uint32_t n) { return pending(context, n); },
                            [&](uint32_t request, uint32_t delivered, bool resume) {
                                return after(context, request, delivered, resume);
                            }
#ifdef OS_PROJECT_WARM
                            , *input
#endif
                            );
    } catch (const std::exception& e) {
        setProjectError(e);
        return false;
    }
}
#endif
