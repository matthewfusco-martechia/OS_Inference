#include "Backend.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

using namespace oscilla;

namespace {
constexpr size_t layers = 40, planes = 6, heads = 8;
constexpr size_t rowBytes(size_t i) { return i % 3 == 0 ? 64 : 4; }
constexpr size_t layerBytes = heads * 2 * (64 + 4 + 4);

template <typename Operation>
bool checked(Operation op) {
    try {
        op();
        return true;
    } catch (const std::exception& e) {
        setProjectError(e);
        return false;
    }
}

bool validProfile(const OscModel *model) {
    if (!model) return false;
    const auto c = osc_config(model);
    return c.layers == layers && c.heads == 40 && c.kv_heads == heads &&
           c.hidden == 5120 && c.intermediate == 17408 && c.yarn_factor == 4;
}
} // namespace

// One mapping with individually page-aligned planes. At publication the
// entire mapping becomes read-only, including unused head-pitch padding.
struct OscProjectPrefix {
    const OscModel *owner;
    std::string scope;
    std::vector<uint32_t> tokens;
    uint32_t width, capacity;
    std::array<OscProjectView, layers * planes> views{};
    size_t loaded = 0; // complete layer records in chunk-major order
    bool sealed = false;
    unsigned char *base;
    size_t bytes;

    OscProjectPrefix(const OscModel *model, const char *key, const uint32_t *ids,
                     size_t count, uint32_t chunk)
        : owner(model), scope(key), tokens(ids, ids + count), width(chunk) {
        const size_t align = size_t(getpagesize()) / (heads * 4);
        capacity = uint32_t((count + align - 1) / align * align);
        bytes = capacity * layers * layerBytes;
        void *map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (map == MAP_FAILED) throw std::runtime_error("Cannot allocate project cache");
        base = static_cast<unsigned char *>(map);
        auto p = base;
        for (size_t i = 0; i < views.size(); ++i) {
            const size_t size = heads * capacity * rowBytes(i);
            views[i] = {p, size};
            p += size;
        }
    }
    OscProjectPrefix(const OscProjectPrefix&) = delete;
    OscProjectPrefix& operator=(const OscProjectPrefix&) = delete;
    ~OscProjectPrefix() { munmap(base, bytes); }

    size_t complete() const { return loaded / layers * width; }
    bool authorized(const char *key) const { return key && scope == key; }
    unsigned char *row(size_t plane, size_t head, size_t start) {
        auto p = static_cast<const unsigned char *>(views[plane].data);
        return const_cast<unsigned char *>(p) + (head * capacity + start) * rowBytes(plane);
    }
    bool overlaps(const void *data, size_t size) const {
        const auto start = uintptr_t(data), address = uintptr_t(base);
        return start < address ? size > address - start : start - address < bytes;
    }
    size_t match(const char *key, const uint32_t *ids, size_t count,
                 size_t shareable, uint32_t chunk) const {
        if (!sealed || !authorized(key) || !ids || count <= 2048 || count > 131072 ||
            chunk != width || shareable > count) return 0;
        const size_t total = count - 1, pieces = (total + 2047) / 2048;
        if ((total + pieces - 1) / pieces != width) return 0;
        const size_t limit = std::min({shareable, total, complete()});
        const size_t common = std::mismatch(tokens.begin(), tokens.begin() + limit, ids).first
                              - tokens.begin();
        return common / width * width;
    }
};

OscProjectPrefix *osc_project_create(const OscModel *model, const char *scope,
                                    const uint32_t *ids, size_t count, uint32_t width) {
    OscProjectPrefix *result = nullptr;
    checked([&] {
        require(validProfile(model) && scope && *scope && ids && width && width <= 2048 &&
                count && count % width == 0 && count < osc_config(model).context && count < 131072,
                "Invalid project prefix geometry");
        const auto vocab = osc_config(model).vocab;
        require(std::all_of(ids, ids + count, [=](uint32_t id) { return id < vocab; }),
                "Invalid project token");
        result = new OscProjectPrefix(model, scope, ids, count, width);
    });
    return result;
}

void osc_project_destroy(OscProjectPrefix *p) { delete p; }
uint32_t osc_project_capacity(const OscProjectPrefix *p) { return p ? p->capacity : 0; }
size_t osc_project_bytes(const OscProjectPrefix *p) { return p ? p->bytes : 0; }

size_t osc_project_match(const OscProjectPrefix *p, const char *scope, const uint32_t *ids,
                         size_t count, size_t shareable, uint32_t width) {
    return p ? p->match(scope, ids, count, shareable, width) : 0;
}

OscProjectView osc_project_plane(const OscProjectPrefix *p, const char *scope, size_t index) {
    if (!p || !p->authorized(scope) || index >= p->views.size() || !p->complete() ||
        p->loaded % layers) return {};
    return p->views[index];
}

bool osc_project_append(OscProjectPrefix *p, const char *scope, const OscBuffer *kv,
                        size_t count, uint32_t capacity) {
    return checked([&] {
        require(p && p->authorized(scope) && !p->sealed && p->loaded % layers == 0 &&
                p->complete() < p->tokens.size() && kv && count == p->views.size() &&
                capacity >= p->width && capacity <= 131072, "Invalid project append");
        for (size_t i = 0; i < count; ++i)
            require(kv[i].data && kv[i].bytes == heads * capacity * rowBytes(i) &&
                    !p->overlaps(kv[i].data, kv[i].bytes), "Invalid project append buffer");
        for (size_t i = 0; i < count; ++i) {
            auto src = static_cast<const unsigned char *>(kv[i].data);
            for (size_t h = 0; h < heads; ++h)
                memcpy(p->row(i, h, p->complete()), src + h * capacity * rowBytes(i),
                       p->width * rowBytes(i));
        }
        p->loaded += layers;
    });
}

bool osc_project_import(OscProjectPrefix *p, const char *scope, uint32_t chunk,
                        uint32_t layer, const void *data, size_t size) {
    return checked([&] {
        require(p && p->authorized(scope) && !p->sealed && data && size == layerBytes * p->width &&
                p->complete() < p->tokens.size() && chunk == p->loaded / layers &&
                layer == p->loaded % layers && !p->overlaps(data, size), "Invalid project import");
        auto src = static_cast<const unsigned char *>(data);
        for (size_t i = layer * planes; i < (layer + 1) * planes; ++i) {
            const size_t bytes = p->width * rowBytes(i);
            for (size_t h = 0; h < heads; ++h) {
                memcpy(p->row(i, h, p->complete()), src, bytes);
                src += bytes;
            }
        }
        ++p->loaded;
    });
}

bool osc_project_export(const OscProjectPrefix *p, const char *scope, uint32_t chunk,
                        uint32_t layer, void *data, size_t size) {
    return checked([&] {
        require(p && p->authorized(scope) && p->sealed && data && size == layerBytes * p->width &&
                chunk < p->loaded / layers && layer < layers && !p->overlaps(data, size),
                "Invalid project export");
        auto dest = static_cast<unsigned char *>(data);
        for (size_t i = layer * planes; i < (layer + 1) * planes; ++i) {
            const size_t bytes = p->width * rowBytes(i);
            auto src = static_cast<const unsigned char *>(p->views[i].data);
            for (size_t h = 0; h < heads; ++h) {
                memcpy(dest, src + (h * p->capacity + chunk * p->width) * rowBytes(i), bytes);
                dest += bytes;
            }
        }
    });
}

bool osc_project_seal(OscProjectPrefix *p, const char *scope) {
    return checked([&] {
        require(p && p->authorized(scope) && !p->sealed && p->complete(),
                "No complete project prefix to seal");
        // A missing layer invalidates its whole chunk. Never expose a single
        // byte of that chunk, even in the unused tail of a borrowed view.
        for (size_t i = 0; i < p->loaded % layers * planes; ++i)
            for (size_t h = 0; h < heads; ++h)
                memset(p->row(i, h, p->complete()), 0, p->width * rowBytes(i));
        p->loaded -= p->loaded % layers;
        p->tokens.resize(p->complete());
        require(mprotect(p->base, p->bytes, PROT_READ) == 0, "Cannot freeze project cache");
        p->sealed = true;
    });
}

bool osc_generate_project(OscModel *model, const OscProjectPrefix *p, const char *scope,
                          size_t shareable, uint32_t width, uint32_t reused,
                          const uint32_t *prompt, size_t count, const OscBuffer *suffix,
                          size_t kvCount, uint32_t capacity, uint32_t first, uint32_t limit,
                          OscEmit emit, void *context) {
    if (!checked([&] {
        require(validProfile(model) && scope && *scope && shareable <= count && suffix &&
                kvCount == layers * planes, "Invalid project generation");
        if (!reused) {
            require(!p, "Unexpected project view");
            return;
        }
        require(p && p->owner == model && reused % p->width == 0 &&
                reused <= p->match(scope, prompt, count, shareable, width),
                "Project prefix is not authorized for this prompt");
        for (size_t i = 0; i < kvCount; ++i)
            require(!p->overlaps(suffix[i].data, suffix[i].bytes), "Overlapping project buffers");
    })) return false;
    const ProjectKV project{p ? p->views.data() : nullptr, p ? p->capacity : 0, reused};
    return projectDecode(model, project, prompt, count, suffix, kvCount, capacity, first,
                         limit, emit, context);
}

#ifdef OS_PROJECT_DYNAMIC
// Private probe entry. There is no caller-supplied resume ordinal, seed
// override, saved cursor, or separate public continuation API.
extern "C" bool osc_probe_dynamic_project(OscModel *model, const OscProjectPrefix *p,
                       const char *scope, size_t shareable, uint32_t width, uint32_t reused,
                       const uint32_t *prompt, size_t count, const OscBuffer *suffix, size_t kvCount,
                       uint32_t capacity, uint32_t first, uint32_t limit, OscEmit emit, OscDynamicContext *context,
                       bool (*pending)(void *, uint32_t),
                       bool (*after)(void *, uint32_t, uint32_t, bool)) {
    if (!checked([&] {
        require(validProfile(model) && scope && *scope && prompt && count && count < 131072 &&
                shareable == reused && reused < count && suffix && kvCount == layers * planes,
                "Invalid dynamic project");
        const size_t total = count - 1, pieces = (total + 2047) / 2048;
        require(width == (count <= 2048 ? 0 : (total + pieces - 1) / pieces),
                "Incorrect dynamic prompt geometry");
        if (!reused) {
            require(!p, "Unexpected dynamic mapping");
            return;
        }
        require(p && p->owner == model && p->complete() == reused &&
                p->match(scope, prompt, count, shareable, width) == reused,
                "Expected an authorized complete dynamic prefix");
        for (size_t i = 0; i < kvCount; ++i)
            require(!p->overlaps(suffix[i].data, suffix[i].bytes), "Overlapping dynamic buffers");
    })) return false;
    const ProjectKV project{p ? p->views.data() : nullptr, p ? p->capacity : 0, reused};
    return dynamicDecode(model, project, prompt, count, suffix, kvCount, capacity, first, limit,
                         emit, context, pending, after);
}
#endif

#ifdef OS_PROJECT_COMBINED
// Internal synchronous bridge, never an exported resume handle. The original
// prompt (including its width) and the original live buffers remain pinned.
extern "C" bool osc_probe_resume_project(OscModel *model, const OscProjectPrefix *p,
                          const char *scope, size_t shareable, uint32_t width, uint32_t reused,
                          const uint32_t *prompt, size_t count, const OscBuffer *suffix,
                          size_t kvCount, uint32_t capacity, uint32_t anchor, uint32_t limit,
                          OscEmit emit, void *context, uint32_t emitted) {
    if (!checked([&] {
        const size_t cap = count == 8192 ? 6144 : 30660;
        require(validProfile(model) && scope && *scope && prompt && suffix && kvCount == layers * planes &&
                (count == 8192 || count == 32704) && width == (count == 8192 ? 2048u : 2044u) &&
                (emitted == 8 || emitted == 20) && limit == 64 &&
                shareable == reused && (reused == 0 || reused == cap) &&
                capacity == ((count + limit - reused + 511) / 512) * 512, "Invalid continuation inputs");
        if (!reused) {
            require(!p, "Private continuation cannot borrow a mapping");
            return;
        }
        require(p && p->owner == model && p->complete() == reused &&
                p->match(scope, prompt, count, shareable, width) == reused,
                "Continuation requires a full authorized prefix");
        for (size_t i = 0; i < kvCount; ++i)
            require(!p->overlaps(suffix[i].data, suffix[i].bytes), "Overlapping continuation buffers");
    })) return false;
    const ProjectKV project{p ? p->views.data() : nullptr, p ? p->capacity : 0, reused, emitted - 1};
    return projectDecode(model, project, prompt, count, suffix, kvCount, capacity, anchor,
                         limit, emit, context);
}
#endif
