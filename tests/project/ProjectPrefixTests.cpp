// Portable test. No trained weights, Apple libraries or device are required.
// clang++ -std=c++17 -I Sources/OscillaEngine/include -I Sources/OscillaEngine \
//   Sources/OscillaEngine/{Engine,ProjectPrefix}.cpp tests/project/ProjectPrefixTests.cpp \
//   -o .build/project-prefix-tests && .build/project-prefix-tests
#include "Backend.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>

using namespace oscilla;

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("Unexpected project behavior");
}
constexpr size_t planes = 40 * 6;
constexpr uint32_t width = 1025, total = 2 * width + 1;
constexpr auto scope = "test-account/test-project";
constexpr auto foreign = "test-account/other-project";
size_t stride(size_t i) { return i % 3 == 0 ? 64 : 4; }
unsigned char tag(size_t chunk, size_t plane, size_t head) {
    return static_cast<unsigned char>(1 + (chunk * 73 + plane * 29 + head * 13) % 251);
}
struct Buffers {
    std::array<std::vector<unsigned char>, planes> storage;
    std::array<OscBuffer, planes> views;
    explicit Buffers(uint32_t capacity) {
        for (size_t i = 0; i < planes; ++i) {
            storage[i].resize(8 * capacity * stride(i));
            views[i] = {storage[i].data(), storage[i].size()};
        }
    }
};

// Model the two queued GPU steps. The test checks absolute positions, mutable
// suffix addresses and the lifetime of the frozen prefix through finish().
class MockBackend final : public Backend {
    const OscBuffer *suffix = nullptr;
    uint32_t offset = 0;
public:
    bool prepared = false, fail = false;
    size_t submitted = 0, drained = 0;
    void prepareProject() override { prepared = true; }
    void setYarn(const float *) override {}
    void begin(const OscBuffer *kv, uint32_t, uint32_t, bool packed,
               const ProjectKV *project) override {
        check(prepared && packed && !suffix);
        suffix = kv;
        offset = project ? project->length : 0;
        if (!offset) return;
        check(project->capacity >= offset);
        for (size_t i = 0; i < planes; ++i) {
            const auto *data = static_cast<const unsigned char *>(project->planes[i].data);
            for (size_t h = 0; h < 8; ++h) {
                auto row = data + h * project->capacity * stride(i);
                check(*row == tag(0, i, h));
                check(row[offset * stride(i) - 1] == tag(offset / width - 1, i, h));
            }
        }
    }
    void submit(uint32_t position, uint32_t step) override {
        check(suffix && position >= offset);
        const auto dest = (position - offset) * stride(0);
        check(dest < suffix[0].bytes / 8);
        static_cast<unsigned char *>(suffix[0].data)[dest] = static_cast<unsigned char>(step + 1);
        ++submitted;
    }
    uint32_t wait(uint32_t step) override {
        if (fail) throw std::runtime_error("Injected failure");
        return 100 + step;
    }
    void finish() override {
        suffix = nullptr;
        drained = submitted;
    }
};
MockBackend *backend;

using Model = std::unique_ptr<OscModel, decltype(&osc_close)>;
using Prefix = std::unique_ptr<OscProjectPrefix, decltype(&osc_project_destroy)>;

void fillLayer(std::vector<unsigned char>& record, size_t chunk, size_t layer, uint32_t size) {
    size_t at = 0;
    for (size_t i = 6 * layer; i < 6 * layer + 6; ++i)
        for (size_t h = 0; h < 8; ++h) {
            memset(record.data() + at, tag(chunk, i, h), size * stride(i));
            at += size * stride(i);
        }
    check(at == record.size());
}

void partial(OscModel *m) {
    std::vector<uint32_t> ids(2 * width, 2);
    Prefix p(osc_project_create(m, scope, ids.data(), ids.size(), width), osc_project_destroy);
    check(bool(p));
    auto layer = std::vector<unsigned char>(width * 1152);
    check(!osc_project_import(p.get(), foreign, 0, 0, layer.data(), layer.size()));
    check(!osc_project_import(p.get(), scope, 0, 1, layer.data(), layer.size()));
    check(!osc_project_import(p.get(), scope, 0, 0, layer.data(), layer.size() - 1));
    check(!osc_project_seal(p.get(), scope));
    for (size_t i = 0; i < 41; ++i) {
        fillLayer(layer, i / 40, i % 40, width);
        check(osc_project_import(p.get(), scope, i / 40, i % 40, layer.data(), layer.size()));
    }
    check(!osc_project_plane(p.get(), scope, 0).data);
    check(osc_project_seal(p.get(), scope));
    check(!osc_project_export(p.get(), scope, 1, 0, layer.data(), layer.size()));
    ids.push_back(7);
    check(osc_project_match(p.get(), scope, ids.data(), ids.size(), total - 1, width) == width);
    auto plane = osc_project_plane(p.get(), scope, 0);
    auto *head = static_cast<const unsigned char *>(plane.data);
    check(head && head[width * 64 - 1] == tag(0, 0, 0) && head[width * 64] == 0);
}

bool stop(void *context, uint32_t id) {
    auto out = static_cast<std::vector<uint32_t> *>(context);
    out->push_back(id);
    return out->size() < 2;
}

void chatAdmission(OscModel *model) {
    size_t previous = 2048;
    auto offer = [&](size_t completed, size_t chat, size_t limit, bool cancelled = false) {
        return osc_project_admit_chat(model, scope, scope, 8192, 2048, completed,
                                      &previous, chat, limit, cancelled);
    };
    check(!offer(2048, 128, 64)); // reused, no new background progress
    check(!offer(2049, 128, 64));
    check(!offer(4096, 0, 1) && !offer(4096, 2049, 1));
    check(!offer(4096, 128, 0) && !offer(4096, 128, 257));
    check(!offer(4096, 128, 64, true));
    check(!osc_project_admit_chat(model, scope, foreign, 8192, 2048, 4096,
                                  &previous, 128, 64, false));
    check(previous == 2048);
    // Foreground chat is served before the next chunk, never twice at the
    // same boundary. A short final chunk is also a valid scheduling point.
    check(offer(4096, 128, 64) && !offer(4096, 128, 64));
    check(offer(6144, 2048, 256) && !offer(4096, 128, 64));
    check(offer(8191, 1, 1) && !offer(8192, 1, 1));
    previous = 0;
    for (size_t i = 1; i <= 16; ++i) {
        size_t end = std::min<size_t>(2044 * i, 32703);
        check(osc_project_admit_chat(model, scope, scope, 32704, 2044, end, &previous, 128, 64, false));
    }
    Buffers privateRows(512);
    std::vector<uint32_t> ids(128, 7);
    struct Callback {
        OscModel *model;
        OscBuffer *kv;
        uint32_t *ids;
        size_t seen = 0;
    } chat{model, privateRows.views.data(), ids.data()};
    const auto before = backend->submitted;
    std::vector<uint32_t> legacy;
    check(!osc_generate(model, ids.data(), ids.size(), chat.kv, planes, 512, 3, 4, stop, &legacy));
    check(legacy.empty());
    auto attempt = [](void *ctx, uint32_t) {
        auto& c = *static_cast<Callback *>(ctx);
        size_t last = 0;
        check(!osc_project_admit_chat(c.model, scope, scope, 8192, 2048, 2048, &last, 128, 64, false));
        std::vector<uint32_t> nested;
        check(!osc_generate_project(c.model, nullptr, scope, 0, 0, 0, c.ids, 128, c.kv,
                                    planes, 512, 3, 4, stop, &nested));
        check(!osc_generate(c.model, c.ids, 128, c.kv, planes, 512, 3, 4, stop, &nested));
        std::array<float, 64> divisors;
        divisors.fill(8);
        check(!osc_set_yarn(c.model, divisors.data(), divisors.size()) && !osc_prepare_project(c.model));
        check(!last && nested.empty());
        return ++c.seen < 2;
    };
    check(osc_generate_project(model, nullptr, scope, 0, 0, 0, ids.data(), ids.size(),
                               chat.kv, planes, 512, 3, 4, attempt, &chat));
    check(chat.seen == 2 && backend->submitted == before + 2 && backend->submitted == backend->drained);
    previous = 0;
    check(offer(2048, 128, 64));
}

void forkAndDrain(OscModel *m) {
    std::vector<uint32_t> ids(total, 42);
    Prefix p(osc_project_create(m, scope, ids.data(), total - 1, width), osc_project_destroy);
    check(bool(p) && osc_project_bytes(p.get()) == 46080ULL * osc_project_capacity(p.get()));
    std::vector<unsigned char> record(width * 1152), out(record.size());
    // Use the live ingest for the first chunk, streaming import for the second.
    {
        Buffers cache(width + 1);
        for (size_t i = 0; i < planes; ++i)
            for (size_t h = 0; h < 8; ++h)
                memset(cache.storage[i].data() + h * (width + 1) * stride(i), tag(0, i, h), width * stride(i));
        check(!osc_project_append(p.get(), scope, cache.views.data(), planes - 1, width + 1));
        check(osc_project_append(p.get(), scope, cache.views.data(), planes, width + 1));
    }
    for (size_t l = 0; l < 40; ++l) {
        fillLayer(record, 1, l, width);
        check(osc_project_import(p.get(), scope, 1, l, record.data(), record.size()));
    }
    check(!osc_project_export(p.get(), scope, 0, 0, out.data(), out.size()));
    check(!osc_project_match(p.get(), scope, ids.data(), total, total, width));
    check(osc_project_seal(p.get(), scope));
    check(!osc_project_seal(p.get(), scope));
    check(!osc_project_import(p.get(), scope, 0, 0, record.data(), record.size()));
    check(!osc_project_export(p.get(), foreign, 0, 0, out.data(), out.size()));
    check(!osc_project_plane(p.get(), foreign, 0).data);
    for (size_t chunk = 0; chunk < 2; ++chunk)
        for (size_t l = 0; l < 40; ++l) {
            fillLayer(record, chunk, l, width);
            check(osc_project_export(p.get(), scope, chunk, l, out.data(), out.size()) && out == record);
        }
    check(!osc_project_match(p.get(), foreign, ids.data(), total, total, width));
    check(!osc_project_match(p.get(), scope, ids.data(), total, total, width + 1));
    check(osc_project_match(p.get(), scope, ids.data(), total, total - 2, width) == width);
    for (size_t i : {width - 1, width, width + 1, total - 1}) {
        ++ids[i];
        check(osc_project_match(p.get(), scope, ids.data(), total, total, width) == i / width * width);
        --ids[i];
    }
    Buffers a(8), b(8);
    std::vector<uint32_t> emitted;
    auto run = [&](Buffers& t, const char *key) {
        emitted.clear();
        return osc_generate_project(m, p.get(), key, total - 1, width, total - 1, ids.data(), total,
                                    t.views.data(), planes, 8, 3, 4, stop, &emitted);
    };
    check(!run(a, foreign));
    ++ids[width];
    check(!run(a, scope));
    --ids[width];
    check(run(a, scope));
    check(emitted == std::vector<uint32_t>({3, 100}));
    check(backend->submitted == 2 && backend->submitted == backend->drained);
    check(!a.storage[0][0] && a.storage[0][64] == 1 && a.storage[0][128] == 2);
    check(b.storage[0][64] == 0 && !osc_reusable(m, ids.data(), total));
    a.storage[0][64] = 77;
    ++ids.back();
    backend->fail = true;
    check(!run(b, scope) && backend->submitted == backend->drained);
    backend->fail = false;
    check(run(b, scope) && a.storage[0][64] == 77 && b.storage[0][64] == 1);
    Buffers chat(512);
    for (size_t length : {1, 128}) {
        emitted.clear();
        check(!osc_project_match(p.get(), scope, ids.data(), length, length, 0));
        check(osc_generate_project(m, nullptr, scope, 0, 0, 0, ids.data(), length,
                                   chat.views.data(), planes, 512, 3, 4, stop, &emitted));
        check(chat.storage[0][length * 64] == 1 && emitted.size() == 2);
        check(osc_project_match(p.get(), scope, ids.data(), total, total, width) == total - 1);
    }
    check(!osc_generate_project(m, nullptr, scope, 0, 0, 0, ids.data(), 0,
                                chat.views.data(), planes, 512, 3, 4, stop, &emitted));
    check(osc_project_export(p.get(), scope, 1, 39, out.data(), out.size()) && out == record);
}
} // namespace

namespace oscilla {
Checkpoint readCheckpoint(const char *) {
    Checkpoint result;
    result.config = {5120, 17408, 40, 40, 8, 151936, 131072, 1e-6f, 1000000, false, 4};
    return result;
}
std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *) {
    auto mock = std::make_unique<MockBackend>();
    backend = mock.get();
    return mock;
}
} // namespace oscilla

int main() {
    Model model(osc_open("mock", "mock"), osc_close);
    check(bool(model) && osc_prepare_project(model.get()));
    check(!osc_prepare_project(model.get()));
    check(!osc_project_matches_source(model.get(), 0, 0, 0, 0));
    std::array<float, 64> frequencies;
    frequencies.fill(3.0f);
    check(osc_set_yarn(model.get(), frequencies.data(), frequencies.size()));
    frequencies.fill(4.0f);
    check(!osc_set_yarn(model.get(), frequencies.data(), frequencies.size()));
    partial(model.get());
    forkAndDrain(model.get());
    chatAdmission(model.get());
    std::cout << "PASS project prefix geometry, streaming, isolation, cancellation, drain and chat admission\n";
}
