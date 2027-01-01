// Link against the staged Engine.cpp only. The synthetic checkpoint maps
// this test's source file so a fake backend can check the real map lifetime.
#include "Backend.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <type_traits>

using namespace oscilla;
namespace {
static_assert(std::is_same_v<decltype(&osc_open), OscModel *(*)(const char *, const char *)>);
static_assert(std::is_same_v<BackendFactory, decltype(&makeMetal)>);

void check(bool ok) {
    if (!ok) std::abort();
}
bool same(const char *a, const char *b) { return a && b && std::strcmp(a, b) == 0; }
struct Log {
    unsigned calls = 0, births = 0, deaths = 0, begin = 0, submits = 0;
    unsigned waits = 0, drains = 0, pendingAtDrain = 0;
    bool failWait = false;
};
Log standard, selected, rejected;
unsigned reads = 0;
const char *fixture = nullptr;

void checkMap(const Checkpoint& w) {
    check(w.files.size() == 1 && w.files.front()->size >= 10);
    check(std::memcmp(w.files.front()->address, "// Link ag", 10) == 0);
}

struct Fake final : Backend {
    const Checkpoint& weights;
    Log& log;
    uint32_t value;
    unsigned issued = 0, done = 0;
    bool active = false;
    Fake(const Checkpoint& w, Log& l, uint32_t v) : weights(w), log(l), value(v) {
        checkMap(weights);
        ++log.births;
    }
    ~Fake() override {
        check(!active);
        checkMap(weights);
        ++log.deaths;
    }
    void setYarn(const float *) override { std::abort(); }
    void prepareProject() override { std::abort(); }
    void begin(const OscBuffer *kv, uint32_t cap, uint32_t first, bool packed,
               const ProjectKV *project) override {
        check(!active && kv && cap == 8 && first == 3 && !packed && !project);
        checkMap(weights);
        ++log.begin;
        issued = done = 0;
        active = true;
    }
    void submit(uint32_t position, uint32_t step) override {
        check(active && step == issued && position == step + 1 && issued - done < 2);
        ++issued;
        ++log.submits;
    }
    uint32_t wait(uint32_t step) override {
        check(active && step == done && done < issued);
        ++log.waits;
        if (log.failWait) throw std::runtime_error("wait failed");
        ++done;
        return value + step;
    }
    void finish() override {
        check(active);
        ++log.drains;
        log.pendingAtDrain = issued - done;
        active = false;
    }
};

std::unique_ptr<Backend> selectFake(const Checkpoint& w, const char *source) {
    check(same(source, "second"));
    ++selected.calls;
    return std::make_unique<Fake>(w, selected, 40);
}
std::unique_ptr<Backend> refuse(const Checkpoint& w, const char *source) {
    ++rejected.calls;
    auto temporary = std::make_unique<Fake>(w, rejected, 0);
    if (same(source, "null")) return {};
    check(same(source, "throw"));
    throw std::runtime_error("factory rejected");
}

struct Request {
    std::array<unsigned char, 8 * 256> keys{}, values{};
    std::vector<uint32_t> tokens;
    size_t stop = 0;
    static bool emit(void *opaque, uint32_t t) {
        auto& r = *static_cast<Request *>(opaque);
        r.tokens.push_back(t);
        return r.tokens.size() != r.stop;
    }
    bool run(OscModel *m, size_t cancel = 0) {
        tokens.clear();
        stop = cancel;
        OscBuffer kv[] = {{keys.data(), keys.size()}, {values.data(), values.size()}};
        uint32_t prompt = 2;
        return osc_generate(m, &prompt, 1, kv, 2, 8, 3, 4, emit, this);
    }
};
}

namespace oscilla {
Checkpoint readCheckpoint(const char *name) {
    ++reads;
    Checkpoint w;
    w.files.emplace_back(std::make_unique<Mapping>(fixture));
    if (same(name, "bad")) throw std::runtime_error("checkpoint refused");
    check(same(name, "mock"));
    w.config.layers = w.config.kv_heads = 1;
    w.config.context = 8;
    w.config.vocab = 64;
    return w;
}
std::unique_ptr<Backend> makeMetal(const Checkpoint& w, const char *source) {
    ++standard.calls;
    check(same(source, "default"));
    return std::make_unique<Fake>(w, standard, 10);
}
}

int main(int argc, char **argv) {
    check(argc == 2);
    fixture = argv[1];
    check(!osc_open(nullptr, "default") && !osc_open("mock", nullptr));
    check(same(osc_error(), "Missing model directory or kernels") && reads == 0);
    check(!osc_open("bad", "default") && same(osc_error(), "checkpoint refused"));
    check(!openWithFactory("bad", "second", selectFake) && same(osc_error(), "checkpoint refused"));
    check(!openWithFactory("mock", "second", nullptr) && same(osc_error(), "Missing backend factory"));
    check(!openWithFactory("mock", "null", refuse) && same(osc_error(), "Missing backend instance"));
    check(!openWithFactory("mock", "throw", refuse) && same(osc_error(), "factory rejected"));
    check(rejected.calls == 2 && rejected.births == 2 && rejected.deaths == 2);
    check(reads == 5 && standard.calls == 0 && selected.calls == 0);

    using Model = std::unique_ptr<OscModel, decltype(&osc_close)>;
    Model a(osc_open("mock", "default"), osc_close);
    Model b(openWithFactory("mock", "second", selectFake), osc_close);
    check(a && b && a.get() != b.get() && reads == 7);
    check(osc_shard(a.get(), 0).data != osc_shard(b.get(), 0).data);
    Request x, y;
    check(x.run(a.get(), 1) && x.tokens == std::vector<uint32_t>{3});
    check(standard.begin == 0 && standard.drains == 0);
    check(y.run(b.get(), 2) && y.tokens == std::vector<uint32_t>({3, 40}));
    check(selected.submits == 2 && selected.waits == 1 && selected.drains == 1 &&
          selected.pendingAtDrain == 1);
    uint32_t prompt[] = {2, 3, 40};
    check(osc_reusable(a.get(), prompt, 3) == 1 && osc_reusable(b.get(), prompt, 3) == 2);
    check(x.run(a.get()) && x.tokens == std::vector<uint32_t>({3, 10, 11, 12}));
    check(standard.submits == 3 && standard.waits == 3 && standard.drains == 1 &&
          standard.pendingAtDrain == 0);
    a.reset();
    check(standard.deaths == 1 && selected.deaths == 0);
    selected.failWait = true;
    check(!y.run(b.get()) && same(osc_error(), "wait failed"));
    check(selected.drains == 2 && selected.pendingAtDrain == 2 && !osc_reusable(b.get(), prompt, 3));
    selected.failWait = false;
    check(y.run(b.get()) && y.tokens == std::vector<uint32_t>({3, 40, 41, 42}));
    check(selected.drains == 3 && selected.pendingAtDrain == 0);
    b.reset();
    check(selected.deaths == 1 && selected.calls == 1 && standard.calls == 1);
    Model c(osc_open("mock", "default"), osc_close);
    check(c && standard.calls == 2 && selected.calls == 1 && reads == 8);
    c.reset();
    check(standard.births == 2 && standard.deaths == 2 && selected.births == 1);
    std::cout << "PASS per-open mock checks\n";
}
