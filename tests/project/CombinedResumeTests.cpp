// Optional host-only test for interruption after A's eighth or twentieth
// output. A deterministic fake backend records absolute positions and seeds.
// It does not evaluate tensors, borrow mapped pages or establish MLX parity.
#include "ArchiveIO.h"
#include "Backend.hpp"
#include <array>
#include <cassert>
#include <cstdio>

using namespace oscilla;
namespace {
using Tokens = std::vector<uint32_t>;
using Trace = std::vector<std::pair<uint32_t, uint32_t>>;
struct Recorder final : Backend {
    Trace writes;
    bool running = false;
    uint32_t seed = 0, prefix = 0;
    std::array<uint32_t, 64> feedback{};
    void prepareProject() override {}
    void setYarn(const float *) override {}
    void begin(const OscBuffer *, uint32_t, uint32_t first, bool packed, const ProjectKV *p) override {
        assert(packed && !running && p);
        running = true;
        seed = first;
        prefix = p->length;
    }
    void submit(uint32_t position, uint32_t step) override {
        assert(running && position >= prefix);
        writes.emplace_back(position - prefix, seed);
        seed = (23 * seed + position) % 120001;
        feedback.at(step) = seed;
    }
    uint32_t wait(uint32_t step) override {
        assert(running);
        return feedback.at(step);
    }
    void finish() override { running = false; }
};
Recorder *recorder;

void check(OscModel *model, uint32_t n, uint32_t publicRows, uint32_t split, uint32_t stop) {
    const uint32_t width = n == 8192 ? 2048 : 2044;
    const uint32_t capacity = (n + 64 - publicRows + 511) / 512 * 512;
    Tokens prompt(n, 3), output;
    // The recorder never dereferences planes. One dummy plane backs every
    // descriptor to keep test memory bounded independently of history size.
    std::vector<uint8_t> dummy(8 * capacity * 64);
    std::array<OscBuffer, 240> suffix;
    for (size_t i = 0; i < suffix.size(); ++i)
        suffix[i] = {dummy.data(), 8 * capacity * (i % 3 ? size_t(4) : size_t(64))};
    struct Sink { Tokens& out; uint32_t stop; } sink{output, stop};
    auto emit = [](void *ctx, uint32_t id) {
        auto& s = *static_cast<Sink *>(ctx);
        s.out.push_back(id);
        return s.out.size() < s.stop;
    };
    ProjectKV shape{nullptr, publicRows, publicRows};
    auto segment = [&](uint32_t first, uint32_t limit) {
        assert(projectDecode(model, shape, prompt.data(), n, suffix.data(), 240, capacity,
                             first, limit, emit, &sink));
        assert(!recorder->running);
    };
    recorder->writes.clear();
    segment(77, 64);
    const auto expected = output;
    const auto writes = recorder->writes;
    output.clear();
    recorder->writes.clear();
    segment(77, split);
    assert(output.size() == split && recorder->writes.size() == split - 1);
    const auto interrupted = recorder->writes;
    // Simulate unrelated use of the same serial lane, overwriting feedback.
    Tokens chat;
    Sink other{chat, 4};
    assert(osc_generate_project(model, nullptr, "owner", 0, 0, 0, prompt.data(), 128, suffix.data(),
                                240, capacity, 123, 64, emit, &other));
    assert(chat.size() == 4 && !recorder->running);
    recorder->writes = interrupted;
    if (publicRows) {
        // Isolate the ring-position arithmetic from the mapped prefix test.
        shape.resumeRows = split - 1;
        segment(output.back(), 64);
    } else {
        auto resume = [&](uint32_t w, uint32_t at, uint32_t rows) {
            return osc_probe_resume_project(model, nullptr, "owner", 0, w, 0, prompt.data(), n,
                                            suffix.data(), 240, rows, output.back(), 64, emit, &sink, at);
        };
        assert(!resume(width - 1, split, capacity) && !resume(width, split + 1, capacity));
        assert(!resume(width, split, capacity - 1) && recorder->writes == interrupted);
        assert(resume(width, split, capacity));
    }
    assert(output == expected && output.size() == stop && writes == recorder->writes && !recorder->running);
}
}

namespace oscilla {
Checkpoint readCheckpoint(const char *) {
    Checkpoint c;
    c.config = {5120, 17408, 40, 40, 8, 151936, 131072, 1e-6f, 1000000, false, 4};
    return c;
}
std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *) {
    auto backend = std::make_unique<Recorder>();
    recorder = backend.get();
    return backend;
}
}

int main() {
    std::unique_ptr<OscModel, decltype(&osc_close)> model(osc_open("synthetic", ""), osc_close);
    assert(model && osc_prepare_project(model.get()));
    for (uint32_t n : {8192, 32704})
        for (uint32_t prefix : {0, n == 8192 ? 6144 : 30660})
            for (uint32_t split : {8, 20})
                for (uint32_t stop : {28, 64})
                    check(model.get(), n, prefix, split, stop);
    std::puts("PASS 16 synthetic resume traces, original positions and callback order");
}
