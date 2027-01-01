// CPU-only substitute for the two backend functions, linked with the staged Engine.cpp.
// Accept no paths. The supervisor supplies an empty, private working directory.
#include "Backend.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace oscilla {
namespace {
enum class Failure { none, absent, aliases, throws };
Failure fail = Failure::none;
unsigned reads = 0, live = 0, constructions = 0;
struct Mock final : Backend {
    const Checkpoint& bound;
    std::shared_ptr<int> scratch;
    bool inactive = true;
    explicit Mock(const Checkpoint& w) : bound(w), scratch(std::make_shared<int>(0)) { ++live; }
    ~Mock() override {
        if (bound.files.size() != 2 || !bound.files.front()->address) std::abort();
        --live;
    }
    std::unique_ptr<Backend> newSession(const Checkpoint& w, const char *source) const override {
        require(inactive && &bound == &w && !std::strcmp(source, "exact"), "source");
        ++constructions;
        if (fail == Failure::absent) return nullptr;
        if (fail == Failure::throws) throw std::runtime_error("backend refused");
        auto child = std::make_unique<Mock>(w);
        if (fail == Failure::aliases) child->scratch = scratch;
        return child;
    }
    bool independentOf(const Backend& source, const Checkpoint& w) const override {
        const auto *other = dynamic_cast<const Mock *>(&source);
        return other && other != this && other->inactive && inactive && &w == &bound &&
               &w == &other->bound && other->scratch != scratch;
    }
    void setYarn(const float *) override { *scratch = 1; }
    void prepareProject() override { require(inactive, "active backend"); }
    void begin(const OscBuffer *, uint32_t, uint32_t, bool, const ProjectKV *) override {
        require(inactive && *scratch == 1, "session state");
        inactive = false;
    }
    void submit(uint32_t, uint32_t) override {}
    uint32_t wait(uint32_t) override { return 2; }
    void finish() override { inactive = true; }
};

using Handle = std::unique_ptr<OscModel, decltype(&osc_close)>;
Handle origin() {
    Handle m(osc_open("fixture", "exact"), osc_close);
    require(m && !osc_project_peer(m.get(), "exact"), "unprepared");
    require(osc_prepare_project(m.get()) && !osc_project_peer(m.get(), "exact"), "frequencies missing");
    std::array<float,64> freq;
    freq.fill(1);
    require(osc_set_yarn(m.get(), freq.data(), freq.size()), "yarn");
    return m;
}

void fixture(const char *name, char value) {
    const int fd = open(name, O_EXCL | O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
    std::array<char,64> raw;
    raw.fill(value);
    require(fd >= 0 && write(fd, raw.data(), raw.size()) == ssize_t(raw.size()) &&
            close(fd) == 0, "private fixture");
}
}

Checkpoint readCheckpoint(const char *path) {
    require(!std::strcmp(path, "fixture"), "unexpected fixture");
    ++reads;
    Checkpoint w;
    w.config = {5120, 17408, 40, 40, 8, 152064, 131072, 1e-6f, 1000000.f, false, 4};
    for (auto name : {"tiny-a", "tiny-b"}) w.files.push_back(std::make_unique<Mapping>(name));
    return w;
}
std::unique_ptr<Backend> makeMetal(const Checkpoint& w, const char *src) {
    require(!std::strcmp(src, "exact"), "program");
    return std::make_unique<Mock>(w);
}

static void exercise() {
    fixture("tiny-a", 'a');
    fixture("tiny-b", 'b');
    require(!osc_project_peer(nullptr, "exact") && !osc_project_peer_verified(nullptr, nullptr), "null");
    auto a = origin();
    require(!osc_project_peer(a.get(), nullptr) && !osc_project_peer(a.get(), "wrong"), "wrong code");
    Handle b(osc_project_peer(a.get(), "exact"), osc_close);
    require(b && reads == 1 && live == 2 && constructions == 1 && osc_shard_count(b.get()) == 2, "copies");
    require(!osc_project_peer(a.get(), "exact") && !osc_project_peer(b.get(), "exact"), "repeat");
    require(osc_project_peer_verified(a.get(), b.get()) && !osc_project_peer_verified(b.get(), a.get()) &&
            !osc_project_peer_verified(a.get(), a.get()), "direction");
    require(osc_prepare_project(b.get()), "child prepare");
    std::array<float,64> freq;
    freq.fill(2);
    require(osc_set_yarn(b.get(), freq.data(), freq.size()) &&
            !osc_project_peer(b.get(), "exact") && osc_project_peer_verified(a.get(), b.get()), "recursion");
    for (size_t i = 0; i < 2; ++i) {
        auto x = osc_shard(a.get(), i), y = osc_shard(b.get(), i);
        require(x.data && x.data == y.data && x.bytes == y.bytes && x.bytes == size_t(getpagesize()), "map");
    }
    auto other = origin();
    require(!osc_project_peer_verified(other.get(), b.get()), "wrong parent");
    Handle sibling(osc_project_peer(other.get(), "exact"), osc_close);
    require(sibling && !osc_project_peer_verified(a.get(), sibling.get()) &&
            !osc_project_peer_verified(other.get(), b.get()), "wrong lineage");
    sibling.reset();
    require(osc_shard(other.get(), 0).data != nullptr && !osc_project_peer(other.get(), "exact"), "spent");
    other.reset();
    a.reset();
    require(live == 1 && *static_cast<const char *>(osc_shard(b.get(), 0).data) == 'a' &&
            *static_cast<const char *>(osc_shard(b.get(), 1).data) == 'b', "parent lifetime");
    b.reset();
    for (auto mode : {Failure::absent, Failure::aliases, Failure::throws}) {
        fail = mode;
        auto c = origin();
        require(!osc_project_peer(c.get(), "exact") && live == 1, "backend failure");
        fail = Failure::none;
        require(!osc_project_peer(c.get(), "exact"), "retry after failure");
    }
    require(live == 0 && reads == 5 && constructions == 5, "leak or duplicate");
}
} // namespace oscilla
int main() {
    try { oscilla::exercise(); }
    catch (...) { return 1; }
    return 0;
}
