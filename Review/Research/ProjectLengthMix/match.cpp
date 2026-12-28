// Isolated CPU test of the original prefix matcher. Only the publication
// flags are simulated. No model, cache planes or checkpoint data are read.
#include "ProjectPrefix.cpp"
#include <iostream>
#include <vector>
#include <cstdint>
#include <stdexcept>

// Fail closed if the no-inference harness ever takes a model-loading path.
namespace oscilla {
Checkpoint readCheckpoint(const char *) { throw std::logic_error("no checkpoint"); }
std::unique_ptr<Backend> makeMetal(const Checkpoint&, const char *) {
    throw std::logic_error("no device");
}
}

// Match the pilot's single existing chat slot, a 64-ID completion per
// agent, 16 KiB pages and protected room for a maximum-size interruption.
static OscProjectBudget plan(OscProjectWork work, uint32_t n, uint32_t share = 0,
                             uint64_t mapping = 0, uint64_t held = 0) {
    OscProjectBudgetInput x{};
    x.work = work;
    x.ceiling_bytes = 2560ull << 20;
    x.chat_reserve_bytes = 2560ull * 46080;
    x.held_prefix_bytes = mapping;
    x.held_private_bytes = held;
    x.page_bytes = 16384;
    x.prompt_tokens = n;
    x.output_limit = 64;
    x.shared_rows = share;
    x.candidate_rows = work == OSC_KV_CREATE ? share : 0;
    OscProjectBudget y{};
    bool ok = osc_project_budget(&x, &y);
    if (!y.required_bytes || ok != (y.required_bytes <= x.ceiling_bytes))
        throw std::logic_error("invalid budget");
    return y;
}

static std::vector<uint32_t> readVector(size_t n) {
    if (n <= 2048 || n > 131072) throw std::runtime_error("length");
    std::vector<uint32_t> v(n);
    for (auto& id : v) {
        if (!(std::cin >> id) || id >= 151936) throw std::runtime_error("ID");
    }
    return v;
}
int main() {
    try {
        size_t n, share, w, trials;
        constexpr auto owner = "synthetic/owner";
        while (std::cin >> n >> share >> w >> trials) {
            if (share >= n || share < w || !w || w > 2048 || !trials || trials > 100) return 2;
            auto src = readVector(n);
            const size_t rows = (share / w) * w;
            OscProjectPrefix p(nullptr, owner, src.data(), rows, uint32_t(w));
            p.loaded = rows / w * layers;
            auto chat = plan(OSC_KV_CHAT, 41);
            auto a = plan(OSC_KV_CREATE, uint32_t(n), uint32_t(rows), 0, chat.tail_bytes);
            for (size_t j = 0; j < trials; ++j) {
                size_t m, cap, x;
                if (!(std::cin >> m >> cap >> x) || cap >= m || !x || x > 2048) return 3;
                auto ids = readVector(m);
                const size_t allowed = (cap / x) * x;
                auto match = [&](const char *who, size_t limit, size_t chunk) {
                    return osc_project_match(&p, who, ids.data(), m, limit, uint32_t(chunk));
                };
                p.sealed = false;
                if (match(owner, allowed, x)) return 4;
                p.sealed = true;
                if (match("synthetic/other", allowed, x) || match(owner, 0, x)) return 5;
                const size_t got = match(owner, allowed, x);
                if (x != w && match(owner, allowed, w)) return 6;
                if (got > rows || got > allowed || got % x) return 7;
                ids.at(0) ^= 1;
                if (match(owner, allowed, x)) return 8;
                auto b = plan(OSC_KV_RUN, uint32_t(m), uint32_t(got),
                              a.candidate_bytes, a.tail_bytes + chat.tail_bytes);
                auto again = plan(OSC_KV_RUN, uint32_t(m), uint32_t(got),
                                  a.candidate_bytes, a.tail_bytes + b.tail_bytes + chat.tail_bytes);
                std::cout << got << ' ' << a.required_bytes << ' ' << b.required_bytes
                          << ' ' << again.required_bytes << '\n';
            }
        }
        return std::cin.eof() ? 0 : 9;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 10;
    }
}
