// CPU-only screening of the two selected daytrim schedules on the AWS M4.
// clang++ -std=c++17 -O3 mm_cpu.cpp -framework Accelerate -o mm_cpu
// ./mm_cpu [optional shape name] > mm_cpu.jsonl
//
// X[m,k] and W[n,k] contain signed BF16 values widened exactly to Float.
// Every layout computes X W^T. Only the physical orientation of each input
// varies. Time synchronous SGEMM alone with the operands already in place.
// Any integration also needs to measure production of that layout under load.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <time.h>
#include <unistd.h>

namespace {
struct Shape {
    const char *name;
    int tokens, m, n, k, calls;  // calls per complete layer
};

constexpr Shape shapes[] = {
    // attnrectc, split, gate 5376, down rectangle 4608 x 2496
    {"short_gate_up", 8192, 8191, 5376, 5120, 2},
    {"short_down",    8192, 4608, 2496, 17408, 1},
    {"short_query",   8192, 8191, 2304, 5120, 1},
    {"short_output",  8192, 5248, 5120, 5120, 1},
    // attnclip, three tail blocks with two 5504-column prefixes per pair
    {"tail_pair",     32704, 8576, 11008, 5120, 3},
    {"tail_down",     32704, 8576, 1472, 17408, 3},
    {"front_gate_up", 32704, 6975, 17408, 5120, 2},
    {"front_down",    32704, 6975, 5120, 17408, 1},
    {"long_query",    32704, 8176, 2304, 5120, 3},
    {"last_query",    32704, 8175, 2304, 5120, 1},
    {"front_output",  32704, 6975, 5120, 5120, 1},
    {"middle_output", 32704, 7403, 5120, 5120, 3},
};

struct Layout {
    const char *name;
    bool transposeA, transposeB;
};
constexpr Layout layouts[] = {
    {"NT", false, true}, {"NN", false, false},
    {"TN", true, false}, {"TT", true, true},
};
// Each layout occupies each position once. Each ordered pair of distinct
// layouts occurs once at adjacent positions within a round.
constexpr int order[4][4] = {{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};

using Buffer = std::unique_ptr<float, decltype(&std::free)>;
Buffer allocate(size_t count) {
    void *p = nullptr;
    if (posix_memalign(&p, size_t(getpagesize()), count * sizeof(float)) != 0) {
        std::fprintf(stderr, "Cannot allocate %zu floats\n", count);
        std::exit(2);
    }
    return Buffer(static_cast<float *>(p), &std::free);
}

void operands(std::mt19937 &rng, float *matrix, float *transposed, int rows, int cols) {
    for (size_t i = 0; i < size_t(rows) * cols; ++i) {
        const uint32_t r = rng();
        // As in ff_cpu.cpp, retain both signs and all 7 significand bits,
        // with finite biased exponents from 112 through 127.
        const uint32_t v = ((r & 0x807fu) | ((112u + (r >> 28)) << 7)) << 16;
        std::memcpy(matrix + i, &v, sizeof(v));
    }
    for (int y = 0; y < rows; y += 32) {
        for (int x = 0; x < cols; x += 32) {
            for (int i = y; i < std::min(rows, y + 32); ++i)
                for (int j = x; j < std::min(cols, x + 32); ++j)
                    transposed[j * rows + i] = matrix[i * cols + j];
        }
    }
}

uint32_t bits(float x) {
    uint32_t value;
    std::memcpy(&value, &x, sizeof(value));
    return value;
}

uint32_t bf16(uint32_t v) {
    // Round finite FP32 to BF16, nearest with ties to even.
    return (v + 0x7fffu + ((v >> 16) & 1u)) >> 16;
}

struct Result {
    uint64_t ns[4]{};
    int position[4]{};
    uint32_t fp32 = 0, bf = 0;

    void check(const float *output, const float *reference, size_t count) {
        uint32_t f = 0, b = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t u = bits(output[i]), v = bits(reference[i]);
            f += (u != v);
            b += (bf16(u) != bf16(v));
        }
        fp32 = std::max(fp32, f);
        bf = std::max(bf, b);
    }

    double medianMs() const {
        uint64_t times[4] = {ns[0], ns[1], ns[2], ns[3]};
        std::sort(times, times + 4);
        return (times[1] + times[2]) / 2.0e6;
    }
};

void screen(const Shape &s, uint32_t seed) {
    const int m = s.m, n = s.n, k = s.k;
    const size_t a = size_t(m) * k, b = size_t(n) * k, c = size_t(m) * n;
    // Hold a single shape at a time. Two orientations of each operand,
    // one reference and one shared result buffer, excluding BLAS workspace.
    const size_t bytes = 2 * sizeof(float) * (a + b + c);
    if (bytes > (size_t(2) << 30)) std::exit(2);
    auto x = allocate(a), xt = allocate(a), w = allocate(b), wt = allocate(b);
    auto reference = allocate(c), output = allocate(c);
    std::mt19937 rng(seed);
    operands(rng, x.get(), xt.get(), m, k);
    operands(rng, w.get(), wt.get(), n, k);
    auto multiply = [&](const Layout &l, float *dst) {
        cblas_sgemm(CblasRowMajor, l.transposeA ? CblasTrans : CblasNoTrans,
                    l.transposeB ? CblasTrans : CblasNoTrans, m, n, k,
                    1.0f, l.transposeA ? xt.get() : x.get(), l.transposeA ? m : k,
                    l.transposeB ? w.get() : wt.get(), l.transposeB ? k : n,
                    0.0f, dst, n);
    };

    // Pin the current daytrim NT result, warm every layout and touch the
    // shared output before taking any timing. Check every warmed and timed
    // output against the reference outside the clock.
    Result results[4]{};
    multiply(layouts[0], reference.get());
    for (int i = 0; i < 4; ++i) {
        multiply(layouts[i], output.get());
        results[i].check(output.get(), reference.get(), c);
    }
    for (int round = 0; round < 4; ++round) {
        for (int pos = 0; pos < 4; ++pos) {
            const int i = order[round][pos];
            auto &r = results[i];
            r.position[round] = pos;
            const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            multiply(layouts[i], output.get());
            r.ns[round] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            r.check(output.get(), reference.get(), c);
        }
    }
    for (int i = 0; i < 4; ++i) {
        const auto &r = results[i];
        std::printf("{\"shape\":\"%s\",\"tokens\":%d,\"m\":%d,\"n\":%d,\"k\":%d,"
                    "\"calls_per_layer\":%d,\"layout\":\"%s\",\"seed\":%u,\"matrix_bytes\":%zu,"
                    "\"position\":[%d,%d,%d,%d],\"samples_ns\":[%llu,%llu,%llu,%llu],"
                    "\"median_ms\":%.7f,\"max_fp32_diff\":%u,\"max_bf16_diff\":%u}\n",
                    s.name, s.tokens, m, n, k, s.calls, layouts[i].name, seed, bytes,
                    r.position[0], r.position[1], r.position[2], r.position[3],
                    static_cast<unsigned long long>(r.ns[0]), static_cast<unsigned long long>(r.ns[1]),
                    static_cast<unsigned long long>(r.ns[2]), static_cast<unsigned long long>(r.ns[3]),
                    r.medianMs(), r.fp32, r.bf);
    }
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char **argv) {
    bool found = false;
    uint32_t seed = 16219;
    for (const auto &s : shapes) {
        if (argc == 1 || (argc == 2 && std::strcmp(argv[1], s.name) == 0)) {
            screen(s, seed);
            found = true;
        }
        ++seed;
    }
    if (!found) {
        std::fprintf(stderr, "Usage: mm_cpu [shape]\n");
        return 2;
    }
    return 0;
}
