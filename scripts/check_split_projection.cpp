// Standalone Accelerate smoke test for hosts with only the Command Line Tools.
#include "OscillaEngine.h"
#include <cassert>
#include <cstdio>
#include <vector>

namespace {
OscBuffer view(std::vector<float> &data) {
    return {data.data(), data.size() * sizeof(float)};
}

void check(size_t m, size_t n, size_t k) {
    const auto cols = osc_projection_columns(m, n, k);
    assert(cols && cols < n);
    std::vector<float> x(m * k), weight(cols * k), y(m * cols, -99);
    // Two nonzero terms per dot product. Use small integer products so this
    // also detects transposition, row-stride and tail errors on unaligned M.
    for (size_t r = 0; r < m; ++r) {
        x[r * k] = float(r % 23);
        x[r * k + k - 1] = float(r % 13);
    }
    for (size_t j = 0; j < cols; ++j) {
        weight[j * k] = float(j % 11);
        weight[j * k + k - 1] = -float(j % 17);
    }
    OscBuffer bad = view(x);
    bad.bytes -= sizeof(float);
    assert(!osc_project_columns(m, n, k, bad, view(weight), view(y)));
    assert(!osc_project_columns(m, n, k, view(x), view(weight), {nullptr, view(y).bytes}));
    assert(!osc_project_columns(m, n, k, view(x), view(weight), {x.data(), view(y).bytes}));
    assert(y.front() == -99);
    assert(osc_project_columns(m, n, k, view(x), view(weight), view(y)));
    for (size_t r = 0; r < m; ++r)
        for (size_t j = 0; j < cols; ++j)
            assert(y[r * cols + j] == float((r % 23) * (j % 11)) - float((r % 13) * (j % 17)));
}
}

int main() {
    assert(!osc_projection_columns(1023, 5120, 5120));
    assert(!osc_projection_columns(2049, 5120, 5120));
    assert(!osc_projection_columns(2044, 1024, 5120));
    assert(!osc_projection_columns(2048, 151936, 5120));
    assert(!osc_projection_columns(SIZE_MAX, SIZE_MAX, SIZE_MAX));
    check(1024, 5120, 5120);
    check(2048, 17408, 5120);
    check(2044, 5120, 17408);
    check(8191, 17408, 5120);
    check(8176, 5120, 17408);
    check(8175, 5120, 5120);
    assert(!osc_project_attention_rows(6145, {}, {}, {}));
    std::vector<float> a(12 * 5120, 1), b(5120 * 5120, 0.5f), c(12 * 5120);
    assert(osc_project_attention_rows(12, view(a), view(b), view(c)));
    for (float f : c) assert(f == 2560);
    puts("Projection shapes, buffer checks and matrix results passed");
}
