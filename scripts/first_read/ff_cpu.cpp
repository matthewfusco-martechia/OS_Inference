// Isolated arithmetic and speed screen on the AWS M4. No inference.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <time.h>

static uint32_t bits(float a) {
    uint32_t v;
    memcpy(&v, &a, sizeof(v));
    return v;
}

static uint16_t narrow(float a) {
    uint32_t v = bits(a);
    return uint16_t((v + 0x7fff + ((v >> 16) & 1)) >> 16);
}

static BNNSNDArrayDescriptor matrix(void *ptr, int m, int n, BNNSDataType dtype) {
    BNNSNDArrayDescriptor r = {};
    r.layout = BNNSDataLayoutRowMajorMatrix;
    r.size[0] = n;
    r.size[1] = m;
    r.stride[0] = 1;
    r.stride[1] = n;
    r.data_type = dtype;
    r.data = ptr;
    return r;
}

static void screen(int m, int n, int k) {
    std::vector<float> a(m*k), b(n*k), out(m*n), ref(m*n);
    std::vector<uint16_t> x(m*k), w(n*k), y(m*n);
    std::mt19937 gen(16219);
    auto fill = [&](std::vector<float>& large, std::vector<uint16_t>& small) {
        for (size_t i = 0; i < small.size(); ++i) {
            uint32_t v = gen();
            // Varied signs, significands and exponents, all exactly BF16.
            small[i] = uint16_t((v & 0x807f) | ((112 + (v >> 28)) << 7));
            uint32_t full = uint32_t(small[i]) << 16;
            memcpy(&large[i], &full, sizeof(full));
        }
    };
    fill(a,x);
    fill(b,w);
    auto blas = [&](float *z) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k,
                    1, a.data(), k, b.data(), k, 0, z, n);
    };
    blas(ref.data());
    for (int mode = 0; mode < 4; ++mode) {
        const bool bf = mode >= 2, low = mode == 3;
        auto lhs = bf ? matrix(x.data(), m, k, BNNSDataTypeBFloat16) : matrix(a.data(), m, k, BNNSDataTypeFloat32);
        auto rhs = bf ? matrix(w.data(), n, k, BNNSDataTypeBFloat16) : matrix(b.data(), n, k, BNNSDataTypeFloat32);
        auto z = low ? matrix(y.data(), m, n, BNNSDataTypeBFloat16) : matrix(out.data(), m, n, BNNSDataTypeFloat32);
        auto bytes = mode ? BNNSMatMulWorkspaceSize(false, true, 1, &lhs, &rhs, &z, nullptr) : 0;
        std::vector<uint8_t> scratch(bytes > 0 ? bytes : 0);
        std::vector<double> times;
        for (int rep=0; rep<4 && bytes>=0; ++rep) {
            const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (!mode) blas(out.data());
            else if (BNNSMatMul(false, true, 1, &lhs, &rhs, &z, scratch.data(), nullptr)) break;
            if (rep) times.push_back((clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6);
        }
        if (times.size() != 3) {
            printf("%d %d %d mode %d unsupported\n",m,n,k,mode);
            continue;
        }
        std::sort(times.begin(), times.end());
        int fp = 0, bp = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!low) fp += bits(out[i]) != bits(ref[i]);
            bp += (low ? y[i] : narrow(out[i])) != narrow(ref[i]);
        }
        printf("%d %d %d mode %d median_ms %.2f workspace %zd fp32_diff %d bf16_diff %d\n",
               m,n,k,mode,times[1],bytes,low ? -1 : fp,bp);
        fflush(stdout);
    }
}

int main() {
    screen(8191,5504,5120);
    screen(4288,5504,5120);
    screen(4608,2560,17408);
    screen(4288,1472,17408);
}
