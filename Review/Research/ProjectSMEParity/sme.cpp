// Synthetic CPU parity falsifier. No model, dispatcher or arithmetic fallback.
#if !defined(__APPLE__) || !defined(__aarch64__) || !defined(__clang__) || \
    __clang_major__ != 21 || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Requires Apple arm64 little-endian Clang 21"
#endif

#include <arm_sme.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>

namespace {
constexpr unsigned limit = 17408 / 16;

struct Record { uint16_t a[16][16], b[32][16]; };
struct alignas(64) Pairs { uint16_t a[8][32], b[8][64]; };
struct alignas(64) Prefix { float c[16][32]; };

static_assert(CHAR_BIT == 8 && sizeof(bfloat16_t) == 2);
static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
              FLT_MIN_EXP == -125 && FLT_MAX_EXP == 128);
static_assert(sizeof(Record) == 1536 && sizeof(Pairs) == 1536 && sizeof(Prefix) == 2048);
static Pairs operands[limit];
static Prefix prefixes[limit];

int reject(const char *reason) {
    fprintf(stderr, "SME_REJECT %s\n", reason);
    return 1;
}

bool capability(const char *key, uint64_t expected) {
    uint64_t value = 0;
    size_t n = sizeof(value);
    return sysctlbyname(key, &value, &n, nullptr, 0) == 0 &&
           (n == 4 || n == 8) && value == expected;
}

bool machine() {
    constexpr char device[] = "Apple M5 Pro";
    char brand[64] = {};
    size_t n = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &n, nullptr, 0) != 0 ||
        n < sizeof(device) || n > sizeof(brand) ||
        memcmp(brand, device, sizeof(device)) != 0) return false;
    for (size_t i = sizeof(device); i < n; ++i)
        if (brand[i] != 0) return false;
    return capability("hw.optional.arm.FEAT_SME", 1) &&
           capability("hw.optional.arm.FEAT_SME2", 1) &&
           capability("hw.optional.arm.SME_B16F32", 1) &&
           capability("hw.optional.arm.FEAT_BF16", 1) &&
           capability("hw.optional.arm.FEAT_EBF16", 1) &&
           capability("hw.optional.arm.sme_max_svl_b", 64);
}

uint64_t fpcr() {
    uint64_t x;
    __asm__ volatile("mrs %0, fpcr" : "=r"(x) : : "memory");
    return x;
}

bool pack(const Record &raw, Pairs &p) {
    for (unsigned k = 0; k < 16; ++k) {
        for (unsigned r = 0; r < 16; ++r) {
            const auto word = raw.a[r][k];
            if ((word & 0x7f80) == 0x7f80) return false;
            p.a[k / 2][2 * r + k % 2] = word;
        }
        for (unsigned c = 0; c < 32; ++c) {
            const auto word = raw.b[c][k];
            if ((word & 0x7f80) == 0x7f80) return false;
            p.b[k / 2][2 * c + k % 2] = word;
        }
    }
    return true;
}

// The only SME-enabled function. The normal arm64 entry checks all sysctls first.
// Two independent 16x16 FP32 ZA tiles retain their values across all K16 panels.
__arm_new("za") __arm_locally_streaming
__attribute__((noinline, target("sme2,bf16")))
bool evaluate(unsigned count) {
    if (svcntsb() != 64 || svcntsw() != 16) return false;
    uint64_t control;
    __asm__ volatile("mrs %0, fpcr" : "=r"(control) : : "memory");
    if (control != 0) return false;
    const svbool_t h = svptrue_b16(), w = svptrue_b32();
    svzero_za();
    for (unsigned t = 0; t < count; ++t) {
        const auto &x = operands[t];
        for (unsigned pair = 0; pair < 8; ++pair) {
            const auto a = svreinterpret_bf16_u16(svld1_u16(h, x.a[pair]));
            const auto lo = svreinterpret_bf16_u16(svld1_u16(h, x.b[pair]));
            const auto hi = svreinterpret_bf16_u16(svld1_u16(h, x.b[pair] + 32));
            svmopa_za32_bf16_m(0, h, h, a, lo);
            svmopa_za32_bf16_m(1, h, h, a, hi);
        }
        for (unsigned row = 0; row < 16; ++row) {
            svst1_hor_za32(0, row, w, &prefixes[t].c[row][0]);
            svst1_hor_za32(1, row, w, &prefixes[t].c[row][16]);
        }
    }
    __asm__ volatile("mrs %0, fpcr" : "=r"(control) : : "memory");
    return control == 0;
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2 || argv[1][0] < '1' || argv[1][0] > '9') return reject("count");
    unsigned count = 0;
    for (const char *p = argv[1]; *p; ++p) {
        if (*p < '0' || *p > '9') return reject("count");
        count = 10 * count + unsigned(*p - '0');
        if (count > limit) return reject("count");
    }
    if (!machine()) return reject("machine");
    if (fpcr() != 0) return reject("fpcr-before");
    for (unsigned i = 0; i < count; ++i) {
        Record input;
        if (fread(&input, 1, sizeof(input), stdin) != sizeof(input)) return reject("short");
        if (!pack(input, operands[i])) return reject("operand");
    }
    if (fgetc(stdin) != EOF || ferror(stdin)) return reject("trailing");
    if (fpcr() != 0 || !evaluate(count)) return reject("stream");
    if (fpcr() != 0) return reject("fpcr-after");
    for (unsigned i = 0; i < count; ++i)
        for (const auto &row : prefixes[i].c)
            for (const float &v : row) {
                uint32_t bits;
                memcpy(&bits, &v, sizeof(bits));
                if ((bits & 0x7f800000u) == 0x7f800000u) return reject("result");
            }
    if (fwrite(prefixes, sizeof(Prefix), count, stdout) != count ||
        fflush(stdout) != 0) return reject("output");
    if (fprintf(stderr, "SME_PARITY 1 %u 64 0 0\n", count) < 0 || fflush(stderr) != 0)
        return 1;
    return 0;
}
