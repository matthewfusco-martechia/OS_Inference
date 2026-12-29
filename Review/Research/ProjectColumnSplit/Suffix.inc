// Optional operand prototype. Concatenate only with the checked SME guard.
// No session, MTL objects, allocation, route selection or executable entry.
#if !defined(PROJECT_COLUMN_SYNTHETIC) || PROJECT_COLUMN_SYNTHETIC != 1
#error "Isolated arithmetic review only"
#endif
namespace columns {
constexpr unsigned K = 5120, D = 2176, Panels = D / 32, M = 2048;
template<class T> struct Span { T *ptr; size_t count; };
using Words = Span<const uint16_t>;
struct Weight {
    Span<const uint32_t> codes;
    Words scales, biases;
};
struct alignas(64) AGroup { uint16_t lane[K/2][32]; };
struct alignas(64) BGroup { uint16_t lane[K/2][64]; };
struct alignas(64) Pair { float gate[16][32], up[16][32]; };
struct Workspace {
    AGroup a[M/16];
    BGroup gate, up;
    Pair result[M/16];
};
struct Audit {
    unsigned rowGroup, panel;
    Pair prefix[K/16];  // One row group and one 32-channel pair only.
};
static_assert(sizeof(Workspace) == 22151168 && sizeof(Pair) == 4096);

struct Range { uintptr_t lo, hi; };
template<class T> bool add(Range *out, unsigned &n, Span<T> s, size_t count) {
    if (!s.ptr || s.count != count || n >= 11) return false;
    const auto base = reinterpret_cast<uintptr_t>(s.ptr);
    if (base % alignof(T) || count > (UINTPTR_MAX - base) / sizeof(T)) return false;
    const auto end = base + count * sizeof(T);
    for (unsigned i = 0; i < n; ++i)
        if (out[i].lo < end && base < out[i].hi) return false;
    out[n++] = {base,end};
    return true;
}

bool usable(uint16_t bits) {
    unsigned e = (bits >> 7) & 255;
    return (e > 0 && e < 255) || !(bits & 0x7fff);
}
float widen(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float out;
    memcpy(&out, &bits, sizeof(bits));
    return out;
}
bool round_word(float x, uint16_t &dst) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t magnitude = u & 0x7fffffffu;
    if ((magnitude && magnitude < 0x00800000u) || magnitude >= 0x7f800000u)
        return false;
    dst = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    return usable(dst);
}

// All three spans start at checkpoint row 15232, with no copied RHS.
bool expand(Weight w, unsigned p, BGroup &b) {
    for (unsigned j = 0; j < 32; ++j) {
        const unsigned row = 32*p + j;
        for (unsigned g = 0; g < K/64; ++g) {
            const unsigned coefficient = row*(K/64) + g;
            const uint16_t s = w.scales.ptr[coefficient], z = w.biases.ptr[coefficient];
            const unsigned e = (s >> 7) & 255;
            if ((e < 5 && (s & 0x7fff)) || e > 249 || !usable(z)) return false;
            const float scale = widen(s), bias = widen(z);
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned word = g*8+i;
                uint32_t bits = w.codes.ptr[row*(K/8) + word];
                for (unsigned h = 0; h < 4; ++h, bits >>= 8) {
                    uint16_t *pair = b.lane[word*4+h] + 2*j;
                    if (!round_word(scale * float(bits & 15u) + bias, pair[0]) ||
                        !round_word((scale * 0.0625f) * float(bits & 240u) + bias, pair[1]))
                        return false;
                }
            }
        }
    }
    return true;
}

// Four resident ZA tiles, a single stream entry per RHS panel. Never split K.
// The caller optionally requests every FP32 prefix of a single paired tile.
__arm_new("za") __arm_locally_streaming
__attribute__((noinline, target("sme2,bf16")))
bool multiply(Workspace &w, Audit *audit) {
    if (svcntsb() != 64 || svcntsw() != 16) return false;
    uint64_t flags;
    __asm__ volatile("mrs %0, fpcr" : "=r"(flags) : : "memory");
    if (flags) return false;
    const svbool_t h = svptrue_b16(), f = svptrue_b32();
    for (unsigned t = 0; t < M/16; ++t) {
        svzero_za();
        for (unsigned k = 0; k < K/16; ++k) {
            for (unsigned i = 8*k; i < 8*k+8; ++i) {
                const auto a = svreinterpret_bf16_u16(svld1_u16(h, w.a[t].lane[i]));
                const auto *g = w.gate.lane[i], *u = w.up.lane[i];
                svmopa_za32_bf16_m(0,h,h,a,svreinterpret_bf16_u16(svld1_u16(h,g)));
                svmopa_za32_bf16_m(1,h,h,a,svreinterpret_bf16_u16(svld1_u16(h,g+32)));
                svmopa_za32_bf16_m(2,h,h,a,svreinterpret_bf16_u16(svld1_u16(h,u)));
                svmopa_za32_bf16_m(3,h,h,a,svreinterpret_bf16_u16(svld1_u16(h,u+32)));
            }
            if (audit && t == audit->rowGroup) {
                for (unsigned r = 0; r < 16; ++r) {
                    svst1_hor_za32(0,r,f,audit->prefix[k].gate[r]);
                    svst1_hor_za32(1,r,f,audit->prefix[k].gate[r]+16);
                    svst1_hor_za32(2,r,f,audit->prefix[k].up[r]);
                    svst1_hor_za32(3,r,f,audit->prefix[k].up[r]+16);
                }
            }
        }
        for (unsigned r = 0; r < 16; ++r) {
            svst1_hor_za32(0,r,f,w.result[t].gate[r]);
            svst1_hor_za32(1,r,f,w.result[t].gate[r]+16);
            svst1_hor_za32(2,r,f,w.result[t].up[r]);
            svst1_hor_za32(3,r,f,w.result[t].up[r]+16);
        }
    }
    __asm__ volatile("mrs %0, fpcr" : "=r"(flags) : : "memory");
    return flags == 0;
}

// Keep all input views immutable through both owners' completion. The caller
// must prove their backing, role and offset. A failed invocation poisons the
// entire candidate. Never publish a partial stripe or retry an advanced cache.
bool suffix(unsigned m, Words x, Weight gate, Weight up, Span<uint16_t> gout,
            Span<uint16_t> uout, Workspace *mem, Audit *audit) {
    if (!(m == 2048 || m == 2047 || m == 2044 || m == 2043) ||
        !machine() || fpcr() != 0) return false;
    Range ranges[11];
    unsigned n = 0;
    if (!add(ranges,n,x,m*K) || !add(ranges,n,gout,m*D) || !add(ranges,n,uout,m*D) ||
        !add(ranges,n,Span<Workspace>{mem,1},1)) return false;
    for (unsigned i = 0; i < 2; ++i) {
        Weight w = i ? up : gate;
        if (!add(ranges,n,w.codes,D*(K/8)) || !add(ranges,n,w.scales,D*(K/64)) ||
            !add(ranges,n,w.biases,D*(K/64))) return false;
    }
    if (audit && (!add(ranges,n,Span<Audit>{audit,1},1) ||
                  audit->panel >= Panels || audit->rowGroup >= M/16)) return false;
    for (unsigned r = 0; r < M; ++r) {
        for (unsigned k = 0; k < K; ++k) {
            uint16_t word = r < m ? x.ptr[r*K+k] : 0;
            if (!usable(word)) return false;
            mem->a[r/16].lane[k/2][2*(r%16)+k%2] = word;
        }
    }
    for (unsigned p = 0; p < Panels; ++p) {
        if (!expand(gate,p,mem->gate) || !expand(up,p,mem->up) ||
            !multiply(*mem, audit && audit->panel == p ? audit : nullptr)) return false;
        for (unsigned r = 0; r < m; ++r) {
            const auto &tmp = mem->result[r/16];
            for (unsigned j = 0; j < 32; ++j) {
                unsigned dest = r*D + 32*p + j;
                if (!round_word(tmp.gate[r%16][j], gout.ptr[dest]) ||
                    !round_word(tmp.up[r%16][j], uout.ptr[dest])) return false;
            }
        }
    }
    return fpcr() == 0;
}
} // namespace columns
