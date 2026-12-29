// Sensor input is always synthetic. Coefficients are raw finite BF16 words.
#include <metal_stdlib>
using namespace metal;

inline float widen16(ushort h) { return as_type<float>(uint(h) << 16); }
inline ushort nearest16(float x) {
    uint b = as_type<uint>(x);
    return ushort((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
inline float tree32(float x) {
    x += simd_shuffle_xor(x,ushort(16));
    x += simd_shuffle_xor(x,ushort(8));
    x += simd_shuffle_xor(x,ushort(4));
    x += simd_shuffle_xor(x,ushort(2));
    x += simd_shuffle_xor(x,ushort(1));
    return x;
}
inline bool normalOrZero(ushort h) {
    return (h & 0x7fffu) == 0 || ((h & 0x7f80u) != 0 && (h & 0x7f80u) != 0x7f80u);
}
inline float3 loss3(float x, float q, float a, float b) {
    float product = a*q;
    float full = product+b;
    float combined = widen16(nearest16(full));
    float separate = widen16(nearest16(widen16(nearest16(product))+b));
    float3 errors = x-float3(full,combined,separate);
    return float3(tree32(errors.x*errors.x),tree32(errors.y*errors.y),tree32(errors.z*errors.z));
}

kernel void fit_coefficients(
    device const ushort *src [[buffer(0)]], device const uint *codes [[buffer(1)]],
    device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
    device ushort *proposalS [[buffer(4)]], device ushort *proposalB [[buffer(5)]],
    device uint *reason [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint i=group.x;
    ushort word=src[32*i+lane], scale=s[i], bias=b[i];
    float x=widen16(word);
    float q=float((codes[4*i+lane/8] >> (4*(lane%8))) & 15u);
    float u=tree32(q), det=32.0f*tree32(q*q)-u*u;
    uint outcome=5;
    ushort ns=scale, nb=bias;
    if (simd_all(normalOrZero(word)) && normalOrZero(scale) && normalOrZero(bias) && widen16(scale)!=0) {
        if (det==0 || simd_min(x)==simd_max(x)) outcome=2;
        else {
            float sx=tree32(x);
            float numerator=32.0f*tree32(q*x)-u*sx;
            float a=numerator/det;
            float c=(sx-a*u)/32.0f;
            ushort sa=nearest16(a), sb=nearest16(c);
            if (sa==scale && sb==bias) outcome=3;
            else if (normalOrZero(sa) && normalOrZero(sb) && widen16(sa)!=0 &&
                     ((sa^scale) & 0x8000u)==0) {
                float3 old=loss3(x,q,widen16(scale),widen16(bias));
                float3 next=loss3(x,q,widen16(sa),widen16(sb));
                if (all(isfinite(old)) && all(isfinite(next)) && all(next<old)) {
                    outcome=1; ns=sa; nb=sb;
                } else outcome=4;
            }
        }
    }
    if (lane==0) {
        proposalS[i]=ns;
        proposalB[i]=nb;
        reason[i]=outcome;
    }
}
