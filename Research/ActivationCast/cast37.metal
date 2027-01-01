#include <metal_stdlib>
using namespace metal;

kernel void activate(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    device bfloat* silu [[buffer(2)]], device bfloat* active [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    const float g = float(gate[i]);
    const bfloat ex = bfloat(metal::precise::exp(metal::abs(g)));
    const bfloat den = bfloat(1.0f + float(ex));
    const bfloat e = bfloat(1.0f / float(den));
    const bfloat s = g < 0.0f ? e : bfloat(1.0f - float(e));
    const bfloat a = bfloat(g * float(s));
    silu[i] = a;
    active[i] = bfloat(float(a) * float(up[i]));
}
