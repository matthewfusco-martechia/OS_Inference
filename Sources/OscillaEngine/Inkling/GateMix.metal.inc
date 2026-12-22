// Decode only. Each SIMD group covers sixteen columns. Its eight
// four-lane sections use the same strided rank partition as vMLX.
uint lane = thread_index_in_simdgroup;
uint split = lane >> 2;
uint c = (thread_position_in_grid.x >> 5) * 16 + (lane & 3) * 4;
uint g = thread_position_in_grid.y;
uint offset = (g * 128 + split) * 2304 + c;
float4 f = 0.0f, a = 0.0f;
for (uint k = 0; k < 64; k += 8) {
    float dk = d[g * 64 + k + split];
    uint j = offset + k * 2304;
    f += dk * float4(*reinterpret_cast<const device bfloat4*>(fgw+j));
    a += dk * float4(*reinterpret_cast<const device bfloat4*>(fgw+j+64*2304));
}
float4 ft = f, at = a;
for (uint i = 1; i < 8; ++i) {
    ft += simd_shuffle(f, ushort((lane & 3) + i*4));
    at += simd_shuffle(a, ushort((lane & 3) + i*4));
}
if (split == 0) {
    int xi = (meta[1] == 1 ? 0 : g) * 2304 + c;
    int mi = (meta[0] + g) * 2304 + c;
    for (uint j=0; j<4; ++j)
        y[g*2304+c+j] = (1.f-tanh(ft[j]))*x[xi+j]+tanh(at[j])*msgs[mi+j];
}
