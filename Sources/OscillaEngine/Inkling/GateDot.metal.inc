// One SIMD group per dot. Preserve the exact lane order and BF16 boundary.
uint row=threadgroup_position_in_grid.x;
uint lane=thread_index_in_simdgroup;
float acc=0.f;
for (uint j=lane*4; j<4608; j+=128) {
    float4 a=float4(*reinterpret_cast<const device bfloat4*>(normed+(row/64)*4608+j));
    float4 b=float4(*reinterpret_cast<const device bfloat4*>(w+row*4608+j));
    acc+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
}
float v=simd_sum(acc);
if (lane==0) d[row]=float(bfloat(v));
