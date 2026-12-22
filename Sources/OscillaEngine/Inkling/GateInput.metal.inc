// One threadgroup per gate. Match the two 512-thread RMS reductions
// in the reference before broadcasting the normalized row to 64 dots.
uint g=threadgroup_position_in_grid.x;
uint tid=thread_position_in_threadgroup.x;
uint lane=thread_index_in_simdgroup;
uint sg=simdgroup_index_in_threadgroup;
int xi=(meta[1]==1 ? 0 : g)*2304;
int mi=(meta[0]+g)*2304;
threadgroup float2 partial[16];
float2 sum=0.f;
for (uint j=tid; j<2304; j+=512) {
    float2 v=float2(x[xi+j],msgs[mi+j]);
    sum+=v*v;
}
float2 subtotal=simd_sum(sum);
if (lane==0) partial[sg]=subtotal;
threadgroup_barrier(mem_flags::mem_threadgroup);
float2 total=0.f;
for (uint i=0; i<16; ++i) total+=partial[i];
float2 inv=rsqrt(total/2304.f+eps[0]);
for (uint j=tid; j<2304; j+=512) {
    normed[g*4608+j]=bfloat(x[xi+j]*inv.x);
    normed[g*4608+2304+j]=bfloat(msgs[mi+j]*inv.y);
}
