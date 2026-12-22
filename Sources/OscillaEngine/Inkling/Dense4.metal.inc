// Single vector, affine g64. Match MLX regular (K=2304, V=8) and fast
// (K=3072, V=16) qmv reductions. Rows are multiples of R*S.
constexpr uint V = K==3072 ? 16 : 8;
uint row=(threadgroup_position_in_grid.x*S+simdgroup_index_in_threadgroup)*R;
uint lane=thread_index_in_simdgroup;
float acc[R]={};
for(uint k=lane*V;k<K;k+=32*V) {
    float a[V],sum=0;
    for(uint j=0;j<V;j+=4) {
        float4 v=float4(*reinterpret_cast<const device bfloat4*>(x+k+j));
        sum+=v.x+v.y+v.z+v.w;
        a[j]=v.x; a[j+1]=v.y/16.f; a[j+2]=v.z/256.f; a[j+3]=v.w/4096.f;
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<R;++r) {
        uint meta=(row+r)*(K/64)+k/64;
        float d=0;
        for(uint j=0;j<V;j+=8) {
            ushort2 w=as_type<ushort2>(weights[(row+r)*(K/8)+(k+j)/8]);
            for(uint t=0;t<2;++t) {
                uint i=j+4*t;
                d+=a[i]*(w[t]&15)+a[i+1]*(w[t]&240)+a[i+2]*(w[t]&3840)+a[i+3]*(w[t]&61440);
            }
        }
        acc[r]+=float(sc[meta])*d+sum*float(bi[meta]);
    }
}
for(uint r=0;r<R;++r) {
    float v=simd_sum(acc[r]);
    if(lane==0) out[row+r]=bfloat(v);
}
