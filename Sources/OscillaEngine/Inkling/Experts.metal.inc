#include <metal_stdlib>
using namespace metal;
// Single-token routed affine projections. Eight expert picks, group size 128.
// Keep the MLX qmv lane order, including the split three-bit fields.
template<int BITS,int K,int ROWS,int SG,bool DOWN,bool FUSE>
kernel void projection(device const float *x [[buffer(0)]],
    device const uint *weights [[buffer(1)]], device const bfloat *sc [[buffer(2)]],
    device const bfloat *bi [[buffer(3)]], device const uint *ids [[buffer(4)]],
    device float *out [[buffer(5)]], device const float *caps [[buffer(6)]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
uint lane=thread_index_in_simdgroup;
uint row0=(threadgroup_position_in_grid.x*SG+simdgroup_index_in_threadgroup)*ROWS;
uint pick=threadgroup_position_in_grid.y;
uint base=min(ids[pick],127u)*2304u+row0;
constexpr uint V=BITS==2?16:8;
float result[ROWS]={};
for(uint k=lane*V;k<K;k+=32*V){
    float a[V],sum=0;
    for(uint j=0;j<V;++j) a[j]=float(bfloat(x[(DOWN?pick*K:0)+k+j]));
    if constexpr(BITS==2){
        for(uint j=0;j<16;j+=4){
            sum+=a[j]+a[j+1]+a[j+2]+a[j+3];
            a[j+1]/=4.f; a[j+2]/=16.f; a[j+3]/=64.f;
        }
    }else{
        sum=a[0]+a[1]+a[2]+a[3]+a[4]+a[5]+a[6]+a[7];
        a[1]/=8.f; a[2]/=64.f; a[3]/=2.f; a[4]/=16.f;
        a[5]/=128.f; a[6]/=4.f; a[7]/=32.f;
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<ROWS;++r){
        uint meta=(base+r)*(K/128)+k/128;
        float dotval=0;
        if constexpr(BITS==2){
            uchar4 w=as_type<uchar4>(weights[(base+r)*(K/16)+k/16]);
            for(uint i=0;i<4;i++)
                dotval+=a[4*i]*(w[i]&3)+a[4*i+1]*(w[i]&12)+a[4*i+2]*(w[i]&48)+a[4*i+3]*(w[i]&192);
        }else{
            const device uchar* w=reinterpret_cast<const device uchar*>(weights)+(base+r)*(K*3/8)+k*3/8;
            dotval+=(w[0]&7)*a[0]; dotval+=(w[0]&56)*a[1];
            dotval+=(w[0]&192)*a[2]; dotval+=(w[1]&1)*(a[2]*256.f);
            dotval+=(w[1]&14)*a[3]; dotval+=(w[1]&112)*a[4];
            dotval+=(w[1]&128)*a[5]; dotval+=(w[2]&3)*(a[5]*256.f);
            dotval+=(w[2]&28)*a[6]; dotval+=(w[2]&224)*a[7];
        }
        result[r]+=float(sc[meta])*dotval+sum*float(bi[meta]);
    }
}
// All lanes participate in both reductions. Apply the original BF16
// boundary before consuming the adjacent gate/up pair.
if constexpr(FUSE) {
    for(uint r=0;r<ROWS;r+=2) {
        float g=float(bfloat(simd_sum(result[r])));
        float u=float(bfloat(simd_sum(result[r+1])));
        if(lane==0) {
            float a=(tanh(g/caps[0])*caps[0])*(1.f/(1.f+exp(-g)))*(tanh(u/caps[1])*caps[1]);
            out[pick*1152+(row0+r)/2]=float(bfloat(a));
        }
    }
} else {
    for(uint r=0;r<ROWS;++r) {
        float v=simd_sum(result[r]);
        if(lane==0) out[pick*2304+row0+r]=float(bfloat(v));
    }
}
}
#define PROJ(NAME,B,K,R,S,D,F) template [[host_name(NAME)]] kernel void projection<B,K,R,S,D,F>(device const float*,device const uint*,device const bfloat*,device const bfloat*,device const uint*,device float*,device const float*,uint,uint3,uint);
PROJ("osc_g2",2,2304,4,4,false,false)
PROJ("osc_g3",3,2304,2,8,false,false)
PROJ("osc_d2",2,1152,8,4,true,false)
PROJ("osc_d3",3,1152,8,1,true,false)
PROJ("osc_f2",2,2304,4,4,false,true)
PROJ("osc_f3",3,2304,2,8,false,true)
PROJ("osc_f2w",2,2304,8,2,false,true)
PROJ("osc_f3w",3,2304,4,4,false,true)
PROJ("osc_f2s",2,2304,4,2,false,true)
PROJ("osc_f3s",3,2304,2,2,false,true)
PROJ("osc_d3s",3,1152,8,2,true,false)

kernel void osc_act(device const float *gu [[buffer(0)]],
    device const float *caps [[buffer(1)]], device float *out [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    float g=gu[2*i], u=gu[2*i+1];
    float a=(tanh(g/caps[0])*caps[0])*(1.f/(1.f+exp(-g)))*(tanh(u/caps[1])*caps[1]);
    out[i]=float(bfloat(a));
}
