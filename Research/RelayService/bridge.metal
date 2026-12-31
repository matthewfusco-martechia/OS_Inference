// Shared synthetic layer plumbing. Unit RMS weights and a synthetic frequency table.
#include <metal_stdlib>
using namespace metal;

kernel void rms(const device bfloat* x [[buffer(0)]],device bfloat* y [[buffer(1)]],
                uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint base=r*5120+lane;
    float ss=0;
    for (uint i=0;i<5120;i+=32) {
        float v=float(x[base+i]);
        ss+=v*v;
    }
    float a=rsqrt(simd_sum(ss)/5120.f+1e-6f);
    for (uint i=0;i<5120;i+=32) y[base+i]=bfloat(float(x[base+i])*a);
}

kernel void add_rows(const device bfloat* x [[buffer(0)]],const device bfloat* z [[buffer(1)]],
                     device bfloat* y [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    y[i]=bfloat(float(x[i])+float(z[i]));
}

kernel void rotate_head(const device bfloat* x [[buffer(0)]],device bfloat* y [[buffer(1)]],
                        const device float* omega [[buffer(2)]],constant uint& start [[buffer(3)]],
                        uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                        uint2 count [[threadgroups_per_grid]]) {
    uint base=(g.y*count.x+g.x)*128+lane;
    float ss=0;
    for (uint i=0;i<128;i+=32) {
        float v=float(x[base+i]);
        ss+=v*v;
    }
    float a=rsqrt(simd_sum(ss)/128.f+1e-6f);
    for (uint i=0;i<64;i+=32) {
        float l=float(bfloat(float(x[base+i])*a));
        float r=float(bfloat(float(x[base+i+64])*a));
        float angle=(start+g.y)*omega[lane+i];
        float c=fast::cos(angle),s=fast::sin(angle);
        y[base+i]=bfloat(fma(l,c,-r*s));
        y[base+i+64]=bfloat(fma(r,c,l*s));
    }
}

// One independent packed state per chunk, group-contiguous. See LongContext.hpp.
kernel void append_g64(const device bfloat* key [[buffer(0)]],const device bfloat* value [[buffer(1)]],
                       device uchar* codes [[buffer(2)]],device bfloat* scales [[buffer(3)]],
                       device bfloat* biases [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const device bfloat* p=(g.y ? value : key)+64*g.x+lane*2;
    uint dest=g.x+g.y*32768;
    float x=float(p[0]), y=float(p[1]);
    float low=simd_min(min(x,y)),high=simd_max(max(0.f,max(x,y)));
    bool ascending=abs(low)>abs(high);
    float step=max((high-low)/15.f,1.e-7f)*(ascending?1.f:-1.f);
    float edge=ascending?low:high,z=round(edge/step);
    float delta=z==0 ? step : edge/z,origin=z==0 ? 0 : edge;
    if (!lane) {scales[dest]=bfloat(delta);biases[dest]=bfloat(origin);}
    uint a=uint(clamp(round((x-origin)/delta),0.f,15.f));
    uint b=uint(clamp(round((y-origin)/delta),0.f,15.f));
    codes[dest*32+lane]=uchar(a|(b<<4));
}

kernel void expand_g64(const device bfloat* key [[buffer(0)]],const device bfloat* value [[buffer(1)]],
                       const device uchar* codes [[buffer(2)]],const device bfloat* scales [[buffer(3)]],
                       const device bfloat* biases [[buffer(4)]],device bfloat* denseK [[buffer(5)]],
                       device bfloat* denseV [[buffer(6)]],constant uint& start [[buffer(7)]],
                       uint2 i [[thread_position_in_grid]]) {
    device bfloat* out=i.y?denseV:denseK;
    if (i.x<start*1024) {
        uint j=i.x+i.y*2097152;
        uint q=(uint(codes[j/2])>>(4*(j&1)))&15;
        out[i.x]=bfloat(float(q)*float(scales[j/64])+float(biases[j/64]));
    } else {
        out[i.x]=(i.y?value:key)[i.x-start*1024];
    }
}
