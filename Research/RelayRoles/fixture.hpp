#pragma once
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace roles {
using H=uint16_t;
using U=uint32_t;
constexpr U M=2048, D=5120, HIDDEN=17408, S=32;
struct Role {const char* name; U n,k,seed;};
constexpr Role jobs[]={{"query",D,D,1},{"key",1024,D,2},{"value",1024,D,3},
                       {"output",D,D,4},{"gate",HIDDEN,D,5},{"up",HIDDEN,D,6},
                       {"down",D,HIDDEN,7}};
constexpr size_t limit=2ull<<30, guard=256;
constexpr U stripe(Role r,U i) {
    return i==0?0:i==1?S*(1+(r.seed*37)%(r.n/S-2)):r.n-S;
}
inline void need(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline H bf(float f) {
    U x=std::bit_cast<U>(f);
    return H((x+32767+((x>>16)&1))>>16);
}
inline U mix(U v) {
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    return v^(v>>16);
}
inline void inputs(H* x,U count,U seed) {
    for (U i=0;i<count;++i) x[i]=bf((int(mix(i+seed*1234567)%255)-127)/128.f);
}
inline void weights(H* expanded,U* words,H* scales,H* biases,U count,U seed) {
    for (U g=0;g<count/64;++g) {
        U h=mix(g+seed*98627);
        float s=(129+(h&63))/65536.f, b=-(int(128+((h>>6)&63)))/8192.f;
        scales[g]=bf(s); biases[g]=bf(b);
        for (U j=0;j<8;++j) {
            U index=8*g+j, bits=mix(index+seed*12711111u);
            words[index]=bits;
            for (U k=0;k<8;++k) expanded[index*8+k]=bf(s*((bits>>(4*k))&15)+b);
        }
    }
}
inline void same(const void* a,const void* b,size_t n,const char* label) {
    if (memcmp(a,b,n)==0) return;
    auto l=static_cast<const unsigned char*>(a), r=static_cast<const unsigned char*>(b);
    for (size_t j=0;j<n;++j) if (l[j]!=r[j]) {
        fprintf(stderr,"%s byte=%zu lhs=%02x rhs=%02x\n",label,j,l[j],r[j]);
        break;
    }
    throw std::runtime_error(label);
}
inline void finite(const U* p,U n) {
    U bad=0;
    for (U j=0;j<n;++j) bad|=((p[j]&0x7f800000u)==0x7f800000u);
    need(!bad,"nonfinite or unwritten FP32");
}
inline void casts(const U* p,const H* y,U n) {
    finite(p,n);
    for (U i=0;i<n;++i)
        need(bf(std::bit_cast<float>(p[i]))==y[i] && (y[i]&0x7f80)!=0x7f80,"BF16 cast");
}
}
