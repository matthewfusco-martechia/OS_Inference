#pragma once
#include <bit>
#include <cstdint>
#include <vector>

namespace witness {
using U = uint32_t;
using H = uint16_t;
constexpr U M=123, N=64, K=128;
inline H bf(float value) {
    U x=std::bit_cast<U>(value);
    return H((x+0x7fffu+((x>>16)&1))>>16);
}
struct Oracle {
    std::vector<H> x, scales, biases, coeff, y;
    std::vector<U> codes, prefixes, finalWords;
    Oracle(): x(M*K), scales(N*K/64), biases(scales.size()), coeff(N*K), y(M*N),
              codes(N*K/8), prefixes(K/16*M*N), finalWords(M*N) {
        auto activation=[](int m,int k) {
            int v=((m*7+(k<32?k%16:k)*11+m*(k%16))%15)-7;
            return k>=16 && k<32 ? -v : v;
        };
        for (U m=0;m<M;++m)
            for (U k=0;k<K;++k) x[m*K+k]=bf(activation(m,k));
        for (U n=0;n<N;++n) {
            int weight[K];
            for (U k=0;k<K;++k) {
                U i=n*K+k, g=i/64;
                int s=129+int(g%7), b=-8+int(g%3);
                U q=(n*3+(k<32?k%16:k)*7+k/32*5+n*(k%16))%16;
                codes[i/8]|=q<<(4*(i%8));
                scales[g]=bf(s/128.f);
                biases[g]=bf(b);
                int raw=int(q)*s+b*128;
                coeff[i]=bf(raw/128.f);
                weight[k]=int(std::bit_cast<float>(U(coeff[i])<<16)*128);
            }
            for (U m=0;m<M;++m) {
                int sum=0;
                for (U k=0;k<K;++k) {
                    sum+=activation(m,k)*weight[k];
                    if (k%16==15)
                        prefixes[(k/16*M+m)*N+n]=std::bit_cast<U>(sum/128.f);
                }
                finalWords[m*N+n]=std::bit_cast<U>(sum/128.f);
                y[m*N+n]=bf(sum/128.f);
            }
        }
    }
};
}
