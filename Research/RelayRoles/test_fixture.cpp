#include "fixture.hpp"
#include <array>
#include <vector>

using namespace roles;
static float decode(H h) {return std::bit_cast<float>(U(h)<<16);}
static double round_even(float v) {
    if (v==0) return v;
    U bits=std::bit_cast<U>(v);
    H low=bits>>16;
    double a=decode(low), b=decode(low+1);
    double da=(v-a)*(v-a), db=(v-b)*(v-b);
    return da<db || (da==db && !(low&1)) ? a : b;
}

int main(){
    for (Role r: jobs) {
        std::vector<H> x(r.k),w(r.k),s(r.k/64),b(s.size());
        std::vector<U> packed(r.k/8);
        inputs(x.data(),r.k,1);
        weights(w.data(),packed.data(),s.data(),b.data(),r.k,r.seed);
        U seen=0,rounded=0;
        for (U i=0;i<r.k;++i) {
            U q=(packed[i/8]>>(4*(i%8)))&15;
            seen|=1u<<q;
            float raw=decode(s[i/64])*q+decode(b[i/64]);
            need(decode(w[i])==round_even(raw),"affine cast");
            rounded+=decode(w[i])!=raw;
            need(decode(x[i])<=1 && decode(x[i])>=-1,"X range");
        }
        need(seen==65535 && rounded>0,"fixture coverage");
        printf("%s %u %u %u %u %u\n",r.name,r.n,r.k,stripe(r,0),stripe(r,1),stripe(r,2));
    }
    U a[]={0,0x80000000,0x3f808000,0x3f818000}, poison=0xffffffffu;
    H y[]={0,0x8000,0x3f80,0x3f82};
    casts(a,y,4);
    int rejected=0;
    try { same(a,a+1,4,"expected signed-zero rejection"); }
    catch (const std::runtime_error&) {++rejected;}
    try { finite(&poison,1); }
    catch (const std::runtime_error&) {++rejected;}
    try { casts(a,y+1,1); }
    catch (const std::runtime_error&) {++rejected;}
    return rejected==3?0:1;
}
