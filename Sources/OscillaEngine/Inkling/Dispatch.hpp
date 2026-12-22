#pragma once
#include <stdexcept>
namespace oscilla::inkling {
// The encoder adapter owns buffer lifetimes and stream ordering. This plan
// uses interleaved gate/up rows and the same top-eight IDs in both projections.
struct Projection {
    const char *name;
    int rows, groups;
    int threads() const { return 2304 / rows * 32; }
    int block() const { return groups * 32; }
};
inline Projection projection(int bits, bool down) {
    if (down && bits==2) return {"osc_d2",8,4};
    if (down && bits==3) return {"osc_d3",8,1};
    if (!down && bits==2) return {"osc_g2",4,4};
    if (!down && bits==3) return {"osc_g3",2,8};
    throw std::invalid_argument("Expected 2/3-bit expert weights");
}
enum class Fusion { off, paired, wide, small };
inline Projection fusedProjection(int bits, Fusion fusion) {
    if (fusion==Fusion::off) return projection(bits,false);
    if (fusion==Fusion::small && bits==2) return {"osc_f2s",4,2};
    if (fusion==Fusion::small && bits==3) return {"osc_f3s",2,2};
    if (bits==2) return fusion==Fusion::wide ? Projection{"osc_f2w",8,2} : Projection{"osc_f2",4,4};
    if (bits==3) return fusion==Fusion::wide ? Projection{"osc_f3w",4,4} : Projection{"osc_f3",2,8};
    throw std::invalid_argument("Expected 2/3-bit gate weights");
}
template<class Encoder>
void encode(Encoder& e, int gateBits, int downBits, Fusion fusion=Fusion::off) {
    const auto gate=fusedProjection(gateBits,fusion);
    const auto down=downBits==3 && fusion==Fusion::small ?
        Projection{"osc_d3s",8,2} : projection(downBits,true);
    e.project(gate, false);
    if (fusion==Fusion::off) e.activate();
    e.project(down, true);
}
}
