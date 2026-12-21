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
template<class Encoder>
void encode(Encoder& e, int gateBits, int downBits) {
    const auto gate=projection(gateBits,false), down=projection(downBits,true);
    e.project(gate, false);
    e.activate();
    e.project(down, true);
}
}
