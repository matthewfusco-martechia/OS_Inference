#include "OscillaInkling.h"
#include "Inkling/Dispatch.hpp"
#include <cassert>
#include <vector>

struct Fixture {
    unsigned submitted=0, read=0, drains=0;
    int fail=-1;
    std::vector<unsigned> tokens;
    OscInklingBackend adapter() {
        return {this, [](void *p,unsigned n) {
            auto& s=*static_cast<Fixture*>(p);
            assert(n==s.submitted && s.submitted-s.read<2);
            if(s.fail==int(n)) return false;
            ++s.submitted;
            return true;
        }, [](void *p,unsigned *t) {
            auto& s=*static_cast<Fixture*>(p);
            if(s.read>=s.submitted) return false;
            *t=s.tokens.at(s.read++);
            return true;
        }, [](void *p) {++static_cast<Fixture*>(p)->drains; return true;}};
    }
};
int main(){
    auto keep=[](void*,unsigned){return true;};
    Fixture f;
    f.tokens={1,2,200006,4};
    assert(osc_inkling_generate(f.adapter(),8,keep,nullptr));
    assert(f.read==3 && f.submitted==4 && f.drains==1);
    f={}; f.tokens={4};
    assert(osc_inkling_generate(f.adapter(),1,keep,nullptr) && f.read==1);
    f={}; f.tokens={1,3};
    assert(osc_inkling_generate(f.adapter(),8,[](void*,unsigned){return false;},nullptr));
    assert(f.read==1 && f.drains==1);
    f={}; f.fail=1;
    assert(!osc_inkling_generate(f.adapter(),2,keep,nullptr) && f.drains==1);
    f={}; f.tokens={200058};
    assert(!osc_inkling_generate(f.adapter(),1,keep,nullptr) && f.drains==1);
    assert(!osc_inkling_generate(f.adapter(),0,keep,nullptr));
    for(int b:{2,3}) for(bool d:{false,true}) {
        auto p=oscilla::inkling::projection(b,d);
        assert(p.threads()%p.block()==0 && p.threads()/32*p.rows==2304);
    }

    using namespace oscilla::inkling;
    struct Recorder {
        int pass=0;
        void project(Projection p, bool down) {
            assert(p.threads()%p.block()==0 && p.threads()/32*p.rows==2304);
            assert(down ? pass==1 || pass==2 : pass==0);
            pass=down ? pass+10 : pass+1;
        }
        void activate() {assert(pass==1); ++pass;}
    };
    for(auto fusion : {Fusion::off,Fusion::paired,Fusion::wide,Fusion::small}) {
        for(int gate:{2,3}) for(int down:{2,3}) {
            Recorder r;
            encode(r,gate,down,fusion);
            assert(r.pass==(fusion==Fusion::off ? 12 : 11));
        }
    }
}
