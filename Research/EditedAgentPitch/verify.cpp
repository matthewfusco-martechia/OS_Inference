#include "Layout.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace osc::edited;

static void check(bool pass) {
    if (!pass) throw std::runtime_error("edited tail layout check failed");
}

static Request fixture(unsigned a, unsigned b) {
    return {32704,16352,30660,64,32,64,4,16384,a,b,limit,0};
}

static constexpr Bounds direct{true,true,true,true,true,true};

static void policy() {
    for (auto a: {compact,stock}) for (auto b: {compact,stock}) {
        const auto r=fixture(a,b);
        const auto result=estimate(r,direct);
        check(result.status==((a==compact && b==compact) ? Status::FitsGeometry : Status::Over));
        std::printf("ledger %u %u %llu %llu\n",a,b,
                    static_cast<unsigned long long>(result.total),
                    static_cast<unsigned long long>(result.remaining));
    }
    auto r=fixture(compact,compact);
    auto x=estimate(r,direct);
    r.ceiling=x.total-1;
    check(estimate(r,direct).status==Status::Over);
    r.ceiling=x.total;
    check(estimate(r,direct).status==Status::FitsGeometry);
    r.ceiling=limit;
    r.otherKV=x.remaining;
    check(estimate(r,direct).status==Status::FitsGeometry);
    ++r.otherKV;
    check(estimate(r,direct).status==Status::Over);
    r.otherKV=std::numeric_limits<Bytes>::max();
    check(estimate(r,direct).status==Status::Unsupported);
    r.otherKV=0;
    for (auto field: {&Bounds::exactMapping,&Bounds::distinctBackings,&Bounds::directWrap,
                      &Bounds::maxOneSparePage,&Bounds::allOwnersCounted,&Bounds::reserveProtected}) {
        auto f=direct;
        f.*field=false;
        check(estimate(r,f).status==Status::Unsupported);
    }
    for (auto field: {&Request::input,&Request::reusable,&Request::authorized,&Request::outputLimit,
                      &Request::keyGroup,&Request::valueGroup,&Request::bits,&Request::pageBytes,
                      &Request::aPitch,&Request::bPitch}) {
        auto bad=r;
        ++(bad.*field);
        check(estimate(bad,direct).status==Status::Unsupported);
    }
    r.ceiling=limit+1;
    check(estimate(r,direct).status==Status::Unsupported);
}

static void descriptors() {
    for (unsigned i=0;i<planes;++i) {
        for (auto pitch: {compact,stock,mapping,chat}) {
            auto p=layout(pitch,i);
            const View good{p.stride,p.logical,p.wrap,p.wrap,0};
            check(matches(pitch,i,good));
            for (auto field:{&View::headStride,&View::logicalBytes,&View::wrapBytes,
                             &View::ownerBytes,&View::byteOffset}) {
                auto bad=good;
                ++(bad.*field);
                check(!matches(pitch,i,bad));
            }
            auto padded=good;
            padded.ownerBytes+=page;
            check(matches(pitch,i,padded)==(pitch!=mapping));
            padded.wrapBytes+=page;
            check(!matches(pitch,i,padded));
            padded.wrapBytes-=page;
            padded.ownerBytes+=page;
            check(!matches(pitch,i,padded));
        }
    }
    check(!layout(0,0).row && !layout(compact,planes).row);
    constexpr auto invalid=std::numeric_limits<Bytes>::max();
    check(offset(compact,0,8,0)==invalid && offset(compact,0,0,compact)==invalid);
    check(offset(0,0,0,0)==invalid && offset(compact,planes,0,0)==invalid);
}

// One plane of each type is enough to test the same byte arithmetic in all
// forty layers. The reference deliberately uses the stock pitch and a flat
// append source independent of the proposed addressing routine.
static void exercise(unsigned i) {
    constexpr unsigned width[6]={64,8,8,64,4,4};
    const unsigned w=width[i];
    const auto p=layout(compact,i);
    check(p.row==w && p.wrap%page==0 && p.wrap>=p.logical && p.wrap-p.logical<page);
    constexpr unsigned char poison=251;
    std::vector<unsigned char> data(p.wrap+page,poison);
    std::vector<unsigned char> old(heads*stock*w,poison);
    for (unsigned h=0;h<heads;++h) {
        for (unsigned r=0;r<active;++r) {
            auto where=offset(compact,i,h,r);
            check(where==(Bytes{h}*compact+r)*w && where+w<=p.logical);
            for (unsigned j=0;j<w;++j) {
                unsigned char v=static_cast<unsigned char>((h*29+r*37+j*13+i*11)%251);
                old[(h*stock+r)*w+j]=v;
                data[where+j]=v;
            }
        }
    }
    const auto untouched=[](unsigned char x){return x==poison;};
    for (unsigned h=0;h<heads;++h) {
        const auto begin=data.begin()+h*compact*w;
        check(std::equal(begin,begin+active*w,old.begin()+h*stock*w));
        check(std::all_of(begin+active*w,begin+compact*w,untouched));
    }
    check(std::all_of(data.begin()+p.logical,data.end(),untouched));
    // Extending each head to an eighth of the padded allocation is wrong.
    if (p.logical!=p.wrap) {
        auto wrong=View{p.wrap/heads,p.logical,p.wrap,p.wrap,0};
        check(!matches(compact,i,wrong));
        check(data[wrong.headStride]!=data[p.stride]);
    }
    std::printf("plane %u %llu %llu %llu\n",i,
                static_cast<unsigned long long>(p.stride),
                static_cast<unsigned long long>(p.logical),
                static_cast<unsigned long long>(p.wrap));
}

int main() {
    policy();
    descriptors();
    for (unsigned i=0; i<6; ++i) exercise(i);
}
