#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Harness.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>

extern "C" uint64_t pw_public_peak();
namespace {
using Buffer=id<MTLBuffer>;
constexpr unsigned count=240, pitch=512, active=166;
constexpr uint64_t cap=4ULL<<30;
constexpr size_t bytes=TEST_ROW*pitch;
constexpr size_t stride(unsigned i) {
    return i%3==0?64:(TEST_ROW==48640 && i%6<3?8:4);
}
constexpr uint8_t pattern(unsigned i,unsigned head) {
    return uint8_t(1+(i+31*head)%240);
}
uint64_t peak=0;
struct Aliases {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    std::array<Buffer,count> planes{};
    bool read=false;
    bool sample() const {
        peak=std::max(peak,uint64_t(device.currentAllocatedSize));
        return peak<cap;
    }
    bool wrap() {
        if (!device || !device.hasUnifiedMemory || ![device.name isEqualToString:@"Apple M5 Pro"])
            return false;
        for (unsigned i=0;i<count;++i) {
            void *base=nullptr;
            size_t length=0;
            auto token=std::shared_ptr<void>(pw_borrow(i,true,&base,&length),pw_dispose);
            if (!token || !base || length!=8*pitch*stride(i)) return false;
            Buffer b=[device newBufferWithBytesNoCopy:base length:length
                    options:MTLResourceStorageModeShared
                    deallocator:^(void *p,NSUInteger n) { pw_return(token.get(),p,n); }];
            if (!pw_wrapped(token.get(),b!=nil) || b.length!=length || b.contents!=base) return false;
            planes[i]=b;
        }
        return sample();
    }
    // Exactly one write of the active pattern before the sealed snapshot.
    // Only the explicit mutation control writes another four bytes.
    bool copy(bool initialize,bool mutation) {
        if ((initialize && mutation) || read) return false;
        auto q=[device newCommandQueue];
        auto cb=[q commandBuffer];
        auto blit=[cb blitCommandEncoder];
        auto output=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!q || !blit || !output || output.length!=bytes || !sample()) return false;
        std::memset(output.contents,0xfd,bytes);
        size_t cursor=0;
        for (unsigned i=0;i<count;++i) {
            const size_t width=stride(i);
            Buffer b=planes[i];
            if (!b || b.length!=8*pitch*width || !pw_address(i,b.contents,b.length) ||
                b.contents==output.contents || b.length>bytes-cursor) return false;
            if (initialize) {
                for (unsigned h=0;h<8;++h) {
                    [blit fillBuffer:b range:NSMakeRange(h*pitch*width,active*width) value:pattern(i,h)];
                }
            } else if (mutation && i==239) {
                [blit fillBuffer:b range:NSMakeRange((7*pitch+active-1)*width,4) value:255];
            }
            [blit copyFromBuffer:b sourceOffset:0 toBuffer:output destinationOffset:cursor size:b.length];
            cursor+=b.length;
        }
        if (cursor!=bytes) return false;
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted || cb.error || !sample()) return false;
        const auto *p=static_cast<const uint8_t*>(output.contents);
        for (unsigned i=0;i<count;++i)
            for (unsigned h=0;h<8;++h)
                for (unsigned r=0;r<pitch;++r) {
                    const auto expect=mutation && i==239 && h==7 && r==165?255:
                        (r<active?pattern(i,h):0);
                    for (unsigned b=0;b<stride(i);++b) if (*p++!=expect) return false;
                }
        read=!initialize;
        return true;
    }
};
}
extern "C" uint64_t joint_device_peak() { return std::max(peak,pw_public_peak()); }
extern "C" void *pw_buffers() {
    try {
        auto p=std::make_unique<Aliases>();
        return p->wrap() && p->copy(true,false)?p.release():nullptr;
    } catch (...) { return nullptr; }
}
extern "C" bool pw_blit(void *p,bool mutation) {
    return p && static_cast<Aliases*>(p)->copy(false,mutation);
}
extern "C" void pw_trim(void *p) {
    auto& a=*static_cast<Aliases*>(p);
    for (size_t i=0;i<count-1;++i) a.planes[i]=nil;
}
extern "C" void pw_free(void *p) { delete static_cast<Aliases*>(p); }
