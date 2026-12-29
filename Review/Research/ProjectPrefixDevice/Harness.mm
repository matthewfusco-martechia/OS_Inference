#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "Backend.hpp"
#include "Harness.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unistd.h>

using namespace oscilla;
using Buffer = id<MTLBuffer>;
struct OscModel {};
extern "C" OscConfig osc_config(const OscModel *) {
    return {5120,17408,40,40,8,151936,131072,0,0,false,4};
}
void oscilla::setProjectError(const std::exception&) {}
bool oscilla::projectDecode(OscModel *,const ProjectKV&,const uint32_t *,size_t,
    const OscBuffer *,size_t,uint32_t,uint32_t,uint32_t,OscEmit,void*) { std::abort(); }

namespace {
constexpr size_t count=512;
constexpr size_t planes=240;
constexpr char scope[]="public-test";
constexpr size_t stride(size_t i) {
    return i%3==0 ? 64 : (TEST_ROW==48640 && i%6<3 ? 8 : 4);
}
struct Held {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    std::vector<Buffer> projectCache;

    // Use the exact no-copy constructor staged for the production host.
    explicit Held(const OscProjectPrefix *p) {
        require(device && device.hasUnifiedMemory, "unified Metal device");
        struct Ref { const OscProjectPrefix *observed; } info{p};
        auto *project=&info;
        for (size_t i=0;i<planes;++i) {
            auto plane=osc_project_plane(p,scope,i);
            require(plane.bytes==count*8*stride(i) && plane.data,"plane");
#include "Metal.inc"
            require(projectCache.back().contents==plane.data && projectCache.back().length==plane.bytes,
                    "unexpected Metal backing");
        }
    }
    bool copy() const {
        // One independent output, never another view of the mapping.
        const size_t bytes=count*TEST_ROW;
        auto output=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        auto q=[device newCommandQueue];
        auto cb=[q commandBuffer];
        auto blit=[cb blitCommandEncoder];
        if (!output || !blit || projectCache.size()!=planes) return false;
        memset(output.contents,0,bytes);
        size_t offset=0;
        for (Buffer b : projectCache) {
            if (!b.length || b.length>bytes-offset) return false;
            [blit copyFromBuffer:b sourceOffset:0 toBuffer:output destinationOffset:offset size:b.length];
            offset+=b.length;
        }
        if (offset!=bytes) return false;
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status!=MTLCommandBufferStatusCompleted || cb.error) return false;
        auto ptr=static_cast<const uint8_t *>(output.contents);
        for (size_t i=0;i<planes;++i) {
            size_t n=count*8*stride(i);
            if (!std::all_of(ptr,ptr+n,[i](uint8_t v){return v==uint8_t(i+1);})) return false;
            ptr+=n;
        }
        return true;
    }
};
}

extern "C" OscProjectPrefix *fixture_create(OscPrefixWatch *watch, OscPrefixKey key) {
    static OscModel metadata;
    uint32_t ids[count]={1};
    if (getpagesize()!=16384 || key.bytes!=count*TEST_ROW) return nullptr;
    auto *p=osc_prefix_create_observed(&metadata,scope,ids,count,count,watch,key);
    if (!p) return nullptr;
    bool ok=osc_project_bytes(p)==key.bytes && osc_project_capacity(p)==count;
    try {
        std::vector<uint8_t> data(count*(TEST_ROW/40));
        for (uint32_t layer=0;ok && layer<40;++layer) {
            size_t offset=0;
            for (size_t i=6*layer;i<6*layer+6;++i) {
                const size_t n=count*8*stride(i);
                if (n>data.size()-offset) throw std::runtime_error("plane bounds");
                memset(data.data()+offset,int(i+1),n);
                offset+=n;
            }
            ok=offset==data.size() && osc_project_import(p,scope,0,layer,data.data(),data.size());
        }
    } catch (...) { ok=false; }
    if (ok && osc_project_seal(p,scope)) return p;
    osc_project_destroy(p);
    return nullptr;
}
extern "C" void *fixture_wrap(const OscProjectPrefix *p) {
    try { return new Held(p); }
    catch (...) { return nullptr; }
}
extern "C" bool fixture_copy(void *raw) {
    @autoreleasepool {
        return raw && static_cast<Held *>(raw)->copy();
    }
}
extern "C" void fixture_free(void *raw) {
    delete static_cast<Held *>(raw);
}
