// Arithmetic feasibility screen only. There are no checkpoint or prompt inputs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <time.h>
#include <vector>
#include "plan.h"

using Device = id<MTLDevice>;
using Queue = id<MTLCommandQueue>;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr unsigned pad=256, group=128, panel=8*16*64;

static void verify(bool ok,const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static void record(NSDictionary *obj) {
    auto d=[NSJSONSerialization dataWithJSONObject:obj options:NSJSONWritingSortedKeys error:nullptr];
    verify(d && std::fwrite(d.bytes,1,d.length,stdout)==d.length &&
           std::fputc('\n',stdout)!=EOF && std::fflush(stdout)==0,"output");
}
static NSString *sha(const void *p,size_t size) {
    uint8_t hash[32];
    verify(size<=UINT32_MAX,"size");
    CC_SHA256(p,CC_LONG(size),hash);
    char chars[65]={};
    for (unsigned i=0;i<32;i++) std::snprintf(chars+2*i,3,"%02x",hash[i]);
    return [NSString stringWithUTF8String:chars];
}
static Pipeline pipeline(Device d,id<MTLLibrary> lib,NSString *name) {
    auto fn=[lib newFunctionWithName:name];
    verify(fn!=nil,"missing entry point");
    NSError *err=nil;
    auto p=[d newComputePipelineStateWithFunction:fn error:&err];
    verify(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=group,
           err.localizedDescription.UTF8String ?: "pipeline");
    return p;
}
static Buffer alloc(Device d,unsigned size) {
    auto b=[d newBufferWithLength:size+2*pad options:MTLResourceStorageModeShared];
    verify(b && b.contents && b.length==size+2*pad,"allocation");
    std::memset(b.contents,255,b.length);
    return b;
}
template <typename T> static T *data(Buffer b) {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(b.contents)+pad);
}
static void guards(Buffer b) {
    auto p=static_cast<const uint8_t*>(b.contents);
    for (unsigned i=0;i<pad;++i) verify(p[i]==255 && p[b.length-pad+i]==255,"guard region");
}
static NSString *identity(Buffer b) {
    guards(b);
    return sha(data<uint8_t>(b),b.length-2*pad);
}
static uint16_t bf(float v) {
    auto x=std::bit_cast<uint32_t>(v);
    return uint16_t((x+0x7fff+((x>>16)&1))>>16);
}
static void fill(Buffer b,bool lhs,unsigned kind) {
    auto p=data<uint16_t>(b);
    for (unsigned i=0;i<(b.length-2*pad)/2;++i) {
        uint32_t x=(i+1u)*747796405u+(lhs?13u:971u);
        x^=x>>16; x*=2246822519u; x^=x>>13;
        // Repeat the previous exact eighths and mixed BF16 fixtures.
        uint32_t bits=(x&0x807f0000u)|((116u+x%15u)<<23);
        float v=kind==1 ? (int(x%15)-7)*0.125f : std::bit_cast<float>(bits);
        // Seed 7 is dense mixed. The others place cancellation, half-ulp
        // and tie cases either side of K8 and K16 boundaries.
        unsigned row=i/32, seed=row/(lhs?16:64);
        if (kind==0 && seed<7) {
            unsigned position=i%32;
            if (lhs) {
                v=0.f;
                auto locations=motifs[seed];
                if (position==locations[0]) v=4096.f;
                if (position==locations[1]) v=(1+(row%4))*0x1p-13f;
                if (position==locations[2]) v=-4096.f;
                if (row&4) v=-v;
            } else v=((row&1)?-1.f:1.f)*(1+(row%7)*0x1p-7f);
        }
        p[i]=bf(v);
    }
}
static void encode(id<MTLComputeCommandEncoder> enc,Pipeline kernel,Buffer x,Buffer w,Buffer out,
                   unsigned k,unsigned tiles) {
    verify(enc && tiles%8==0,"geometry");
    unsigned steps=k/32;
    [enc setComputePipelineState:kernel];
    [enc setBuffer:x offset:pad atIndex:0];
    [enc setBuffer:w offset:pad atIndex:1];
    [enc setBuffer:out offset:pad atIndex:2];
    [enc setBytes:&steps length:sizeof(steps) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(tiles/4,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
static void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    verify(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"command failure");
}

static bool audit(Device d,Queue q,Pipeline nax,Pipeline old,Pipeline cast,
                  unsigned idx,unsigned kind) {
    unsigned k=shapes[idx][0], count=(k/16)*panel;
    record(@{@"audit":@(idx),@"fixture":@(kind)});
    Buffer x=alloc(d,8*16*32*2), w=alloc(d,8*64*32*2);
    fill(x,true,kind); fill(w,false,kind);
    NSArray *inputs=@[identity(x),identity(w)];
    Buffer f[]={alloc(d,4*count),alloc(d,4*count)};
    Buffer h[]={alloc(d,2*count),alloc(d,2*count)};
    for (unsigned arm=0;arm<2;++arm) {
        auto cb=[q commandBuffer];
        auto enc=[cb computeCommandEncoder];
        encode(enc,arm?old:nax,x,w,f[arm],k,8);
        [enc endEncoding];
        auto e=[cb computeCommandEncoder];
        verify(e!=nil,"cast encoder");
        [e setComputePipelineState:cast];
        [e setBuffer:f[arm] offset:pad atIndex:0];
        [e setBuffer:h[arm] offset:pad atIndex:1];
        [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        [e endEncoding];
        finish(cb);
        verify([inputs isEqualToArray:@[identity(x),identity(w)]],"input mutation");
        guards(f[arm]); guards(h[arm]);
    }
    const auto a=data<uint32_t>(f[0]), b=data<uint32_t>(f[1]);
    const auto ah=data<uint16_t>(h[0]), bh=data<uint16_t>(h[1]);
    unsigned bad32=0,bad16=0,first=0,nonfinite=0;
    for (unsigned i=0;i<count;++i) {
        float v=std::bit_cast<float>(a[i]);
        verify(std::isfinite(v) && bf(v)==ah[i] && (ah[i]&0x7f80)!=0x7f80,"control words");
        bad32+=a[i]!=b[i];
        bad16+=ah[i]!=bh[i];
        nonfinite+=!std::isfinite(std::bit_cast<float>(b[i])) || (bh[i]&0x7f80)==0x7f80;
        if (!first && (a[i]!=b[i] || ah[i]!=bh[i])) first=i/panel+1;
    }
    NSString *tail=sha(a+count-panel,4*panel);
    if (kind) verify([tail isEqualToString:[NSString stringWithUTF8String:prior[idx][kind-1]]],
                     "control differs from hot-01");
    record(@{@"words":@(count),@"input":inputs,@"fp32":@[identity(f[0]),identity(f[1])],
        @"bf16":@[identity(h[0]),identity(h[1])],@"reference_tail":tail,@"bad32":@(bad32),
        @"bad16":@(bad16),@"nonfinite":@(nonfinite),@"first_step":@(first)});
    return !bad32 && !bad16 && !nonfinite;
}

static void timing(Device d,Queue q,Pipeline nax,Pipeline old,unsigned idx) {
    unsigned k=shapes[idx][0],n=shapes[idx][1];
    // One 16x64 tile per SIMD group. Preserve 2048 physical output rows.
    const unsigned tiles=(2048/16)*(n/64), parts[]={tiles*11/16,tiles*5/16};
    verify(n%1024==0 && parts[0]+parts[1]==tiles,"stripe width");
    Buffer x=alloc(d,8*16*32*2), w=alloc(d,8*64*32*2);
    fill(x,true,2); fill(w,false,2);
    NSArray *inputs=@[identity(x),identity(w)];
    Buffer output[]={alloc(d,parts[0]*4096),alloc(d,parts[1]*4096)};
    std::vector<uint32_t> truth(panel);
    record(@{@"timing":@(idx),@"input":inputs,@"tiles":@[@(parts[0]),@(parts[1])]});
    for (unsigned i=0;i<sizeof(order)/sizeof(*order);++i) {
        @autoreleasepool {
            const unsigned arm=order[i];
            for (unsigned j=0;j<2;++j) std::memset(data<uint8_t>(output[j]),255,parts[j]*4096);
            const auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto cb=[q commandBuffer];
            auto e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            verify(e && e.dispatchType==MTLDispatchTypeConcurrent,"concurrent encoder unavailable");
            // NAX/NAX, NAX/classic, classic/classic. No shared writes.
            encode(e,arm==2?old:nax,x,w,output[0],k,parts[0]);
            encode(e,arm==0?nax:old,x,w,output[1],k,parts[1]);
            [e endEncoding];
            finish(cb);
            auto host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
            verify(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime &&
                   std::isfinite(cb.GPUEndTime),"GPU timestamps");
            auto gpu=std::llround(1.e9*(cb.GPUEndTime-cb.GPUStartTime));
            verify(gpu>0 && uint64_t(gpu)<=host,"GPU interval");
            if (!i) {
                std::memcpy(truth.data(),data<uint32_t>(output[0]),4*panel);
                verify([sha(truth.data(),4*panel) isEqualToString:[NSString stringWithUTF8String:prior[idx][1]]],
                       "uncaptured control");
            }
            for (unsigned j=0;j<2;++j) {
                guards(output[j]);
                for (unsigned t=0;t<parts[j];t+=8)
                    verify(!std::memcmp(data<uint32_t>(output[j])+t*1024,truth.data(),4*panel),
                           "changed FP32 output");
            }
            verify([inputs isEqualToArray:@[identity(x),identity(w)]],"input mutation");
            record(@{@"trial":@(i),@"arm":@(arm),@"gpu_ns":@(gpu),@"host_ns":@(host),
                     @"words":@(tiles*1024)});
        }
    }
}

static int run() {
    Device d=MTLCreateSystemDefaultDevice();
    verify([d.name isEqualToString:@"Apple M5 Pro"] && NSProcessInfo.processInfo.physicalMemory==(48ull<<30),
           "host");
    auto code=[NSData dataWithContentsOfFile:@"mixed.metal"];
    auto q=[d newCommandQueue];
    verify(q && code,"input");
    record(@{@"device":d.name,@"ram":@(48ull<<30),@"shader":sha(code.bytes,code.length)});
    NSError *err=nil;
    auto options=[MTLCompileOptions new];
    options.languageVersion=MTLLanguageVersion4_0;
    auto lib=[d newLibraryWithSource:[[NSString alloc] initWithData:code encoding:NSUTF8StringEncoding]
                options:options error:&err];
    verify(lib!=nil,err.localizedDescription.UTF8String ?: "compile");
    auto a=pipeline(d,lib,@"proj_helper_trace");
    auto b=pipeline(d,lib,@"classic_trace");
    auto cast=pipeline(d,lib,@"cast_trace");
    // Neither timed pipeline nor command is created unless all six comparisons passed.
    for (unsigned i=0;i<2;++i) for (unsigned kind=0;kind<3;++kind) {
        @autoreleasepool {
            if (!audit(d,q,a,b,cast,i,kind)) return 0;
        }
    }
    record(@{@"arithmetic_exact":@YES});
    auto hot=pipeline(d,lib,@"proj_helper");
    auto legacy=pipeline(d,lib,@"classic");
    for (unsigned i=0;i<2;++i) {
        @autoreleasepool { timing(d,q,hot,legacy,i); }
    }
    record(@{@"complete":@YES});
    return 0;
}
int main() {
    @autoreleasepool {
        @try {
            try {
                for (auto key:{"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE"}) {
                    auto v=std::getenv(key);
                    verify(v && !std::strcmp(v,"1"),"queue");
                }
                return run();
            } catch (const std::exception& e) {
                std::fprintf(stderr,"mixed issue check failed: %s\n",e.what());
                return 11;
            }
        } @catch (NSException *e) {
            std::fprintf(stderr,"exception: %s\n",e.reason.UTF8String ?: "unknown");
            return 12;
        }
    }
}
