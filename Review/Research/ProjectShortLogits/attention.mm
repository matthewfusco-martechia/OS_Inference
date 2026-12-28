// Two dispatch sizes, one unmodified pipeline. Only synthetic BF16 inputs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <time.h>
#include "config.h"

using Buffer=id<MTLBuffer>;
using Pipe=id<MTLComputePipelineState>;
constexpr int width=128, heads=40, kv=8, layers=40;
struct Params {
    int b,h,d,q,k,gqa;
    float scale;
    int nq,nk,wholeQ,wholeK,tailQ,tailK,start;
    int64_t qs[3],ks[3],vs[3],os[3];
};
static_assert(sizeof(Params)==152 && offsetof(Params,qs)==56);
static void need(bool value,const char *why) {
    if (!value) throw std::runtime_error(why);
}
static NSString *sha(const void *ptr, unsigned size) {
    unsigned char bytes[32];
    CC_SHA256(ptr,size,bytes);
    char text[65]={};
    for (int i=0;i<32;i++) std::snprintf(text+i*2,3,"%02x",bytes[i]);
    return [NSString stringWithUTF8String:text];
}
static uint16_t bf(float x) {
    uint32_t u=std::bit_cast<uint32_t>(x);
    return (u+0x7fffu+((u>>16)&1u))>>16;
}
static Pipe pipeline(id<MTLDevice> d, NSData *source) {
    auto config=[MTLCompileOptions new];
    config.mathMode=MTLMathModeSafe;
    config.languageVersion=static_cast<MTLLanguageVersion>((4u<<16)+1u);
    auto text=[[NSString alloc] initWithData:source encoding:NSUTF8StringEncoding];
    need(text!=nil,"private source");
    NSError *error=nil;
    auto lib=[d newLibraryWithSource:text options:config error:&error];
    need(lib!=nil,"library");
    auto flags=[MTLFunctionConstantValues new];
    for (int index:{200,201,300,301,302,303}) {
        bool value=index==301;
        [flags setConstantValue:&value type:MTLDataTypeBool atIndex:index];
    }
    auto fn=[lib newFunctionWithName:ENTRY constantValues:flags error:&error];
    need(fn!=nil,"specialization");
    auto p=[d newComputePipelineStateWithFunction:fn error:&error];
    need(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128 &&
         !p.staticThreadgroupMemoryLength,"pipeline");
    return p;
}

static NSDictionary *run(id<MTLCommandQueue> queue, Pipe pipe, int q, int k, int pitch) {
    const int blocks=(k+31)/32, start=k-q, groups=(q+15)/16;
    need((q==26 && k==16414 && pitch==17664) || (q==42 && k==42 && pitch==1536),"case");
    Params args={1,heads,width,q,k,5,std::bit_cast<float>(0x3db504f3u),1,blocks,0,k/32,q,k%32,start,
                 {q*heads*width,q*width,width}, {kv*pitch*width,pitch*width,width},
                 {kv*pitch*width,pitch*width,width}, {q*heads*width,width,heads*width}};
    auto allocate=[&](int size) -> Buffer {
        Buffer b=[queue.device newBufferWithLength:size*2 options:MTLResourceStorageModeShared];
        need(b!=nil,"allocation");
        std::memset(b.contents,255,b.length);
        return b;
    };
    // Account for the stock shader's shifted pointers on unused groups.
    const int words=q*heads*width, stride=64*heads*width, pad=128;
    Buffer Q=allocate(words+64*width), K=allocate(kv*pitch*width), V=allocate(kv*pitch*width);
    Buffer out=allocate(pad+layers*stride), ref=allocate(pad+stride);
    auto queries=static_cast<uint16_t*>(Q.contents);
    auto keys=static_cast<uint16_t*>(K.contents);
    auto values=static_cast<uint16_t*>(V.contents);
    auto answer=static_cast<uint16_t*>(ref.contents)+pad;
    uint32_t seed=4327+q;
    auto next=[&](){
        seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
        return bf((int(seed%1025)-512)/256.f);
    };
    auto init=[&](bool known) {
        for (int i=0;i<words;i++) queries[i]=known?0:next();
        for (int h=0;h<kv;h++) for (int j=0;j<k;j++) for (int c=0;c<width;c++) {
            int at=(h*pitch+j)*width+c;
            keys[at]=next();
            values[at]=known ? bf(c<q ? float(j==start+c) : float(h+1)/8.f) : next();
        }
    };
    NSMutableArray *samples=[NSMutableArray array];
    auto command=[&](int arm,bool oracle,bool timed) {
        @autoreleasepool {
            Buffer dst=oracle?ref:out;
            const int batch=oracle?1:layers;
            std::memset(dst.contents,255,dst.length);
            uint64_t t=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto cb=[queue commandBuffer];
            auto enc=[cb computeCommandEncoder];
            need(enc!=nil,"encoder");
            for (int i=0;i<batch;i++) {
                [enc setComputePipelineState:pipe];
                [enc setBuffer:Q offset:0 atIndex:0];
                [enc setBuffer:K offset:0 atIndex:1];
                [enc setBuffer:V offset:0 atIndex:2];
                [enc setBuffer:dst offset:(pad+i*stride)*2 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1,heads,1)
                     threadsPerThreadgroup:MTLSizeMake(32,arm?groups:4,1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            uint64_t host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t;
            need(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"incomplete command");
            auto base=static_cast<uint16_t*>(dst.contents);
            for (int i=0;i<pad;i++) need(base[i]==65535,"prefix guard");
            for (int i=0;i<batch;i++) {
                auto got=base+pad+i*stride;
                for (int j=words;j<stride;j++) need(got[j]==65535,"tail guard");
                if (oracle) {
                    for (int j=0;j<words;j++) need((got[j]&0x7f80)!=0x7f80,"nonfinite oracle");
                } else need(!std::memcmp(got,answer,2*words),"BF16 mismatch");
            }
            if (timed) {
                need(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime &&
                     std::isfinite(cb.GPUEndTime),"completion timestamps");
                long long gpu=std::llround(1e9*(cb.GPUEndTime-cb.GPUStartTime));
                need(gpu>0 && uint64_t(gpu)<=host,"command clocks");
                [samples addObject:@[@(arm),@(gpu),@(host)]];
            }
        }
    };
    // Uniform scores expose every causal boundary by a separate impulse channel.
    init(true);
    command(0,true,false);
    for (int i=0;i<q;i++) for (int h=0;h<heads;h++) for (int c=0;c<width;c++) {
        float y=c<q ? float(c<=i)/float(start+i+1) : float(h/5+1)/8.f;
        need(answer[(i*heads+h)*width+c]==bf(y),"causal oracle");
    }
    command(1,false,false);
    NSString *known=sha(answer,words*2);
    init(false);
    auto hash=[&]() -> NSArray* {
        return @[sha(Q.contents,Q.length),sha(K.contents,K.length),sha(V.contents,V.length)];
    };
    NSArray *inputs=hash();
    command(0,true,false);
    command(0,false,false); command(1,false,false);
    for (int arm:order) command(arm,false,true);
    need([inputs isEqualToArray:hash()],"modified input");
    return @{@"q":@(q),@"k":@(k),@"pitch":@(pitch),@"groups":@(groups),@"blocks":@(blocks),
             @"known":known,@"oracle":sha(answer,words*2),@"input":inputs,@"samples":samples,
             @"compared_bf16":@(words*layers*19)};
}

int main() {
    @autoreleasepool {
        try {
            for (const char* name:{"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_SHORT_ROWS"}) {
                const char *v=std::getenv(name);
                need(v && !std::strcmp(v,"1"),"opt-in lock required");
            }
            need(!std::getenv("MLX_METAL_GPU_ARCH"),"architecture override");
            id<MTLDevice> d=MTLCreateSystemDefaultDevice();
            auto sys=NSProcessInfo.processInfo;
            auto os=sys.operatingSystemVersion;
            auto arch=d.architecture.name;
            need([d.name isEqualToString:@"Apple M5 Pro"] && [arch hasSuffix:@"s"] && arch.length>=3 &&
                 os.majorVersion==27 && os.minorVersion==2 && sys.physicalMemory==(48ull<<30),"host");
            int gen=[[arch substringWithRange:NSMakeRange(arch.length-3,2)] intValue];
            need(gen>=17,"NAX");
            auto queue=[d newCommandQueue];
            auto source=[NSData dataWithContentsOfFile:@"stock.metal"];
            need(queue && source,"missing input");
            auto pipe=pipeline(d,source);
            auto a=run(queue,pipe,26,16414,17664);
            auto b=run(queue,pipe,42,42,1536);
            NSDictionary *report=@{@"schema":@1,@"device":d.name,@"gen":@(gen),@"source":sha(source.bytes,source.length),
                                   @"batch":@(layers),@"rows":@[a,b]};
            auto raw=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nullptr];
            need(raw && std::fwrite(raw.bytes,1,raw.length,stdout)==raw.length && std::fputc('\n',stdout)!=EOF,"write");
            return 0;
        } catch (const std::exception &e) {
            std::fprintf(stderr,"short attention probe failed (%s)\n",e.what());
            return 1;
        }
    }
}
