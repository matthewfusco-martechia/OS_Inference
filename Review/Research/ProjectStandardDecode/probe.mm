// Synthetic BF16 second-pass screen. No MLX, checkpoint, CLI or input vectors.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <time.h>
#include "config.h"

using Device = id<MTLDevice>;
using Buffer = id<MTLBuffer>;
using Library = id<MTLLibrary>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
constexpr unsigned heads=40, dim=128, blocks=256, pitch=17664, batch=40;
constexpr unsigned words=heads*dim, bytes=2*words, slots=heads*blocks;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static NSString *sha(const void* data, unsigned n) {
    uint8_t hash[32];
    CC_SHA256(data,n,hash);
    char hex[65]={};
    for (int i=0;i<32;i++) std::snprintf(hex+2*i,3,"%02x",hash[i]);
    return [NSString stringWithUTF8String:hex];
}
static Library library(Device d, NSData *data) {
    auto source=[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    check(source!=nil,"missing shader");
    auto opts=[MTLCompileOptions new];
    opts.languageVersion=MTLLanguageVersion3_1;
    opts.mathMode=MTLMathModeRelaxed;
    opts.preprocessorMacros=@{@"OSCILLA_SDPA_TK4":@1};
    NSError *error=nil;
    auto lib=[d newLibraryWithSource:source options:opts error:&error];
    check(lib!=nil,error.localizedDescription.UTF8String ?: "Metal library");
    return lib;
}
static Pipeline pipeline(Device d, Library lib, NSString *name, unsigned threads) {
    auto fn=[lib newFunctionWithName:name];
    check(fn!=nil,"missing entry");
    NSError *error=nil;
    Pipeline p=[d newComputePipelineStateWithFunction:fn error:&error];
    check(p!=nil,error.localizedDescription.UTF8String ?: "Metal pipeline");
    check(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=threads &&
          p.staticThreadgroupMemoryLength<=d.maxThreadgroupMemoryLength,"unsupported geometry");
    return p;
}
static void complete(Command cb) {
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"Metal command failed");
}
static void fill(Buffer b, uint32_t seed) {
    auto p=static_cast<uint16_t*>(b.contents);
    for (unsigned i=0;i<b.length/2;i++) {
        seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
        p[i]=std::bit_cast<uint32_t>((int(seed%2049)-1024)/512.f)>>16;
    }
}
static void finite16(Buffer b, unsigned count) {
    auto p=static_cast<const uint16_t*>(b.contents);
    for (unsigned i=0;i<count;i++) check((p[i]&0x7f80)!=0x7f80,"nonfinite BF16");
}

static void run() {
    Device d=MTLCopyAllDevices().firstObject;
    if (!d) d=MTLCreateSystemDefaultDevice();
    check([d.name isEqualToString:@"Apple M5 Pro"] && [d.architecture.name hasSuffix:@"s"] &&
          NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"wrong host");
    auto queue=[d newCommandQueue];
    auto base=[NSData dataWithContentsOfFile:@"stock.metal"];
    auto alt=[NSData dataWithContentsOfFile:@"planes.metal"];
    check(queue && base && alt,"missing dependencies");
    auto stock=library(d,base);
    Pipeline first=pipeline(d,stock,@"sdpa_two_pass_1_d128_bf16",160);
    Pipeline second[2]={pipeline(d,stock,@"sdpa_two_pass_2_d128_bf16",1024),
        pipeline(d,library(d,alt),@"osc_merge_4planes_d128_bf16",1024)};
    auto alloc=[&](unsigned n) -> Buffer {
        Buffer b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b && b.length==n,"allocation");
        std::memset(b.contents,0xff,n);
        return b;
    };
    Buffer q=alloc(bytes), k=alloc(2*8*pitch*dim), v=alloc(2*8*pitch*dim);
    Buffer part=alloc(bytes*1024), sums=alloc(4*heads*1024), peaks=alloc(4*heads*1024);
    Buffer ref=alloc(bytes), dst=alloc(batch*bytes+512), params=alloc(256);
    // Parameters have the same types and values as the views in MetalBackend::submit.
    struct Constants { unsigned n,stride,step; float scale; unsigned zero,blocks; };
    auto c=static_cast<Constants*>(params.contents);
    fill(k,17311); fill(v,27463);
    NSMutableArray *rows=[NSMutableArray array];
    for (unsigned n=16385;n<=16447;n++) {
        @autoreleasepool {
            check(attentionBlocks('s',n,5)==blocks,"changed partition");
            *c={n,pitch*128,128,1.f/std::sqrt(128.f),0,blocks};
            fill(q,94531+193*n);
            std::memset(part.contents,0xff,slots*dim*2);
            std::memset(sums.contents,0xff,slots*4);
            std::memset(peaks.contents,0xff,slots*4);
            auto cb=[queue commandBuffer];
            auto enc=[cb computeCommandEncoder];
            check(enc!=nil,"first pass encoder");
            [enc setComputePipelineState:first];
            Buffer inputs[]={q,k,v,part,sums,peaks};
            for (unsigned i=0;i<6;i++) [enc setBuffer:inputs[i] offset:0 atIndex:i];
            for (unsigned i=0;i<5;i++) [enc setBuffer:params offset:4*i atIndex:6+i];
            [enc dispatchThreadgroups:MTLSizeMake(8,1,blocks) threadsPerThreadgroup:MTLSizeMake(32,5,1)];
            [enc endEncoding];
            complete(cb);
            finite16(part,slots*dim);
            for (unsigned i=0;i<slots;i++) {
                float a=static_cast<float*>(sums.contents)[i], b=static_cast<float*>(peaks.contents)[i];
                check(std::isfinite(a) && a>0 && std::isfinite(b),"invalid softmax state");
            }
            auto state=[&]() -> NSArray* {
                return @[sha(part.contents,slots*dim*2),sha(sums.contents,slots*4),sha(peaks.contents,slots*4)];
            };
            NSArray *before=state();
            NSMutableArray *times=[NSMutableArray array];
            auto merge=[&](unsigned arm, bool oracle, bool timing) {
                @autoreleasepool {
                    Buffer out=oracle ? ref : dst;
                    std::memset(out.contents,0xff,out.length);
                    auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    auto cmd=[queue commandBuffer];
                    auto e=[cmd computeCommandEncoder];
                    check(e!=nil,"merge encoder");
                    for (unsigned i=0;i<(oracle?1u:batch);++i) {
                        [e setComputePipelineState:second[arm]];
                        [e setBuffer:part offset:0 atIndex:0];
                        [e setBuffer:sums offset:0 atIndex:1];
                        [e setBuffer:peaks offset:0 atIndex:2];
                        [e setBuffer:out offset:(oracle ? 0 : 256+i*bytes) atIndex:3];
                        [e setBuffer:params offset:20 atIndex:4];
                        [e setBuffer:params offset:16 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
                    }
                    [e endEncoding];
                    complete(cmd);
                    uint64_t host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
                    if (oracle) { finite16(ref,words); return; }
                    check(cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime &&
                          std::isfinite(cmd.GPUEndTime),"invalid completion time");
                    long long gpu=std::llround(1.e9*(cmd.GPUEndTime-cmd.GPUStartTime));
                    check(gpu>0 && uint64_t(gpu)<=host,"command interval");
                    auto p=static_cast<uint8_t*>(dst.contents);
                    for (unsigned i=0;i<256;i++)
                        check(p[i]==255 && p[256+batch*bytes+i]==255,"output guard");
                    for (unsigned i=0;i<batch;i++)
                        check(!std::memcmp(p+256+i*bytes,ref.contents,bytes),"changed BF16 word");
                    if (timing) [times addObject:@[@(arm),@(gpu),@(host)]];
                }
            };
            merge(0,true,false);
            merge(0,false,false); merge(1,false,false);
            for (unsigned arm:order) merge(arm,false,true);
            check([before isEqualToArray:state()],"modified input");
            [rows addObject:@{@"n":@(n),@"input":before,@"oracle":sha(ref.contents,bytes),
                              @"words":@(18*words*batch),@"times":times}];
        }
    }
    NSDictionary *report=@{@"schema":@1, @"device":d.name, @"partition":@"s", @"blocks":@(blocks),
        @"pitch":@(pitch), @"heads":@(heads), @"batch":@(batch), @"rows":rows,
        @"sources":@[sha(base.bytes,base.length),sha(alt.bytes,alt.length)]};
    NSData *data=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nullptr];
    check(data && std::fwrite(data.bytes,1,data.length,stdout)==data.length && std::fputc('\n',stdout)!=EOF,
          "failed to write output");
}
int main() {
    @autoreleasepool {
        try {
            for (const char *key : {"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE"}) {
                const char *s=std::getenv(key);
                check(s && !std::strcmp(s,"1"),"queue required");
            }
            run();
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"merge probe failed (%s)\n",e.what());
            return 1;
        }
    }
}
