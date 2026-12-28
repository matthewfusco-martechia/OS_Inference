// Synthetic only. One command per arm, coded inputs in their normal NT layout.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <time.h>
#include "layout.h"

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Device = id<MTLDevice>;
using Queue = id<MTLCommandQueue>;
constexpr unsigned guard = 256;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static void emit(NSDictionary *obj) {
    NSData *s = [NSJSONSerialization dataWithJSONObject:obj options:NSJSONWritingSortedKeys error:nullptr];
    require(s && std::fwrite(s.bytes,1,s.length,stdout)==s.length &&
            std::fputc('\n',stdout)!=EOF && std::fflush(stdout)==0,"output");
}
static NSString *sha(const void *p, size_t size) {
    uint8_t hash[32];
    require(size<=UINT32_MAX,"size");
    CC_SHA256(p,CC_LONG(size),hash);
    char chars[65]={};
    for (unsigned j=0;j<32;++j) std::snprintf(chars+2*j,3,"%02x",hash[j]);
    return [NSString stringWithUTF8String:chars];
}
static uint16_t bf(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1u)) >> 16);
}
template<class T> static T *dataOf(Buffer b) {
    return reinterpret_cast<T*>(static_cast<uint8_t*>(b.contents)+guard);
}
static NSString *hashWords(Buffer b) {
    return sha(dataOf<uint8_t>(b),b.length-2*guard);
}
static bool intact(Buffer b) {
    const auto p = static_cast<const uint8_t*>(b.contents);
    for (unsigned i=0;i<guard;++i)
        if (p[i]!=255 || p[b.length-guard+i]!=255) return false;
    return true;
}
static Pipeline pipeline(Device d,id<MTLLibrary> lib,NSString *name) {
    NSError *error=nil;
    auto fn = [lib newFunctionWithName:name];
    require(fn!=nil,"function");
    auto p = [d newComputePipelineStateWithFunction:fn error:&error];
    require(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128 &&
            p.staticThreadgroupMemoryLength<=d.maxThreadgroupMemoryLength,"pipeline");
    return p;
}
static MPSNDArray *view(Buffer b,MPSDataType t,int rows,int cols,bool transpose) {
    auto desc=[MPSNDArrayDescriptor descriptorWithDataType:t shape:@[@1,@1,@(rows),@(cols)]];
    desc.preferPackedRows=YES;
    auto a=[[MPSNDArray alloc] initWithBuffer:b offset:guard descriptor:desc];
    require(a && a.userBuffer==b && a.dataType==t && [a lengthOfDimension:0]==cols &&
            [a lengthOfDimension:1]==rows,"base");
    if (!transpose) return a;
    auto trans=[a descriptor];
    [trans transposeDimension:0 withDimension:1];
    auto alias=[a arrayViewWithDescriptor:trans];
    require(alias && alias.dataType==t && [alias lengthOfDimension:0]==rows &&
            [alias lengthOfDimension:1]==cols,"alias");
    return alias;
}

static bool shape(Device d, Queue q, Pipeline ref32, Pipeline ref16, Pipeline cast,
                  int index, int m, int k, int n) {
    emit(@{@"begin":@(index),@"m":@(m),@"k":@(k),@"n":@(n)});
    const unsigned count=m*n, groups=k/64;
    auto alloc=[&](size_t bytes) -> Buffer {
        Buffer b=[d newBufferWithLength:bytes+2*guard options:MTLResourceStorageModeShared];
        require(b && b.contents && b.length==bytes+2*guard,"buffer");
        std::memset(b.contents,255,b.length);
        return b;
    };
    Buffer weights=alloc(n*k/2), scales=alloc(2*n*groups), biases=alloc(2*n*groups), x=alloc(2*m*k);
    Buffer oracle32=alloc(4*count), oracle16=alloc(2*count), out32=alloc(4*count), out16=alloc(2*count);
    Buffer inputs[]={weights,scales,biases,x};
    uint32_t seed=0x91a42737u + index;
    auto rand32=[&]() {
        seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5;
        return seed;
    };
    auto codes=dataOf<uint32_t>(weights);
    auto sc=dataOf<uint16_t>(scales), bi=dataOf<uint16_t>(biases), a=dataOf<uint16_t>(x);
    for (unsigned i=0;i<n*k/8;++i) codes[i]=rand32();
    for (unsigned i=0;i<n*groups;++i) {
        int v=int(rand32()%127)+64;
        sc[i]=bf((rand32()&1 ? v : -v)/4096.f);
        bi[i]=bf((int(rand32()%513)-256)/1024.f);
    }
    for (unsigned i=0;i<m*k;++i) a[i]=bf((int(rand32()%4095)-2047)/1024.f);
    // Column zero. Two rounding witnesses, one K16 cancellation and two boundary probes.
    std::memset(a,0,5*k*sizeof(*a));
    sc[0]=bf(-137.f/2048); bi[0]=bf(1); codes[0]=0xfe10;
    codes[2]=codes[4]=0;
    a[0]=a[k+2]=bf(1); a[1]=a[k+3]=bf(-1);
    a[2*k]=bf(4096); a[2*k+16]=bf(1.f/8192); a[2*k+32]=bf(-4096);
    codes[8]=0; bi[1]=bf(-.5f); a[3*k+64]=bf(1);
    codes[k/8-1]=0xc0000000u; sc[groups-1]=bf(1.f/128);
    bi[groups-1]=bf(-7.f/128); a[5*k-1]=bf(1);
    auto digests=[&]() -> NSArray* {
        return @[hashWords(weights),hashWords(scales),hashWords(biases),hashWords(x)];
    };
    NSArray *before=digests();
    auto guards=[&]() {
        for (auto b:inputs) require(intact(b),"input guard");
        require(intact(oracle32) && intact(oracle16) && intact(out32) && intact(out16),"output guard");
    };
    MPSNDArrayQuantizedMatrixMultiplication *mm=nil;
    NSArray<MPSNDArray *> *args=nil;
    MPSNDArray *dst=nil;
    auto dispatch=[&](unsigned arm, Pipeline control, Buffer target) -> NSArray* {
        std::memset(dataOf<uint8_t>(target),255,target.length-2*guard);
        if (arm) std::memset(dataOf<uint8_t>(out32),255,4*count);
        const auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        auto cb=[q commandBuffer];
        require(cb!=nil,"command");
        if (arm) {
            [mm encodeToCommandBuffer:cb sourceArrays:args resultState:nil destinationArray:dst];
            auto e=[cb computeCommandEncoder];
            require(e!=nil,"cast");
            [e setComputePipelineState:cast];
            [e setBuffer:out32 offset:guard atIndex:0];
            [e setBuffer:target offset:guard atIndex:1];
            [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];
        } else {
            auto e=[cb computeCommandEncoder];
            require(e!=nil,"reference");
            [e setComputePipelineState:control];
            for (unsigned j=0;j<4;++j) [e setBuffer:inputs[j] offset:guard atIndex:j];
            [e setBuffer:target offset:guard atIndex:4];
            const int dims[]={k,n,m};
            [e setBytes:dims length:sizeof(dims) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(n/64,(m+63)/64,1)
              threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        const auto host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        require(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"completion");
        require(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime &&
                std::isfinite(cb.GPUEndTime),"timestamps");
        const auto gpu=std::llround(1e9*(cb.GPUEndTime-cb.GPUStartTime));
        require(gpu>0 && uint64_t(gpu)<=host,"clock");
        guards();
        return @[@(arm),@(gpu),@(host)];
    };
    dispatch(0,ref32,oracle32); dispatch(0,ref16,oracle16);
    auto f=dataOf<float>(oracle32);
    auto h=dataOf<uint16_t>(oracle16);
    for (unsigned i=0;i<count;++i)
        require(std::isfinite(f[i]) && (h[i]&0x7f80)!=0x7f80 && bf(f[i])==h[i],"control cast");
    const float witness[]={136.f/2048,137.f/2048,0,-.5f,5.f/128};
    for (unsigned i=0;i<5;++i) require(f[i*n]==witness[i],"control witness");
    require([before isEqualToArray:digests()],"control input");
    NSArray *truth=@[hashWords(oracle32),hashWords(oracle16)];
    emit(@{@"inputs":before,@"oracle":truth,@"words":@(count),@"witness":@5});

    auto def=[[MPSNDArrayAffineQuantizationDescriptor alloc] initWithDataType:MPSDataTypeUInt4
              hasZeroPoint:NO hasMinValue:YES];
    require(def && def.hasMinValue && !def.hasZeroPoint &&
            def.quantizationDataType==MPSDataTypeUInt4,"affine");
    mm=[[MPSNDArrayQuantizedMatrixMultiplication alloc] initWithDevice:d
        leftQuantizationDescriptor:nil rightQuantizationDescriptor:def];
    require(mm!=nil,"backend");
    mm.alpha=1; mm.beta=0;
    args=@[view(x,MPSDataTypeBFloat16,m,k,false),view(weights,MPSDataTypeUInt4,n,k,true),
           view(scales,MPSDataTypeBFloat16,n,groups,true),view(biases,MPSDataTypeBFloat16,n,groups,true)];
    dst=view(out32,MPSDataTypeFloat32,m,n,false);
    emit(@{@"aliases":@3,@"group":@64,@"dtype":@"bf16_u4_bf16_bf16_f32"});
    dispatch(1,nil,out16);
    require([before isEqualToArray:digests()],"MPS input");
    auto c=dataOf<float>(out32);
    auto b=dataOf<uint16_t>(out16);
    unsigned bad32=0,bad16=0,nonfinite=0;
    for (unsigned i=0;i<count;++i) {
        bad32+=std::bit_cast<uint32_t>(f[i])!=std::bit_cast<uint32_t>(c[i]);
        bad16+=h[i]!=b[i];
        nonfinite+=!std::isfinite(c[i]) || (b[i]&0x7f80)==0x7f80;
    }
    NSMutableArray *miss=[NSMutableArray array];
    for (unsigned i=0;i<5;++i) if (std::memcmp(c+i*n,f+i*n,4)) [miss addObject:@(i)];
    emit(@{@"candidate":@[hashWords(out32),hashWords(out16)],@"bad32":@(bad32),
           @"bad16":@(bad16),@"nonfinite":@(nonfinite),@"witness_misses":miss});
    if (bad32 || bad16 || nonfinite) return false;
    // A warm pair, then eight counterbalanced measured pairs. Verify every dispatch.
    NSMutableArray *times=[NSMutableArray array];
    for (unsigned i=0;i<sizeof(order)/sizeof(*order);++i) {
        @autoreleasepool {
            auto stamp=dispatch(order[i],ref16,out16);
            require(!std::memcmp(h,b,2*count) && (!order[i] || !std::memcmp(f,c,4*count)),"changed output");
            [times addObject:stamp];
        }
    }
    require([before isEqualToArray:digests()] && [truth isEqualToArray:@[hashWords(oracle32),hashWords(oracle16)]],
            "changed input");
    emit(@{@"times":times,@"guards":@YES,@"inputs_unchanged":@YES});
    return true;
}

static void run() {
    Device d=MTLCreateSystemDefaultDevice();
    require([d.name isEqualToString:@"Apple M5 Pro"] && NSProcessInfo.processInfo.physicalMemory==(48ull<<30),
            "host");
    auto q=[d newCommandQueue];
    auto text=[NSData dataWithContentsOfFile:@"control.metal"];
    require(q && text,"sources");
    emit(@{@"device":d.name,@"ram":@(48ull<<30),@"source":sha(text.bytes,text.length)});
    auto opts=[MTLCompileOptions new];
    if (@available(macOS 27.0,*)) opts.languageVersion=MTLLanguageVersion4_1;
    else opts.languageVersion=MTLLanguageVersion4_0;
    opts.mathMode=MTLMathModeSafe;
    NSError *error=nil;
    auto lib=[d newLibraryWithSource:[[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding]
                options:opts error:&error];
    if (!lib) std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String ?: "control compile failed");
    require(lib!=nil,"library");
    auto ref32=pipeline(d,lib,@"mn_reference_float");
    auto ref16=pipeline(d,lib,@"mn_reference_bfloat16_t");
    auto cast=pipeline(d,lib,@"mn_round");
    for (unsigned i=0;i<sizeof(shapes)/sizeof(*shapes);++i) {
        @autoreleasepool {
            auto s=shapes[i];
            if (!shape(d,q,ref32,ref16,cast,i,s[0],s[1],s[2])) return;
        }
    }
    emit(@{@"complete":@YES});
}

int main() {
    @autoreleasepool {
        @try {
            try {
                for (auto key:{"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE"}) {
                    auto value=std::getenv(key);
                    require(value && !std::strcmp(value,"1"),"queue");
                }
                run();
                return 0;
            } catch (const std::exception& e) {
                std::fprintf(stderr,"matrix guard: %s\n",e.what());
                return 11;
            }
        } @catch (NSException *e) {
            std::fprintf(stderr,"MPS exception: %s\n",e.reason.UTF8String ?: "unknown");
            return 12;
        }
    }
}
