// Synthetic hot operand probe only. No model, MLX runtime or system tuning.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

struct Shape {
    const char *name, *prefix;
    unsigned n, k, tiles;
    bool floatLeft;
};
#include "cases.h"

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static std::string digest(const void *data, size_t length) {
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    require(length <= UINT32_MAX, "digest input");
    CC_SHA256(data, static_cast<CC_LONG>(length), bytes);
    char hex[65] = {};
    for (int i = 0; i < 32; ++i) std::snprintf(hex + 2*i, 3, "%02x", bytes[i]);
    return hex;
}

static uint32_t mix(uint32_t index, bool left) {
    uint32_t x = (index+1u)*747796405u + (left ? 13u : 971u);
    x ^= x >> 16;
    x *= 2246822519u;
    return x ^ (x >> 13);
}

static void fill(float *p, unsigned size, bool left, bool mixed, bool fp32) {
    for (unsigned i = 0; i < size; ++i) {
        uint32_t v = mix(i, left);
        if (!mixed) {
            p[i] = (int(v % 15) - 7) * 0.125f;
        } else {
            uint32_t bits = (v & 0x807fffffu) | ((116u + v%15u) << 23);
            if (!fp32) bits &= 0xffff0000u;
            p[i] = std::bit_cast<float>(bits);
        }
    }
}

// The dyadic input products are integer multiples of 1/64. The maximum
// absolute partial sum in those units is 49 * 17408, below 2^24.
static std::vector<float> exact(const Shape& s, const float *a, const float *b) {
    std::vector<float> result(8*16*s.n);
    for (unsigned i = 0; i < 8*16; ++i) {
        for (unsigned j = 0; j < s.n; ++j) {
            float sum = 0;
            for (unsigned k = 0; k < 32; ++k)
                sum += a[i*32+k] * b[(i/16*s.n+j)*32+k];
            result[i*s.n+j] = sum * float(s.k/32);
        }
    }
    return result;
}

using Pipeline = id<MTLComputePipelineState>;
using Buffer = id<MTLBuffer>;
using Queue = id<MTLCommandQueue>;

static void runShape(id<MTLDevice> device, id<MTLLibrary> library, Queue queue,
                     const Shape& shape, const std::string& msl) {
    const auto& s = shape;
    require(s.k % 32 == 0 && s.tiles % 8 == 0, "unaligned shape");
    Pipeline pipelines[2];
    for (int m = 0; m < 2; ++m) {
        NSString *entry = [NSString stringWithFormat:@"%s_%s",s.prefix,methods[m]];
        auto fn = [library newFunctionWithName:entry];
        require(fn != nil, "missing kernel");
        NSError *error = nil;
        pipelines[m] = [device newComputePipelineStateWithFunction:fn error:&error];
        require(pipelines[m] != nil, error.localizedDescription.UTF8String ?: "pipeline");
        require(pipelines[m].threadExecutionWidth==32 &&
                pipelines[m].maxTotalThreadsPerThreadgroup>=128, "wrong SIMD width");
    }
    auto allocate = [&](size_t count) {
        Buffer b = [device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
        require(b != nil, "allocation");
        return b;
    };
    unsigned words = 16*s.n*s.tiles;
    Buffer lhs = allocate(8*16*32), rhs = allocate(8*s.n*32), out = allocate(words);
    auto *a = static_cast<float*>(lhs.contents);
    auto *b = static_cast<float*>(rhs.contents);
    auto *c = static_cast<float*>(out.contents);
    std::vector<float> reference;
    std::array<std::string,2> checksums;
    NSMutableArray *times = [NSMutableArray array];

    auto execute = [&](unsigned method, bool timed, bool capture) {
        @autoreleasepool {
            // Poison every cell to catch an omitted write. Only host command
            // preparation, queue submission and completion are timed.
            std::memset(c, 0xff, words*sizeof(float));
            uint32_t pairs = s.k/32;
            auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            require(cmd && enc, "encoder");
            [enc setComputePipelineState:pipelines[method]];
            [enc setBuffer:lhs offset:0 atIndex:0];
            [enc setBuffer:rhs offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:&pairs length:sizeof(pairs) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(s.tiles/4,1,1)
                 threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            auto host = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
            const double first = cmd.GPUStartTime, last = cmd.GPUEndTime;
            require(cmd.status==MTLCommandBufferStatusCompleted && std::isfinite(first) &&
                    std::isfinite(last) && first>0 && last>first, "missing completed GPU interval");
            auto gpu = std::llround((last-first)*1e9);
            require(gpu>0 && host>0, "zero interval");
            if (capture) {
                reference.assign(c, c + 8*16*s.n);
                for (float x : reference) require(std::isfinite(x), "nonfinite control");
            }
            for (size_t i = 0; i < words; i += reference.size()) {
                require(std::memcmp(c+i, reference.data(), reference.size()*sizeof(float))==0,
                        "FP32 bit mismatch or incomplete output");
            }
            if (timed) [times addObject:@[@(method),@(gpu),@(host)]];
        }
    };
    for (int mixed = 0; mixed < 2; ++mixed) {
        fill(a, 8*16*32, true, mixed, s.floatLeft);
        fill(b, 8*s.n*32, false, mixed, false);
        if (!mixed) reference = exact(s,a,b);
        execute(0,false,mixed);
        execute(1,false,false);
        checksums[mixed] = digest(reference.data(),reference.size()*sizeof(float));
    }
    for (unsigned m : order) execute(m,true,false);
    NSDictionary *record = @{
        @"name":[NSString stringWithUTF8String:s.name],
        @"device":device.name, @"ram_bytes":@(NSProcessInfo.processInfo.physicalMemory),
        @"source":[NSString stringWithUTF8String:msl.c_str()],
        @"dyadic":[NSString stringWithUTF8String:checksums[0].c_str()],
        @"mixed":[NSString stringWithUTF8String:checksums[1].c_str()],
        @"checked_words":@(words*(4+times.count)), @"trials":times
    };
    NSError *jsonError = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingSortedKeys error:&jsonError];
    require(data != nil, "serialization");
    require(std::fwrite(data.bytes,1,data.length,stdout)==data.length &&
            std::fputc('\n',stdout)!=EOF && std::fflush(stdout)==0, "writing record");
}

static bool flag(const char *name) {
    auto *v = std::getenv(name);
    return v && std::strcmp(v,"1")==0;
}

int main() {
    @autoreleasepool {
        try {
            require(flag("OS_LOCAL_M5_QUEUE") && flag("OS_CORE_QUEUE"), "serial M5 queue required");
            auto device = MTLCreateSystemDefaultDevice();
            require([device.name isEqualToString:@"Apple M5 Pro"] &&
                    NSProcessInfo.processInfo.physicalMemory==(48ull<<30), "wrong host");
            auto queue = [device newCommandQueue];
            NSData *data = [NSData dataWithContentsOfFile:@"hot.metal"];
            require(data && queue,"missing program or queue");
            auto hash = digest(data.bytes,data.length);
            NSString *source = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
            require(source != nil,"invalid source");
            auto options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion4_0;
            NSError *error = nil;
            auto library = [device newLibraryWithSource:source options:options error:&error];
            require(library != nil,error.localizedDescription.UTF8String ?: "Metal compile failed");
            for (const auto& shape : cases) {
                @autoreleasepool { runShape(device,library,queue,shape,hash); }
            }
            return 0;
        } catch (const std::exception& ex) {
            std::fprintf(stderr,"hot tensor probe failed (%s)\n",ex.what());
            return 1;
        }
    }
}
