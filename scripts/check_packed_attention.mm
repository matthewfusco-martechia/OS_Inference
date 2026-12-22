// Exercise both Metal paths on the same affine4 inputs. Compare all pass-one
// outputs bit for bit, before any rounding in the shared reduction can hide errors.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../Sources/OscillaEngine/Metal/LongContext.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using Buffer = id<MTLBuffer>;
using Kernel = id<MTLComputePipelineState>;

static uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits >> 16;
}

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        auto options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeRelaxed;
        else options.fastMathEnabled = NO;
        NSError *error = nil;
        NSString *source = [@"#include <metal_stdlib>\nusing namespace metal;\n"
            stringByAppendingString:[NSString stringWithUTF8String:longContext]];
        auto lib = [device newLibraryWithSource:source options:options error:&error];
        if (!lib || !queue) {
            fprintf(stderr, "Cannot compile Metal kernels: %s\n", error.localizedDescription.UTF8String ?: "");
            return 1;
        }
        auto pipeline = [&](NSString *name) {
            return [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        };
        Kernel generic = pipeline(@"osc_cache_attention4"), fused = pipeline(@"osc_cache_attention4_gqa5");
        if (!generic || !fused || generic.threadExecutionWidth != 32 || fused.threadExecutionWidth != 32)
            return 1;

        const uint32_t capacity = 131072;
        const float scale = 1.0f / std::sqrt(128.0f);
        auto alloc = [&](size_t bytes) {
            return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        auto codes = [&] { return alloc(8 * capacity * 64); };
        auto params = [&] { return alloc(8 * capacity * 4); };
        std::array<Buffer, 7> inputs{alloc(40 * 128 * 2), codes(), params(), params(), codes(), params(), params()};
        std::mt19937 rng(123);
        for (int i = 0; i < 7; ++i) {
            const auto buf = inputs[i];
            if (!buf) return 1;
            auto *p = static_cast<uint16_t *>(buf.contents);
            for (size_t j = 0; j < buf.length / 2; ++j) {
                float x = (int(rng() % 2001) - 1000) * 0.001f;
                if (i == 1 || i == 4) p[j] = uint16_t(rng());
                else if (i == 0) p[j] = bf16(x * 2.5f);
                else if (i == 2 || i == 5) p[j] = bf16((j & 1 ? -1 : 1) * (0.18f + x * 0.10f));
                else p[j] = bf16(x * 1.5f);
            }
        }

        // Include partial partitions and both sides of each block-count change.
        for (uint32_t length : {8192, 8193, 32768, 32769, 65536, 65537, 131009, 131071, 131072}) {
            unsigned blocks = length <= 8192 ? 128 : length <= 32768 ? 256 : length <= 65536 ? 512 : 1024;
            size_t rows = 40 * blocks;
            auto outputs = [&] {
                return std::array<Buffer, 3>{alloc(rows * 256), alloc(rows * 4), alloc(rows * 4)};
            };
            auto a = outputs(), b = outputs();
            auto cb = [queue commandBuffer];
            auto encode = [&](Kernel pipeline, const auto& out, unsigned groups) {
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                for (int i = 0; i < 7; ++i) [enc setBuffer:inputs[i] offset:0 atIndex:i];
                for (int i = 0; i < 3; ++i) [enc setBuffer:out[i] offset:0 atIndex:7+i];
                [enc setBytes:&length length:4 atIndex:10];
                [enc setBytes:&capacity length:4 atIndex:11];
                [enc setBytes:&scale length:4 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(8,1,blocks) threadsPerThreadgroup:MTLSizeMake(32,groups,1)];
                [enc endEncoding];
            };
            for (int i = 0; i < 3; ++i) {
                if (!a[i] || !b[i]) return 1;
                std::memset(b[i].contents, 0xff, b[i].length);
            }
            encode(generic, a, 5);
            encode(fused, b, 1);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return 1;
            for (int i = 0; i < 3; ++i)
                if (std::memcmp(a[i].contents, b[i].contents, a[i].length)) {
                    fprintf(stderr, "Mismatch at length %u, output %d\n", length, i);
                    return 1;
                }
            printf("PASS %u positions, %u partitions, %zu rows identical\n", length, blocks, rows);
        }
    }
    return 0;
}
