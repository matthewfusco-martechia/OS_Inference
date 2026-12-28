// Synthetic correctness probe. The compiler sees the transformed native
// header verbatim. The single extra kernel exposes both float4 decoders.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include "LongContext.hpp"
#include "expected.hpp"
#include "identity.hpp"

static constexpr unsigned H=8, Q=40, D=128, N=std::size(positions), blocks=32, length=33;
static constexpr unsigned guard=256, planeSize[]={64,8,8,64,8,8}, resultSize[]={256,4,4};
static constexpr unsigned slots=Q*blocks;
static constexpr uint8_t sentinel=0xa5;
static_assert(std::size(samples)==32 && capacity==33792 && N==43);

using Device = id<MTLDevice>;
using Encoder = id<MTLComputeCommandEncoder>;

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static unsigned differences(const void *a,const void *b,unsigned size) {
    auto x=static_cast<const uint8_t*>(a), y=static_cast<const uint8_t*>(b);
    unsigned n=0;
    for (unsigned i=0;i<size;++i) n+=x[i]!=y[i];
    return n;
}
static unsigned changed(const uint8_t* p,unsigned n) {
    return unsigned(n-std::count(p,p+n,sentinel));
}
static uint16_t bf(float value) {
    auto x=std::bit_cast<uint32_t>(value);
    return uint16_t((x+0x7fff+((x>>16)&1))>>16);
}
static const Sample& get(unsigned r,unsigned head,unsigned side,unsigned g) {
    return samples[(13*r+11*head+17*side+g)%32];
}
static float originalValue(unsigned r,unsigned head,unsigned channel) {
    const auto& s=get(r,head/5,1,channel/32);
    return std::bit_cast<float>(s.decoded[channel%32]);
}

struct Plane {
    id<MTLBuffer> buffer=nil;
    unsigned bytes=0;
    void init(Device device,unsigned n) {
        bytes=n;
        buffer=[device newBufferWithLength:bytes+2*guard options:MTLResourceStorageModeShared];
        require(buffer!=nil,"allocation");
        std::memset(buffer.contents,sentinel,bytes+2*guard);
    }
    uint8_t* data() const { return static_cast<uint8_t*>(buffer.contents)+guard; }
    unsigned damage() const { return changed(data()-guard,guard)+changed(data()+bytes,guard); }
    void bind(Encoder e,unsigned index,unsigned offset=0) const {
        require(offset<bytes && !(offset%256),"binding alignment");
        [e setBuffer:buffer offset:guard+offset atIndex:index];
    }
};

static void exercise(Device d) {
    auto opts=[MTLCompileOptions new];
    opts.languageVersion=MTLLanguageVersion3_1;
    opts.mathMode=MTLMathModeRelaxed;
    opts.preprocessorMacros=@{@"OSCILLA_SDPA_TK4":@1};
    std::string source="#include <metal_stdlib>\n#include <metal_simdgroup>\n"
                       "using namespace metal;\ntypedef bfloat bfloat16_t;\n";
    source+=longContext;
    source+=R"msl(
kernel void g32_observe(
    device const ushort* kc [[buffer(0)]], device const bfloat* ks [[buffer(1)]],
    device const bfloat* kb [[buffer(2)]], device const ushort* vc [[buffer(3)]],
    device const bfloat* vs [[buffer(4)]], device const bfloat* vb [[buffer(5)]],
    device float4* keys [[buffer(6)]], device float4* vals [[buffer(7)]],
    constant uint& capacity [[buffer(8)]], constant uint& position [[buffer(9)]],
    uint2 tid [[thread_position_in_grid]]) {
    uint index = tid.y * capacity + position;
    keys[tid.y*32+tid.x] = osc_unpack4(kc,ks,kb,index,tid.x);
    vals[tid.y*32+tid.x] = osc_unpack4(vc,vs,vb,index,tid.x);
}
)msl";
    NSError *error=nil;
    auto lib=[d newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:opts error:&error];
    if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal compiler");
    auto pipeline=[&](NSString *name,unsigned count) {
        auto fn=[lib newFunctionWithName:name];
        require(fn!=nil,"function");
        NSError *why=nil;
        auto p=[d newComputePipelineStateWithFunction:fn error:&why];
        require(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=count,"pipeline");
        return p;
    };
    auto append=pipeline(@"osc_cache_append4",32), observe=pipeline(@"g32_observe",32);
    auto generic=pipeline(@"osc_cache_attention4",160), grouped=pipeline(@"osc_cache_attention4_gqa5",32);
    Plane input[2], cache[6], dense[2], query, state[2][3];
    for (unsigned i=0;i<6;++i) cache[i].init(d,capacity*H*planeSize[i]);
    for (unsigned side=0;side<2;++side) {
        input[side].init(d,N*H*D*2);
        dense[side].init(d,N*H*D*4);
        for (unsigned i=0;i<3;++i) state[side][i].init(d,2*slots*resultSize[i]);
        for (unsigned r=0;r<N;++r) for (unsigned h=0;h<H;++h) for (unsigned g=0;g<4;++g)
            std::memcpy(input[side].data()+((r*H+h)*4+g)*64,get(r,h,side,g).input,64);
    }
    query.init(d,2*Q*D*2);
    std::array<uint16_t,2*Q*D> queries{};
    for (unsigned j=0;j<Q*D;++j) queries[Q*D+j]=bf(float(int((j*11+j/D)%25)-12)/16.f);
    std::memcpy(query.data(),queries.data(),sizeof(queries));

    auto queue=[d newCommandQueue];
    auto cb=[queue commandBuffer];
    auto e=[cb computeCommandEncoder];
    require(e!=nil,"command encoder");
    for (unsigned r=0;r<N;++r) {
        [e setComputePipelineState:append];
        for (unsigned i=0;i<2;++i) input[i].bind(e,i,r*H*D*2);
        for (unsigned i=0;i<6;++i) cache[i].bind(e,2+i);
        [e setBytes:&capacity length:4 atIndex:8];
        [e setBytes:&positions[r] length:4 atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(H*4,2,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    for (unsigned r=0;r<N;++r) {
        [e setComputePipelineState:observe];
        for (unsigned i=0;i<6;++i) cache[i].bind(e,i);
        for (unsigned i=0;i<2;++i) dense[i].bind(e,6+i,r*H*D*4);
        [e setBytes:&capacity length:4 atIndex:8];
        [e setBytes:&positions[r] length:4 atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(1,H,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    const float scale=1.f/std::sqrt(128.f);
    for (unsigned mode=0;mode<2;++mode) for (unsigned q=0;q<2;++q) {
        [e setComputePipelineState:(mode?grouped:generic)];
        query.bind(e,0,q*Q*D*2);
        for (unsigned i=0;i<6;++i) cache[i].bind(e,1+i);
        for (unsigned i=0;i<3;++i) state[mode][i].bind(e,7+i,q*slots*resultSize[i]);
        [e setBytes:&length length:4 atIndex:10];
        [e setBytes:&capacity length:4 atIndex:11];
        [e setBytes:&scale length:4 atIndex:12];
        [e dispatchThreadgroups:MTLSizeMake(H,1,blocks) threadsPerThreadgroup:MTLSizeMake(32,mode?1:5,1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    require(cb.status==MTLCommandBufferStatusCompleted && !cb.error,"GPU command failed");

    unsigned inactive=0, codes=0, metadata=0, unpacked=0, bad=0, wrong=0, disagreement=0;
    unsigned guards=query.damage(), inputs=differences(query.data(),queries.data(),sizeof(queries));
    std::array<bool,capacity> active{};
    for (unsigned p:positions) active[p]=true;
    for (unsigned i=0;i<6;++i) {
        guards+=cache[i].damage();
        for (unsigned h=0;h<H;++h) for (unsigned p=0;p<capacity;++p) if (!active[p])
            inactive+=changed(cache[i].data()+(h*capacity+p)*planeSize[i],planeSize[i]);
    }
    for (unsigned side=0;side<2;++side) {
        guards+=input[side].damage()+dense[side].damage();
        for (unsigned r=0;r<N;++r) for (unsigned h=0;h<H;++h) for (unsigned g=0;g<4;++g) {
            const auto& s=get(r,h,side,g);
            unsigned src=(r*H+h)*4+g, dst=(h*capacity+positions[r])*4+g;
            inputs+=differences(input[side].data()+src*64,s.input,64);
            codes+=differences(cache[3*side].data()+dst*16,s.codes,16);
            metadata+=differences(cache[3*side+1].data()+dst*2,&s.scale,2);
            metadata+=differences(cache[3*side+2].data()+dst*2,&s.bias,2);
            for (unsigned j=0;j<32;++j) {
                auto x=reinterpret_cast<const uint32_t*>(dense[side].data())[src*32+j];
                unpacked+=x!=s.decoded[j];
                bad+=!std::isfinite(std::bit_cast<float>(x));
            }
        }
    }
    for (unsigned i=0;i<3;++i) {
        guards+=state[0][i].damage()+state[1][i].damage();
        disagreement+=differences(state[0][i].data(),state[1][i].data(),state[0][i].bytes);
    }
    bool exercised=false;
    for (auto& arm:state) {
        auto partial=reinterpret_cast<const uint16_t*>(arm[0].data());
        auto sum=reinterpret_cast<const float*>(arm[1].data());
        auto peak=reinterpret_cast<const float*>(arm[2].data());
        for (unsigned i=0;i<2*slots;++i) {
            bad+=!std::isfinite(sum[i]) || !std::isfinite(peak[i]);
            if (i>=slots && peak[i]!=0) exercised=true;
            for (unsigned j=0;j<D;++j) bad+=(partial[i*D+j]&0x7f80)==0x7f80;
        }
    }
    // Zero queries assign unit unnormalized weights. Only partition
    // zero receives a second row. The other arm already matched bytewise.
    for (unsigned i=0;i<slots;++i) {
        unsigned h=i/blocks, z=i%blocks;
        wrong+=reinterpret_cast<const float*>(state[0][1].data())[i]!=(z==0?2.f:1.f);
        wrong+=reinterpret_cast<const float*>(state[0][2].data())[i]!=0;
        for (unsigned j=0;j<D;++j) {
            float x=originalValue(z,h,j);
            if (!z) x+=originalValue(blocks,h,j);
            wrong+=reinterpret_cast<const uint16_t*>(state[0][0].data())[i*D+j]!=bf(x);
        }
    }
    auto rows=[NSMutableArray array];
    for (unsigned p:positions) [rows addObject:@(p)];
    auto report=@{@"schema":@1,@"source":[NSString stringWithUTF8String:G32_IDENTITY],
        @"device":d.name,@"bits":@4,@"group_size":@32,
        @"capacity":@(capacity),@"positions":rows,@"cache_bytes":@(capacity*H*160),
        @"appended_groups":@(N*H*8),@"packed_code_bytes":@(N*H*128),@"metadata_bytes":@(N*H*32),
        @"inactive_cache_bytes":@((capacity-N)*H*160),@"guard_bytes":@(34*guard),
        @"unpacked_words":@(N*H*D*2),@"queries":@2,@"gqa_heads":@(Q),@"blocks":@(blocks),
        @"attention_length":@(length),@"compared_partial_bytes":@(2*slots*264),
        @"scalar_partial_words":@(slots*130),@"changed_input_bytes":@(inputs),
        @"changed_guard_bytes":@(guards),@"changed_inactive_bytes":@(inactive),
        @"code_byte_mismatches":@(codes),@"metadata_byte_mismatches":@(metadata),
        @"unpack_mismatches":@(unpacked),@"gqa_byte_mismatches":@(disagreement),
        @"zero_query_mismatches":@(wrong),@"nonfinite_count":@(bad),@"nonzero_exercised":@(exercised)};
    auto json=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:&error];
    require(json && std::fwrite(json.bytes,1,json.length,stdout)==json.length,"report");
    std::putchar('\n');
    require(!(inputs||guards||inactive||codes||metadata||unpacked||disagreement||wrong||bad)&&exercised,
            "group-32 numerical or bounds check");
}

int main() {
    @autoreleasepool {
        try {
            auto env=NSProcessInfo.processInfo.environment;
            require([env[@"OS_CORE_QUEUE"] isEqualToString:@"1"] &&
                    [env[@"OS_LOCAL_M5_QUEUE"] isEqualToString:@"1"],"serial queue required");
            Device d=MTLCreateSystemDefaultDevice();
            require(d && [d.name isEqualToString:@"Apple M5 Pro"],"M5 Pro required");
            exercise(d);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"G32 check failed: %s\n",e.what());
            return 1;
        }
    }
}
