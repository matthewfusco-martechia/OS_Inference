// Isolated synthetic decode experiment. No model access or cache persistence.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <time.h>

struct Trial {
    const char *name;
    unsigned prompt, sessions, prefix, pitch, capacity, seed, lengths[8];
};
#include "cases.h"

using Device = id<MTLDevice>;
using Buffer = id<MTLBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using Pipeline = id<MTLComputePipelineState>;
constexpr unsigned Q = 40*128, KV = 8;
constexpr unsigned sizes[] = {64,4,4,64,4,4};

static void require(bool ok,const char *why) {
    if (!ok) throw std::runtime_error(why);
}
static std::string sha(const void *data,size_t size) {
    require(size>0 && size<=UINT32_MAX,"invalid digest length");
    unsigned char hash[32];
    CC_SHA256(data,CC_LONG(size),hash);
    char hex[65] = {};
    for (unsigned i=0;i<32;++i) std::snprintf(hex+2*i,3,"%02x",hash[i]);
    return hex;
}
static NSString *text(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()]; }
static Buffer allocate(Device d,size_t bytes) {
    Buffer b = [d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    require(b && b.length==bytes,"buffer allocation");
    std::memset(b.contents,0xff,bytes);
    return b;
}

// Synthetic fixtures grant one immutable region at most. Private slots are
// fixed, disjoint and never selected by an input on the GPU.
struct Grant { unsigned scope,visible,owner; };
enum Route { reject, singleton, unrelated, shared };
static Route selectRoute(const Trial& t,const Grant grants[8],char gpu) {
    if (!(t.sessions==1 || t.sessions==2 || t.sessions==4 || t.sessions==8)) return reject;
    const unsigned allowed = t.prompt==8192 ? 6144 : t.prompt==32704 ? 30660 : 0;
    if (!allowed || (t.prefix && t.prefix!=allowed) || t.prefix>t.pitch ||
        t.pitch>32768 || t.capacity>32768 || !t.capacity) return reject;
    for (unsigned i=0;i<t.sessions;++i) {
        const auto& grant = grants[i];
        unsigned length = t.lengths[i];
        if (grant.owner!=i+1 || grant.visible!=t.prefix ||
            grant.scope!=(t.prefix ? 1u : 2u+i) || length<=t.prompt ||
            length>=t.prompt+64 || length<=t.prefix || length-t.prefix>t.capacity ||
            attentionBlocks(gpu,length,5)!=attentionBlocks(gpu,t.lengths[0],5)) return reject;
    }
    return t.prefix==0 ? unrelated : t.sessions==1 ? singleton : shared;
}

static unsigned checkDenials(const Trial& t,Grant* g,char gpu) {
    unsigned checks=0;
    auto deny = [&](const Trial& bad) {
        require(selectRoute(bad,g,gpu)==reject,"invalid metadata accepted");
        ++checks;
    };
    const unsigned last = t.sessions-1;
    Trial bad=t;
    bad.capacity=t.lengths[last]-t.prefix-1; deny(bad);
    bad=t; bad.lengths[last]=t.prefix; deny(bad);
    bad=t; bad.sessions=9; deny(bad);
    auto saved=g[last];
    g[last].owner=last; deny(t); g[last]=saved;
    g[last].scope=0; deny(t); g[last]=saved;
    g[last].visible=t.prefix ? t.prefix-1 : 1; deny(t); g[last]=saved;
    if (t.prefix) { bad=t; bad.pitch=t.prefix-1; deny(bad); }
    return checks;
}

static unsigned randomWord(unsigned& state) {
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    return state;
}
static uint16_t bf(float x) { return std::bit_cast<uint32_t>(x)>>16; }

// Same head-major six-plane layout as the native affine cache. Every unused
// scale and bias is a NaN. The private region includes per-session padding.
struct Cache {
    Buffer planes[6];
    unsigned pitch,slots;
    Cache(Device d,unsigned p,unsigned n) : pitch(p),slots(n) {
        for (int i=0;i<6;++i) planes[i]=allocate(d,size_t(n)*KV*p*sizes[i]);
    }
    unsigned char *row(unsigned plane,unsigned who,unsigned h,unsigned t=0) const {
        require(plane<6 && who<slots && h<KV && t<pitch,"cache boundary");
        return static_cast<unsigned char*>(planes[plane].contents)+((who*KV+h)*pitch+t)*sizes[plane];
    }
    void fill(unsigned who,unsigned length,unsigned seed,bool change) {
        require(seed && length<=pitch,"invalid packed fixture");
        for (unsigned h=0;h<KV;++h) {
            for (unsigned i : {0u,3u}) {
                auto *codes = reinterpret_cast<uint16_t*>(row(i,who,h));
                auto *scale = reinterpret_cast<uint16_t*>(row(i+1,who,h));
                auto *bias = reinterpret_cast<uint16_t*>(row(i+2,who,h));
                for (unsigned j=0;j<32*length;++j) codes[j]=uint16_t(randomWord(seed));
                for (unsigned j=0;j<2*length;++j) {
                    unsigned v=randomWord(seed);
                    float step = float(2+v%6)*(v&256 ? -1.f : 1.f)/32.f;
                    scale[j]=bf(step);
                    bias[j]=bf(change && i==3 ? 32.f : -step*float(6+(v>>12)%4));
                }
            }
        }
    }
    void concatenate(const Cache& prefix,const Cache& tail,unsigned sharedRows,unsigned who,unsigned len) {
        require(slots==1 && len<=pitch && sharedRows<=prefix.pitch &&
                len>sharedRows && len-sharedRows<=tail.pitch,"oracle bounds");
        for (unsigned p=0;p<6;++p) for (unsigned h=0;h<KV;++h) {
            if (sharedRows) std::memcpy(row(p,0,h),prefix.row(p,0,h),sizes[p]*sharedRows);
            std::memcpy(row(p,0,h,sharedRows),tail.row(p,who,h),sizes[p]*(len-sharedRows));
        }
    }
    void bind(Encoder e,unsigned index) const {
        for (unsigned i=0;i<6;++i) [e setBuffer:planes[i] offset:0 atIndex:index+i];
    }
};

struct Result {
    Buffer b[4];
    unsigned stride[4];
    Result(Device d,unsigned sessions,unsigned blocks)
        : stride{Q*blocks*2,40*blocks*4,40*blocks*4,Q*2} {
        for (int i=0;i<4;++i) b[i]=allocate(d,stride[i]*sessions);
    }
    void poison() {
        for (Buffer item : b) std::memset(item.contents,0xff,item.length);
    }
    void bind(Encoder e,unsigned start,unsigned base,bool final) {
        for (unsigned i=0;i<(final ? 4u : 3u);++i)
            [e setBuffer:b[i] offset:stride[i]*base atIndex:start+i];
    }
    void finite() {
        for (int i : {0,3}) {
            auto *p=static_cast<const uint16_t*>(b[i].contents);
            for (size_t j=0;j<b[i].length/2;++j)
                require((p[j]&0x7f80)!=0x7f80,"invalid BF16 oracle");
        }
        for (int i : {1,2}) {
            auto *p=static_cast<const float*>(b[i].contents);
            for (size_t j=0;j<b[i].length/4;++j)
                require(std::isfinite(p[j]) && (i!=1 || p[j]>0),"invalid FP32 oracle");
        }
    }
    void compare(const Result& oracle) {
        for (int i=0;i<4;++i)
            require(b[i].length==oracle.b[i].length &&
                    !std::memcmp(b[i].contents,oracle.b[i].contents,b[i].length),
                    i==0 ? "partial mismatch" : i==1 ? "sum mismatch" :
                    i==2 ? "maximum mismatch" : "final BF16 mismatch");
    }
    std::string hash() {
        std::string words;
        for (Buffer item : b) words+=sha(item.contents,item.length);
        return sha(words.data(),words.size());
    }
    std::string finalHash() { return sha(b[3].contents,b[3].length); }
};

struct Pipelines {
    id<MTLCommandQueue> queue;
    Pipeline original,separate,grouped[9],merge;
    char gpu;
    Pipelines(Device device,NSString *source) {
        queue=[device newCommandQueue];
        NSString *arch=device.architecture.name;
        require(queue && arch.length,"missing queue or GPU class");
        gpu=char([arch characterAtIndex:arch.length-1]);
        auto opts=[MTLCompileOptions new];
        opts.languageVersion=MTLLanguageVersion3_1;
        opts.mathMode=MTLMathModeRelaxed;
        opts.preprocessorMacros=@{@"OSCILLA_SDPA_TK4":@1};
        NSError *error=nil;
        auto lib=[device newLibraryWithSource:source options:opts error:&error];
        require(lib!=nil,error.localizedDescription.UTF8String ?: "Metal source");
        auto pipeline = [&](NSString *name,unsigned threads) {
            auto fn=[lib newFunctionWithName:name];
            require(fn!=nil,"missing Metal entry point");
            NSError *why=nil;
            Pipeline p=[device newComputePipelineStateWithFunction:fn error:&why];
            require(p!=nil,why.localizedDescription.UTF8String ?: "pipeline");
            require(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=threads &&
                    p.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,"unsupported geometry");
            return p;
        };
        original=pipeline(@"osc_cache_attention4_gqa5",32);
        separate=pipeline(@"probe_separate",32);
        merge=pipeline(@"sdpa_two_pass_2_d128_bf16",1024);
        for (unsigned n : {2u,4u,8u})
            grouped[n]=pipeline([NSString stringWithFormat:@"probe_group%u",n],n*32);
    }
};

enum Method { separate, grouped, oracle };
struct Times { long long gpu; uint64_t host; };
static Times submit(const Trial& t,const Pipelines& p,Method which,unsigned owner,
                    Buffer query,const Cache& prefix,const Cache& cache,Result& dest) {
    @autoreleasepool {
        const bool isOracle=which==oracle;
        unsigned blocks=attentionBlocks(p.gpu,t.lengths[0],5);
        unsigned base=isOracle ? owner : 0, rows=isOracle ? 1 : t.sessions;
        unsigned width=which==grouped ? rows : 1;
        unsigned zero=0;
        float scale=1.f/std::sqrt(128.f);
        Pipeline pass=isOracle ? p.original : which==grouped ? p.grouped[rows] : p.separate;
        auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        auto cb=[p.queue commandBuffer];
        Encoder e=[cb computeCommandEncoder];
        require(e!=nil,"no encoder");
        [e setComputePipelineState:pass];
        [e setBuffer:query offset:base*Q*2 atIndex:0];
        cache.bind(e,1);
        dest.bind(e,7,base,false);
        [e setBytes:t.lengths+base length:rows*4 atIndex:10];
        [e setBytes:&cache.pitch length:4 atIndex:11];
        [e setBytes:&scale length:4 atIndex:12];
        if (!isOracle) {
            prefix.bind(e,13);
            [e setBytes:&t.prefix length:4 atIndex:19];
            [e setBytes:&t.pitch length:4 atIndex:20];
        }
        [e dispatchThreadgroups:MTLSizeMake(KV,rows/width,blocks)
           threadsPerThreadgroup:MTLSizeMake(width*32,1,1)];
        [e setComputePipelineState:p.merge];
        dest.bind(e,0,base,true);
        [e setBytes:&blocks length:4 atIndex:4];
        [e setBytes:&zero length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(40,rows,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        auto host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        require(cb.status==MTLCommandBufferStatusCompleted && cb.GPUStartTime>0 &&
                std::isfinite(cb.GPUEndTime) && cb.GPUEndTime>cb.GPUStartTime,"invalid completion");
        auto gpu=std::llround((cb.GPUEndTime-cb.GPUStartTime)*1e9);
        require(gpu>0 && uint64_t(gpu)<=host,"inconsistent command interval");
        return {gpu,host};
    }
}

static void experiment(Device d,const Pipelines& p,const Trial& t,NSString *sourceHash) {
    require(t.sessions>=1 && t.sessions<=8,"fixture size");
    Grant grants[8]{};
    for (unsigned i=0;i<t.sessions;++i) grants[i]={t.prefix ? 1u : 2u+i,t.prefix,i+1};
    auto route=selectRoute(t,grants,p.gpu);
    require(route!=reject,"invalid fixture");
    unsigned denied=checkDenials(t,grants,p.gpu);
    const unsigned n=t.sessions, last=n-1, blocks=attentionBlocks(p.gpu,t.lengths[0],5);
    Cache prefix(d,std::max(1u,t.pitch),1),tails(d,t.capacity,n),flat(d,t.prompt+64,1);
    if (t.prefix) prefix.fill(0,t.prefix,t.seed,false);
    Result expected(d,n,blocks),actual(d,n,blocks);
    Buffer q=allocate(d,n*Q*2);
    auto *query=static_cast<uint16_t*>(q.contents);
    unsigned seed=t.seed+1234567;
    for (unsigned i=0;i<n*Q;++i) query[i]=bf(float(int(randomWord(seed)%63)-31)/16.f);

    // Only the stock oracle sees a contiguous, physically independent copy
    // of one session. Its tiled stride and the final reduction are unchanged.
    auto reference = [&](unsigned i,bool change) {
        tails.fill(i,t.lengths[i]-t.prefix,t.seed+5731*(1+i),change);
        flat.concatenate(prefix,tails,t.prefix,i,t.lengths[i]);
        submit(t,p,oracle,i,q,prefix,flat,expected);
    };
    for (unsigned i=0;i<n;++i) reference(i,false);
    expected.finite();
    auto root=expected.hash(), original=expected.finalHash();
    NSMutableArray *timings=[NSMutableArray array];
    unsigned used=0,fallback=0;
    auto attempt = [&](unsigned method,bool timed) {
        require(route==selectRoute(t,grants,p.gpu),"changed grant");
        bool use=method && route==shared;
        if (method) { used+=use; fallback+=!use; }
        actual.poison();
        Times result=submit(t,p,use ? grouped : separate,0,q,prefix,tails,actual);
        actual.compare(expected);
        if (timed) [timings addObject:@[@(method),@(result.gpu),@(result.host)]];
    };
    // Change only the final session's private V bias. Rerun only its
    // one-lane oracle, preserving all other reference rows unchanged.
    reference(last,true);
    expected.finite();
    auto changed=expected.finalHash();
    require(changed!=original,"insensitive private-tail fixture");
    attempt(0,false);
    attempt(1,false);
    reference(last,false);
    require(expected.hash()==root,"oracle did not restore");
    attempt(1,false);
    attempt(0,false);
    for (unsigned m : order) attempt(m,true);
    NSDictionary *record=@{
        @"name":text(t.name),@"device":d.name,@"ram":@(NSProcessInfo.processInfo.physicalMemory),
        @"source":sourceHash,@"class":(p.gpu=='s' ? @"s" : p.gpu=='d' ? @"d" : @"other"),
        @"blocks":@(blocks),@"denials":@(denied),@"independent_oracles":@(n+2),
        @"route":(route==shared ? @"grouped" : route==singleton ? @"singleton" : @"unrelated"),
        @"grouped_dispatches":@(used),@"fallback_dispatches":@(fallback),
        @"fallback_sessions":@(fallback*n),@"verified_batches":@(4+timings.count),
        @"oracle":text(root),@"output":text(original),@"private_change":text(changed),@"times":timings
    };
    NSError *error=nil;
    NSData *raw=[NSJSONSerialization dataWithJSONObject:record options:NSJSONWritingSortedKeys error:&error];
    require(raw && std::fwrite(raw.bytes,1,raw.length,stdout)==raw.length &&
            std::fputc('\n',stdout)!=EOF && std::fflush(stdout)==0,"writing result");
}

static bool held(const char *key) {
    const char *v=std::getenv(key);
    return v && !std::strcmp(v,"1");
}

int main() {
    @autoreleasepool {
        try {
            require(held("OS_CORE_QUEUE") && held("OS_LOCAL_M5_QUEUE"),"serial queue required");
            Device d=MTLCreateSystemDefaultDevice();
            require([d.name isEqualToString:@"Apple M5 Pro"] &&
                    NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"wrong host");
            auto bytes=[NSData dataWithContentsOfFile:@"decode.metal"];
            require(bytes!=nil,"missing program");
            auto src=[[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding];
            require(src!=nil,"invalid program");
            NSString *identity=text(sha(bytes.bytes,bytes.length));
            Pipelines pipes(d,src);
            for (const auto& t : trials) {
                @autoreleasepool { experiment(d,pipes,t,identity); }
            }
            return 0;
        } catch (const std::exception& error) {
            std::fprintf(stderr,"grouped decode probe failed (%s)\n",error.what());
            return 1;
        }
    }
}
