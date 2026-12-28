#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../Backend.hpp"
#include "WideNorm.hpp"
#include "LongContext.hpp"
#include "ProjectAttention.hpp"
#include <array>
#include <cmath>
#include <unistd.h>
#include <unordered_map>

#if !__has_feature(objc_arc)
#error The Metal backend requires Objective-C ARC
#endif

namespace oscilla {
namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;

// References never outlive the weights, scratch or cache arrays below.
struct Ref {
    __unsafe_unretained Buffer buffer;
    NSUInteger offset;
    Ref(Buffer b = nil, NSUInteger off = 0) : buffer(b), offset(off) {}
};
struct Matrix { Ref weight, scale, bias; };
struct Layer {
    Ref input, post, qNorm, kNorm;
    Matrix q, k, v, out, gate, up, down;
};
struct Params {
    uint32_t position, count;
    int32_t forced;
    uint32_t next;
    uint32_t hidden, intermediate, qWidth, headDim, heads, gqa, stride, headStride;
    uint32_t qBounds[2], gateBounds[2], vHead[2];
    uint32_t zero, one, blocks, vocab;
    float eps, base, scale;
    uint32_t capacity;
    float gain;
    uint32_t prefix, pitch, privatePosition;
};
static_assert(sizeof(Params) <= 256);
MTLSize size(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x,y,z); }

// Same attention partition as the reference, recalculated for each position.
// Grouped-query ratio 5 on 14B crosses several block boundaries during generation.
unsigned attentionBlocks(char gpu, unsigned n, unsigned ratio) {
    if (!(((gpu == 'd' || gpu == 's') && n >= 1024) || (ratio > 1 && n >= 4096))) return 0;
    if (gpu == 's') {
        if (n <= 1024 || ratio <= 4) return 64;
        return n <= 8192 ? 128 : n <= 32768 ? 256 : n <= 65536 ? 512 : 1024;
    }
    if (gpu == 'd') {
        if (ratio <= 2 && n > 8192) return 256;
        if (ratio >= 6 && n >= 16384) return n < 65536 ? 512 : 1024;
        return 128;
    }
    return ratio >= 4 ? 64 : 32;
}

class MetalBackend final : public Backend {
    OscConfig c;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    char gpu;
    std::vector<Buffer> files, cache, projectCache;
    std::vector<Layer> layers;
    Matrix embeddings, output;
    Ref finalNorm;
    Pipeline embed, embedNorm, norm, wide, multi, matvec, qk, rope, onePass, pass1, pass2, silu, argmax;
    Pipeline yarn, append4, attention4, attention4GQA5;
    Pipeline project4, project4GQA5;
    bool packedCache = false;
    Buffer frequencies, valueRow;
    Buffer x, h, xn, hn, q, k, nq, nk, qr, att, r1, r2, gate, up, act, xf, logits;
    Buffer partials, sums, maxima, parameters, tokens, results;
    static constexpr unsigned ring = 3;
    std::array<Command, ring> commands{};
    Params defaults{};

    Buffer allocate(size_t bytes) {
        Buffer b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(b != nil, "Metal scratch allocation failed");
        return b;
    }
    Buffer wrap(void *data, size_t bytes) {
        require(bytes <= device.maxBufferLength && uintptr_t(data) % getpagesize() == 0 &&
                bytes % getpagesize() == 0, "Buffer must be page aligned and fit the GPU");
        Buffer b = [device newBufferWithBytesNoCopy:data length:bytes
                        options:MTLResourceStorageModeShared deallocator:nil];
        require(b != nil, "Metal refused zero-copy memory");
        return b;
    }
    void load(const Checkpoint& weights) {
        for (const auto& file : weights.files) files.push_back(wrap(file->address, file->length));
        std::unordered_map<std::string, const Tensor *> tensors;
        for (const auto& t : weights.tensors) tensors.emplace(t.name, &t);
        auto ref = [&](const std::string& name, unsigned rows, unsigned cols = 0, bool packed = false) {
            auto it = tensors.find(name);
            require(it != tensors.end(), "Missing " + name);
            auto& t = *it->second;
            require(t.rows == rows && t.columns == cols && t.packed == packed, "Invalid shape or type for " + name);
            return Ref(files[t.shard], t.offset);
        };
        auto matrix = [&](const std::string& prefix, unsigned rows, unsigned cols) {
            return Matrix{ref(prefix + ".weight", rows, cols / 8, true),
                          ref(prefix + ".scales", rows, cols / 64),
                          ref(prefix + ".biases", rows, cols / 64)};
        };
        unsigned d = c.hidden, mid = c.intermediate, qd = c.heads * 128, kd = c.kv_heads * 128;
        embeddings = matrix("model.embed_tokens", c.vocab, d);
        output = c.tied ? embeddings : matrix("lm_head", c.vocab, d);
        finalNorm = ref("model.norm.weight", d);
        for (unsigned i = 0; i < c.layers; ++i) {
            auto p = "model.layers." + std::to_string(i) + ".";
            auto a = p + "self_attn.", m = p + "mlp.";
            layers.push_back({ref(p + "input_layernorm.weight", d), ref(p + "post_attention_layernorm.weight", d),
                ref(a + "q_norm.weight", 128), ref(a + "k_norm.weight", 128),
                matrix(a + "q_proj", qd, d), matrix(a + "k_proj", kd, d), matrix(a + "v_proj", kd, d),
                matrix(a + "o_proj", d, qd), matrix(m + "gate_proj", mid, d),
                matrix(m + "up_proj", mid, d), matrix(m + "down_proj", d, mid)});
        }
        x = allocate(2*d); h = allocate(2*d); xn = allocate(2*d); hn = allocate(2*d);
        q = allocate(2*qd); k = allocate(2*kd); nq = allocate(2*qd); nk = allocate(2*kd);
        valueRow = allocate(2*kd);
        qr = allocate(2*qd); att = allocate(2*qd); r1 = allocate(2*d); r2 = allocate(2*d);
        gate = allocate(2*mid); up = allocate(2*mid); act = allocate(2*mid); xf = allocate(2*d);
        logits = allocate(2*c.vocab);
        partials = allocate(2*qd*1024); sums = allocate(4*c.heads*1024); maxima = allocate(4*c.heads*1024);
        parameters = allocate(ring*256); tokens = allocate(ring*4); results = allocate(ring*4);
        defaults = {0, 0, -1, 0, d, mid, qd, 128, c.heads, c.heads / c.kv_heads, 128, 0,
                    {qd,qd + kd}, {mid,2*mid}, {128,0}, 0, 1, 0, c.vocab,
                    c.epsilon, std::log2(c.theta), 1.0f / std::sqrt(128.0f), 0,
                    1.0f + 0.1f * std::log(c.yarn_factor), 0, 0, 0};
    }
    void compile(const char *source) {
        NSString *code = [NSString stringWithUTF8String:source];
        auto library = [&](int mode) {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_1;
            NSString *text = code;
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opts.mathMode = mode == 0 ? MTLMathModeSafe : mode == 1 ? MTLMathModeRelaxed : MTLMathModeFast;
                if (mode == 2) opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            } else opts.fastMathEnabled = mode == 2;
            if (mode == 1) {
                opts.preprocessorMacros = @{@"OSCILLA_SDPA_TK4": @1};
                text = [text stringByAppendingString:[NSString stringWithUTF8String:longContext]];
            }
            if (mode == 2) text = [text stringByAppendingString:[NSString stringWithUTF8String:wideNorm]];
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:text options:opts error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String ?: "Metal compile failed");
            return lib;
        };
        auto pipeline = [&](id<MTLLibrary> lib, NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            require(fn != nil, "Missing kernel " + std::string(name.UTF8String));
            NSError *err = nil;
            auto p = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!p) throw std::runtime_error(err.localizedDescription.UTF8String ?: "Pipeline failed");
            return p;
        };
        auto safe = library(0), relaxed = library(1), fast = library(2);
        embed = pipeline(safe, @"embed_q4_g64_bf16");
        embedNorm = pipeline(fast, @"embed_rms_norm_g64_n4_bf16");
        norm = pipeline(fast, @"add_rms_norm_n4_bf16");
        wide = pipeline(fast, @"osc_wide_norm");
        multi = pipeline(safe, @"qmv_q4_multi_g64_sg2_r4_bf16");
        matvec = pipeline(safe, @"qmv_q4_g64_sg2_r4_bf16");
        qk = pipeline(fast, @"rms_norm_qk_n4_bf16");
        rope = pipeline(relaxed, @"rope_qk_bf16");
        yarn = pipeline(relaxed, @"osc_yarn");
        append4 = pipeline(relaxed, @"osc_cache_append4");
        attention4 = pipeline(relaxed, @"osc_cache_attention4");
        if (defaults.gqa == 5)
            attention4GQA5 = pipeline(relaxed, @"osc_cache_attention4_gqa5");
        onePass = pipeline(relaxed, @"sdpa_one_query_d128_bn32_bf16");
        pass1 = pipeline(relaxed, @"sdpa_two_pass_1_d128_bf16");
        pass2 = pipeline(relaxed, @"sdpa_two_pass_2_d128_bf16");
        silu = pipeline(safe, @"swiglu_bf16");
        argmax = pipeline(safe, @"argmax_step_tg1024_bf16");
        require(wide.maxTotalThreadsPerThreadgroup >= 1024 && onePass.maxTotalThreadsPerThreadgroup >= 1024 &&
                pass2.maxTotalThreadsPerThreadgroup >= 1024 && argmax.maxTotalThreadsPerThreadgroup >= 1024,
                "This GPU does not support the required threadgroup size");
    }

public:
    MetalBackend(const Checkpoint& w, const char *source) : c(w.config) {
        @autoreleasepool {
#if TARGET_OS_OSX
            device = MTLCopyAllDevices().firstObject;
#endif
            if (!device) device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueue];
            require(queue != nil, "Metal unavailable");
            NSString *name = device.architecture.name;
            gpu = name.length ? char([name characterAtIndex:name.length-1]) : '?';
            load(w);
            compile(source);
        }
    }

    void setYarn(const float *freqs) override {
        frequencies = allocate(64 * sizeof(float));
        memcpy(frequencies.contents, freqs, 64 * sizeof(float));
    }
    void prepareProject() override {
        if (project4 && project4GQA5) return;
        @autoreleasepool {
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion3_1;
            if (@available(macOS 15.0, iOS 18.0, *)) opts.mathMode = MTLMathModeRelaxed;
            else opts.fastMathEnabled = NO;
            NSString *prelude = @"#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n";
            NSString *text = [prelude stringByAppendingString:[NSString stringWithUTF8String:longContext]];
            text = [text stringByAppendingString:[NSString stringWithUTF8String:projectAttention]];
            NSError *err = nil;
            auto lib = [device newLibraryWithSource:text options:opts error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String ?: "Project Metal failed");
            auto pipeline = [&](NSString *name) {
                auto fn = [lib newFunctionWithName:name];
                require(fn != nil, "Missing project attention kernel");
                NSError *failure = nil;
                auto p = [device newComputePipelineStateWithFunction:fn error:&failure];
                if (!p) throw std::runtime_error(failure.localizedDescription.UTF8String ?: "Project pipeline failed");
                return p;
            };
            project4 = pipeline(@"osc_project_attention4");
            project4GQA5 = pipeline(@"osc_project_attention4_gqa5");
        }
    }
    void begin(const OscBuffer *kv, uint32_t capacity, uint32_t first, bool packed,
               const ProjectKV *project) override {
        require(c.yarn_factor == 1.0f || frequencies != nil, "Missing YaRN frequencies");
        if (project && project->length) {
            require(packed && project4 && project4GQA5 && project->length <= project->capacity,
                    "Unprepared project decode");
            for (uint32_t i = 0; i < 6*c.layers; ++i) {
                const auto& plane = project->planes[i];
                // Metal's no-copy constructor lacks a const overload. These
                // buffers are mapped read-only and never bound to append4.
                projectCache.push_back(wrap(const_cast<void *>(plane.data), plane.bytes));
            }
            defaults.prefix = project->length;
            defaults.pitch = project->capacity;
        }
        packedCache = packed;
        for (uint32_t i = 0; i < (packed ? 6 : 2)*c.layers; ++i)
            cache.push_back(wrap(kv[i].data, kv[i].bytes));
        defaults.capacity = capacity;
        defaults.headStride = defaults.vHead[1] = packed ? 128 : capacity * 128;
        defaults.stride = packed ? 0 : 128;
        *(uint32_t *)tokens.contents = first;
    }
#ifdef OS_PROJECT_VETO
    void submit(uint32_t position, uint32_t step) override {
        require(submitGuarded(position, step, nullptr), "Unexpected regular command discard");
    }
    bool submitGuarded(uint32_t position, uint32_t step, dynamic::CommitGate *) override;
#else
    void submit(uint32_t position, uint32_t step) override;
#endif
    uint32_t wait(uint32_t step) override {
        @autoreleasepool {
            unsigned s = step % ring;
            Command cb = commands[s];
            require(cb != nil, "Missing decode step");
            [cb waitUntilCompleted];
            commands[s] = nil;
            if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String ?: "Metal failed");
            return ((uint32_t *)results.contents)[s];
        }
    }
    void finish() override {
        std::string failure;
        for (auto& cb : commands) {
            if (!cb) continue;
            [cb waitUntilCompleted];
            if (cb.error) failure = cb.error.localizedDescription.UTF8String ?: "Metal failed";
            cb = nil;
        }
        cache.clear();
        projectCache.clear();
        defaults.prefix = defaults.pitch = 0;
        if (!failure.empty()) throw std::runtime_error(failure);
    }
};

#ifdef OS_PROJECT_VETO
bool MetalBackend::submitGuarded(uint32_t position, uint32_t step, dynamic::CommitGate *check) {
#else
void MetalBackend::submit(uint32_t position, uint32_t step) {
#endif
    @autoreleasepool {
        unsigned s = step % ring;
#ifdef OS_PROJECT_VETO
        require(!commands[s], "Decode parameter block is still in use");
#endif
        auto *p = reinterpret_cast<Params *>((char *)parameters.contents + 256*s);
        *p = defaults;
        p->position = position;
        p->privatePosition = position - p->prefix;
        p->count = position + 1;
        p->next = (s+1) % ring;
        p->blocks = attentionBlocks(gpu, p->count, p->gqa);
        if (packedCache && !p->blocks) p->blocks = 32;
        Command cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        require(enc != nil, "Cannot create Metal command encoder");
        auto dispatch = [&](Pipeline pipeline, std::initializer_list<Ref> refs, MTLSize grid, MTLSize group) {
            [enc setComputePipelineState:pipeline];
            NSUInteger index = 0;
            for (auto b : refs) [enc setBuffer:b.buffer offset:b.offset atIndex:index++];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
        };
        // Every scalar is a view into this step's parameter block. K/V use the
        // head-major strides of the prompt reader and are updated in place.
#define PARAM(field) Ref(parameters, 256*s + offsetof(Params, field))
        auto proj = [&](Matrix w, Ref in, Ref out, Ref width, unsigned rows) {
            dispatch(matvec, {w.weight,w.scale,w.bias,in,out,width}, size(1,rows/8),size(64));
        };
        unsigned d = c.hidden, mid = c.intermediate, qd = c.heads*128, kd = c.kv_heads*128;
        auto residual = [&](Ref a, Ref b, Ref weight, Ref sum, Ref normalized) {
            if (d > 4096)
                dispatch(wide, {a,b,weight,sum,normalized,PARAM(eps),PARAM(hidden),PARAM(one)}, size(1),size(1024));
            else
                dispatch(norm, {a,b,weight,sum,normalized,PARAM(eps),PARAM(hidden)}, size(1),size(d/4));
        };
        auto e = embeddings;
        Ref input(tokens, 4*s);
        if (d > 4096) {
            dispatch(embed, {e.weight,e.scale,e.bias,input,x,PARAM(hidden)}, size(d/512),size(64));
            dispatch(wide, {x,h,layers[0].input,r1,xn,PARAM(eps),PARAM(hidden),PARAM(zero)}, size(1),size(1024));
        } else {
            dispatch(embedNorm, {e.weight,e.scale,e.bias,input,layers[0].input,x,xn,PARAM(hidden),PARAM(eps)},
                     size(1),size(d/4));
        }
        for (unsigned i = 0; i < c.layers; ++i) {
            const auto& l = layers[i];
            const unsigned j = (packedCache ? 6 : 2) * i;
            // Stage the normalized key in the now unused K projection buffer.
            Ref keys(packedCache ? k : cache[j]), values(packedCache ? valueRow : cache[j+1]);
            dispatch(multi, {l.q.weight,l.q.scale,l.q.bias,q, l.k.weight,l.k.scale,l.k.bias,k,
                l.v.weight,l.v.scale,l.v.bias,values, xn,PARAM(hidden),PARAM(qBounds),PARAM(stride),
                PARAM(position),PARAM(vHead)}, size(1,(qd+2*kd)/8),size(64));
            dispatch(qk, {q,k,l.qNorm,l.kNorm,nq,nk,PARAM(eps),PARAM(headDim),PARAM(heads)},
                     size(c.heads+c.kv_heads),size(32));
            if (frequencies)
                dispatch(yarn, {nq,nk,qr,keys,PARAM(position),frequencies,PARAM(heads),PARAM(stride),
                    PARAM(headStride),PARAM(gain)},size(1,c.heads+c.kv_heads),size(64));
            else
                dispatch(rope, {nq,nk,qr,keys,PARAM(position),PARAM(base),PARAM(heads),PARAM(stride),PARAM(headStride)},
                         size(1,c.heads+c.kv_heads),size(64));
            if (packedCache) {
                dispatch(append4, {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],
                    cache[j+5],PARAM(capacity),p->prefix ? PARAM(privatePosition) : PARAM(position)},
                    size(c.kv_heads*2,2),size(32));
                const bool share = p->gqa == 5 && p->count >= 8192;
                if (p->prefix) {
                    dispatch(share ? project4GQA5 : project4,
                        {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                         partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                         projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                         projectCache[j+4],projectCache[j+5],PARAM(prefix),PARAM(pitch)},
                        size(c.kv_heads,1,p->blocks),size(32,share ? 1 : p->gqa));
                } else {
                    dispatch(share ? attention4GQA5 : attention4,
                        {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                         partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale)},
                        size(c.kv_heads,1,p->blocks),size(32,share ? 1 : p->gqa));
                }
            } else if (!p->blocks) {
                dispatch(onePass, {qr,keys,values,att,PARAM(gqa),PARAM(count),PARAM(headStride),
                    PARAM(stride),PARAM(scale),PARAM(zero)}, size(c.heads),size(1024));
            } else {
                dispatch(pass1, {qr,keys,values,partials,sums,maxima,PARAM(count),PARAM(headStride),
                    PARAM(stride),PARAM(scale),PARAM(zero)}, size(c.kv_heads,1,p->blocks),size(32,p->gqa));
            }
            if (p->blocks) {
                dispatch(pass2, {partials,sums,maxima,att,PARAM(blocks),PARAM(zero)}, size(c.heads),size(1024));
            }
            proj(l.out,att,r1,PARAM(qWidth),d);
            residual(x,r1,l.post,h,hn);
            dispatch(multi, {l.gate.weight,l.gate.scale,l.gate.bias,gate, l.up.weight,l.up.scale,l.up.bias,up,
                l.up.weight,l.up.scale,l.up.bias,up, hn,PARAM(hidden),PARAM(gateBounds),PARAM(zero),
                PARAM(position),PARAM(vHead)}, size(1,mid/4),size(64));
            dispatch(silu, {gate,up,act}, size(mid/256),size(256));
            proj(l.down,act,r2,PARAM(intermediate),d);
            bool last = i+1 == c.layers;
            residual(h,r2,last ? finalNorm : layers[i+1].input,x,last ? xf : xn);
        }
        proj(output,xf,logits,PARAM(hidden),c.vocab);
        dispatch(argmax, {logits,Ref(results,4*s),PARAM(vocab),tokens,PARAM(position)}, size(1),size(1024));
#undef PARAM
        [enc endEncoding];
#ifdef OS_PROJECT_VETO
        if (check) {
            bool idle = true;
            for (auto& active : commands) if (active) idle = false;
            // No explicit enqueue anywhere on this path. ARC releases an
            // abandoned encoding here without installing it in the ring.
            if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))
                return false;
        }
#endif
        commands[s] = cb;
        [cb commit];
#ifdef OS_PROJECT_VETO
        return true;
#endif
    }
}
} // namespace

std::unique_ptr<Backend> makeMetal(const Checkpoint& w, const char *source) {
    return std::make_unique<MetalBackend>(w, source);
}
} // namespace oscilla
