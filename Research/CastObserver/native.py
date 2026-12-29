"""Pure source transformations. The baseline owns the only feedback ring."""
def require(x, label):
    if not x:
        raise ValueError(label)


def once(s, a, b):
    require(s.count(a) == 1, "source anchor " + a[:40])
    return s.replace(a, b)


def between(s, a, b):
    return s[s.index(a):s.index(b, s.index(a) + len(a))]


def metal(long, common, verifier):
    stock = between(long, "kernel void osc_cache_attention4_gqa5(", "kernel void osc_watch_packed(")
    lifted = once(stock, "osc_cache_attention4_gqa5", "cast_full")
    lifted = once(lifted, "device bfloat *partials", "device float *partials")
    lifted = once(lifted, "= bfloat(acc[i][j]);", "= acc[i][j];")
    # Keep this a single pipeline for both forks. The inspected value is the
    # same local operand multiplied by the normal online softmax factor.
    merge = between(common, "    [[kernel]] void sdpa_two_pass_2(", "    template [[host_name")
    merge = once(merge, "sdpa_two_pass_2(", "cast_merge(")
    merge = once(merge, "const device T* partials", "const device float* partials")
    merge = once(merge, "device T* out", "device bfloat* out")
    merge = once(merge, "static_cast<T>", "static_cast<bfloat>")
    merge = once(merge, "        uint3 tid", """        constant uint& keep [[buffer(6)]],
        device uint* seen [[buffer(7)]],
        uint3 tid""")
    merge = once(merge, "constexpr int BN = 32;", "constexpr int BN = 32, D = 128;")
    merge = once(merge, "          o[i] += factor * static_cast<U>(partials[i]);",
                 """          const float raw = partials[i];
          const float operand = keep ? raw : float(bfloat(raw));
          seen[(head*blocks + simd_gid + BN*b)*D + simd_lid*PER + i] = as_type<uint>(operand);
          o[i] += factor * operand;""")
    # LongContext.hpp is also appended in a standalone library. Only the
    # native bfloat spelling is available there.
    require("bfloat16_t" not in merge and "template" not in merge, "pass2 specialization")
    return once(long, ')metal";', lifted + merge + verifier + '\n)metal";')


FIELDS = """
    struct CastFork {
        std::vector<Buffer> cache;
        Buffer x, xn, xf, qr, att, full, sums, maxima, tokens, results, logits;
    };
    CastFork forks[2];
    Buffer used = nil;
    Pipeline castFull, castMerge, castVerify, castInput;
    uint64_t castAllocated = 0, castPlanes = 0;
    static constexpr size_t castBytes = 5750784;

    void prepareCast() {
        require(c.layers==40 && c.heads==40 && c.kv_heads==8 && c.vocab==151936 &&
                c.hidden==5120 && cache.size()==240 && gpu=='s' &&
                taps.length==castBytes && !used, "Cast source scope");
        auto allocateFork = [&](size_t n) {
            Buffer b = allocate(n);
            require(b.length==n && b.allocatedSize>=n, "Unmeasured fork");
            castAllocated += roundedCharge(b.allocatedSize);
            return b;
        };
        for (auto& f : forks) {
            for (Buffer b : cache) {
                Buffer t = allocateFork(b.length);
                f.cache.push_back(t);
                castPlanes += roundedCharge(t.allocatedSize);
            }
            f.x=allocateFork(10240); f.xn=allocateFork(10240); f.xf=allocateFork(10240);
            f.qr=allocateFork(10240); f.att=allocateFork(10240);
            f.full=allocateFork(5242880); f.sums=allocateFork(40960); f.maxima=allocateFork(40960);
            f.tokens=allocateFork(12); f.results=allocateFork(12); f.logits=allocateFork(303872);
        }
        used = allocateFork(5242880);
        memset(used.contents, 0xff, used.length);
        require(castAllocated>=66410032 && castAllocated<=80u*1024*1024 &&
                castPlanes>=49807360 && castPlanes<=52u*1024*1024, "Fork budget");
        auto head = reinterpret_cast<uint64_t *>((char *)taps.contents + 262144);
        head[0]=castAllocated; head[1]=castPlanes;
        auto table = reinterpret_cast<uint32_t *>(head+8);
        for(unsigned i=0;i<=40;++i) table[i]=i;
    }
"""

START = """
        require(p->position==32704+step && p->count==32705+step && step<63 &&
                p->forced==-1 && p->blocks==256 && p->gqa==5 && !observe,
                "Wrong decode geometry");
        const bool sampled = used != nil && (step==41 || step==47);
        const unsigned paths = sampled ? 3u : 1u;
        const size_t sampleBase = 278528 + (step==47 ? 2736128 : 0);
        if (sampled) {
            // These blits precede the current stock append. Prior rows and
            // poisoned free rows are copied on the same ordered GPU queue.
            auto b = [cb blitCommandEncoder];
            require(b!=nil, "Missing fork copy");
            for (auto& f : forks) {
                for (unsigned j=0;j<240;++j) {
                    [b copyFromBuffer:cache[j] sourceOffset:0 toBuffer:f.cache[j]
                        destinationOffset:0 size:cache[j].length];
                }
                [b fillBuffer:f.tokens range:NSMakeRange(0,12) value:255];
                [b fillBuffer:f.results range:NSMakeRange(0,12) value:255];
                [b copyFromBuffer:tokens sourceOffset:4*s toBuffer:f.tokens destinationOffset:4*s size:4];
            }
            [b endEncoding];
        }
"""

FORK = """
            require(cache[j+4] && projectCache[j+4], "Must be K32/V64");
            dispatch(append4, {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],
                     cache[j+4],cache[j+5],PARAM(capacity),PARAM(privatePosition)},
                     size(c.kv_heads*2,3),size(32));
            if (!path) {
                dispatch(attention4GQA5, {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                          partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                          projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                          projectCache[j+4],projectCache[j+5],taps},
                         size(c.kv_heads,1,p->blocks),size(32));
                dispatch(pass2, {partials,sums,maxima,att,PARAM(blocks),PARAM(zero)}, size(c.heads),size(1024));
            } else {
                auto& f = forks[path-1];
                auto& live = this->cache;
                const Ref keep = path==2 ? PARAM(one) : PARAM(zero);
                const size_t off = sampleBase + 933888 + (2*i+path-1)*22528;
                dispatch(castFull, {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                          f.full,f.sums,f.maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                          projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                          projectCache[j+4],projectCache[j+5],taps},
                         size(c.kv_heads,1,p->blocks),size(32));
                dispatch(castMerge, {f.full,f.sums,f.maxima,att,PARAM(blocks),PARAM(zero),keep,used},
                         size(c.heads),size(1024));
                dispatch(castVerify, {this->qr,qr,sums,f.sums,maxima,f.maxima,partials,f.full,forks[0].full,used,
                         live[j],live[j+1],live[j+2],live[j+3],live[j+4],live[j+5],
                         cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                         this->att,att,Ref(taps,off),Ref(taps,off+2048),PARAM(privatePosition),keep,
                         Ref(taps,262208+4*i)},size(128),size(32));
            }
"""

END = """
        if(sampled)
            dispatch(castInput, {xf,forks[0].xf,forks[1].xf,xf,forks[0].xf,forks[1].xf,
                     PARAM(privatePosition),Ref(taps,262208+4*40),
                     Ref(taps,262400+(step==47 ? 164 : 0)+4*40)},size(1),size(32));
        for(unsigned path=0;path<paths;++path) {
            Buffer dest = path ? forks[path-1].tokens : tokens;
            Buffer result = path ? forks[path-1].results : results;
            Buffer scores = path ? forks[path-1].logits : logits;
            Buffer normed = path ? forks[path-1].xf : xf;
            proj(output,normed,scores,PARAM(hidden),c.vocab);
            dispatch(argmax,{scores,Ref(result,4*s),PARAM(vocab),dest,PARAM(position)},size(1),size(1024));
        }
#undef PARAM
        [enc endEncoding];
        if (sampled) {
            auto b = [cb blitCommandEncoder];
            require(b!=nil, "Missing ring proof");
            for(unsigned path=0;path<3;++path) {
                Buffer dest = path ? forks[path-1].tokens : tokens;
                Buffer result = path ? forks[path-1].results : results;
                Buffer scores = path ? forks[path-1].logits : logits;
                const size_t base = sampleBase + path*311296, header = base+303872;
                [b copyFromBuffer:scores sourceOffset:0 toBuffer:taps destinationOffset:base size:303872];
                [b copyFromBuffer:parameters sourceOffset:256*s toBuffer:taps destinationOffset:header size:16];
                [b copyFromBuffer:result sourceOffset:4*s toBuffer:taps destinationOffset:header+16 size:4];
                [b copyFromBuffer:dest sourceOffset:4*s toBuffer:taps destinationOffset:header+20 size:4];
                [b copyFromBuffer:dest sourceOffset:4*p->next toBuffer:taps destinationOffset:header+24 size:4];
            }
            [b endEncoding];
        }
"""


def backend(m):
    m = once(m, "#include <cmath>", "#include <cmath>\n#include <cstring>")
    m = once(m, "    Params defaults{};", "    Params defaults{};\n"+FIELDS)
    m = once(m, "        pass2 = pipeline", """        castFull = pipeline(relaxed, @"cast_full");
        castMerge = pipeline(relaxed, @"cast_merge");
        castVerify = pipeline(relaxed, @"cast_verify");
        castInput = pipeline(relaxed, @"cast_input");
        require(castFull.threadExecutionWidth==32 && castMerge.threadExecutionWidth==32 &&
                castVerify.threadExecutionWidth==32 && castInput.threadExecutionWidth==32 &&
                castMerge.maxTotalThreadsPerThreadgroup>=1024,
                "Unsupported cast shape");
        pass2 = pipeline""")
    m = once(m,"        defaults.capacity = capacity;", """        require(taps.length==262144 || taps.length==castBytes, "Unregistered fork size");
        if(taps.length==castBytes) prepareCast();
        defaults.capacity = capacity;""")
    m = once(m, "        auto enc = [cb computeCommandEncoder];", START+"        auto enc = [cb computeCommandEncoder];")
    # All shared scratch dies before the next lane. Each x/xn residual and
    # final xf persists across the repeated layer calls in its own storage.
    begin = between(m,"        auto e = embeddings;","        for (unsigned i = 0; i < c.layers; ++i) {")
    init = """        for(unsigned path=0;path<paths;++path) {
            Buffer x = path ? forks[path-1].x : this->x;
            Buffer xn = path ? forks[path-1].xn : this->xn;
"""
    body = begin.replace("Ref input(tokens,", "Ref input(path ? forks[path-1].tokens : tokens,")
    m = once(m,begin,init+body+"        }\n")
    m = once(m,"            const auto& l = layers[i];",init+"""            Buffer xf = path ? forks[path-1].xf : this->xf;
            Buffer att = path ? forks[path-1].att : this->att;
            Buffer qr = path ? forks[path-1].qr : this->qr;
            auto& cache = path ? forks[path-1].cache : this->cache;
            if(sampled && path==0)
                dispatch(castInput, {x,forks[0].x,forks[1].x,xn,forks[0].xn,forks[1].xn,
                         PARAM(privatePosition),Ref(taps,262208+4*i),
                         Ref(taps,262400+(step==47 ? 164 : 0)+4*i)},size(1),size(32));
            const auto& l = layers[i];""")
    a = between(m,"            const bool dense = cache[j+4]", "            proj(l.out")
    m = once(m,a,FORK)
    m = once(m, between(m, "        proj(output,xf", "        commands[s] = cb;"),"        }\n"+END)
    return m
