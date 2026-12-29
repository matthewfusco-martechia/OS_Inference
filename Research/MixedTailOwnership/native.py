"""Source-only adapter for a const MLX prefix and a physically distinct append target."""
from hashlib import sha256


def once(src,old,new):
    if src.count(old)!=1:
        raise ValueError("changed native anchor")
    return src.replace(old,new)


def between(src,left,right,replacement):
    start = src.index(left)
    return once(src,src[start:src.index(right,start)],replacement)


API = """bool osc_generate_tail(OscModel *model, const uint32_t *prompt, size_t count,
        const OscProjectView *source, size_t sourceCount, const OscBuffer *kv, size_t kvCount,
        OscBuffer taps, uint32_t first, uint32_t limit, OscEmit emit, void *context)"""

WRAPPER = API+""" {
    const char *mode = std::getenv("OS_TAIL_OBSERVE");
    if (!model || model->projectPrepared || !source || !kv || sourceCount != 240 || kvCount != 240 ||
        !mode || (std::strcmp(mode,"1") != 0 && std::strcmp(mode,"0") != 0)) {
        error = "Unregistered tail mode";
        return false;
    }
    const TailRead split{source,taps,std::strcmp(mode,"1") == 0};
    return generate(model,prompt,count,kv,kvCount,33792,first,limit,emit,context,nullptr,&split);
}
"""

VALIDATE = """        require(split && split->source && kvCount==240, "Separate tail required");
        std::vector<std::pair<uintptr_t,uintptr_t>> spans;
        auto claim = [&](const void* p, size_t actual, size_t bytes) {
            if (!bytes) {
                require(!p && !actual, "Unexpected coefficient plane");
                return;
            }
            const auto start = reinterpret_cast<uintptr_t>(p);
            require(start && actual==bytes && start%16384==0 && bytes%16384==0 &&
                    start<=UINTPTR_MAX-bytes, "Invalid page span");
            spans.emplace_back(start,start+bytes);
        };
        claim(split->taps.data,split->taps.bytes,262144);
        uintptr_t cursor = reinterpret_cast<uintptr_t>(kv[0].data);
        for (size_t d=0; d<240; ++d) {
            const size_t layer = d/6;
            const bool dense = mixed && (layer%10==5);
            constexpr size_t a[] = {64,8,8,64,4,4}, b[] = {64,8,8,256,0,0};
            const auto scale = 8*(dense ? b : a)[d%6];
            claim(split->source[d].data,split->source[d].bytes,33792*scale);
            claim(kv[d].data,kv[d].bytes,512*scale);
            if (scale) {
                require(reinterpret_cast<uintptr_t>(kv[d].data)==cursor,"Tail arena order");
                cursor += 512*scale;
            }
        }
        require(reinterpret_cast<uintptr_t>(split->taps.data)==cursor,"Detached witness");
        std::sort(spans.begin(),spans.end());
        for (size_t i=1;i<spans.size();++i)
            require(spans[i-1].second<=spans[i].first,"Tail overlaps borrowed storage");
"""


def engine(s):
    s = once(s,'#include <cstdlib>','#include <cstdlib>\n#include <utility>')
    s = once(s,'const ProjectKV *project) {\n    try {','const ProjectKV *project, const TailRead *split = nullptr) {\n    try {')
    s = between(s,'        const size_t rows = size_t(c.kv_heads) * capacity;',
                '        require(first < c.vocab',VALIDATE)
    s = once(s,'gpu.begin(kv, capacity, first, packed, project);','gpu.begin(kv, 512, first, packed, *split);')
    # Refuse reentry through the old ABI without touching the active command ring.
    s = between(s,'    if (m && m->projectPrepared) {','bool oscilla::projectDecode(',
                '    error = "Use the isolated tail ABI";\n    return false;\n}\n\n'+WRAPPER+'\n')
    return s


BEGIN = """               const TailRead& split) override {
        require(frequencies && packed && capacity==512 && cache.empty() && projectCache.empty(),
                "Fresh tail requires empty state");
        defaults.prefix = 32704;
        defaults.pitch = 33792;
        for (uint32_t i=0; i<240; ++i) {
            const auto& plane = split.source[i];
            // Metal takes void*. Only device const arguments ever receive these buffers.
            projectCache.push_back(plane.bytes ? wrap(const_cast<void *>(plane.data),plane.bytes) : nil);
        }
        taps = wrap(split.taps.data,split.taps.bytes);
        observe = split.observe;
"""

DISPATCH = """            require(packedCache && p->prefix==32704 && p->pitch==33792 && p->capacity==512 &&
                    p->gqa==5 && p->blocks && step<63 && position==32704u+step &&
                    p->privatePosition==step && p->count==position+1, "Wrong tail cursor");
            const bool dense = cache[j+4] == nil;
            const bool watch = observe && i%10==5;
            require((projectCache[j+4]==nil)==dense && (!dense || i%10==5),
                    "Mixed mapping drift");
            if (dense) {
                dispatch(exactAppend, {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],
                         PARAM(capacity),PARAM(privatePosition)},size(c.kv_heads*2,3),size(32));
                dispatch(watch ? watchDense : exactRead,
                         {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],
                          partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                          projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                          Ref(taps,(i/10)*65536)},size(c.kv_heads,1,p->blocks),size(32));
            } else {
                dispatch(append4, {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],
                         cache[j+4],cache[j+5],PARAM(capacity),PARAM(privatePosition)},
                         size(c.kv_heads*2,3),size(32));
                dispatch(watch ? watchPacked : attention4GQA5,
                         {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                          partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                          projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                          projectCache[j+4],projectCache[j+5],Ref(taps,(i/10)*65536)},
                         size(c.kv_heads,1,p->blocks),size(32));
            }
"""


def backend(s):
    s = once(s,"    Pipeline exactAppend, exactRead;", """    Pipeline exactAppend, exactRead, watchDense, watchPacked;
    Buffer taps = nil;
    bool observe = false;""")
    s = once(s,"        require(exactAppend.threadExecutionWidth",'''        watchDense = pipeline(relaxed, @"osc_watch_value");
        watchPacked = pipeline(relaxed, @"osc_watch_packed");
        require(watchDense.threadExecutionWidth==32 && watchPacked.threadExecutionWidth==32,
                "Unexpected witness SIMD width");
        require(exactAppend.threadExecutionWidth''')
    s = between(s,"               const ProjectKV *project) override {","        packedCache = packed;",BEGIN)
    s = once(s,"        cache.clear();","        taps = nil;\n        cache.clear();")
    return between(s,"            if (packedCache && cache[j+4] == nil) {","            if (p->blocks) {",DISPATCH)


TAP = """        const uint step = length - 32705u;
        const uint older = (step * 503u + group.x * 131u) % 30660u;
        if (step < 63u && lane == ((13u*step + group.x) & 31u) &&
            (t == older || t + 2u == length || t + 1u == length)) {
            const uint which = t == older ? 0u : (t + 2u == length ? 1u : 2u);
            const uint base = ((step*8u + group.x)*3u + which)*10u;
            for (uint j=0; j<4; ++j) {
                witness[base+j] = as_type<uint>(key[j]);
                witness[base+4u+j] = as_type<uint>(val[j]);
            }
            witness[base+8u] = t;
            witness[base+9u] = lane;
        }
"""


def kernel(s,name,dense):
    pos = s.index("kernel void "+name+"(")
    old = s[pos:s.index("\n}",pos)+2]
    start = 11 if dense else 13
    args = ["ushort *pkc","bfloat *pks","bfloat *pkb"]
    args += ["bfloat *pvc"] if dense else ["ushort *pvc","bfloat *pvs","bfloat *pvb"]
    args = "".join("    device const "+arg+" [[buffer("+str(start+i)+")]],\n" for i,arg in enumerate(args))
    argmark = "    uint3 grid [[threadgroups_per_grid]]"
    tap = "    device uint *witness [[buffer("+("15" if dense else "19")+")]],\n"
    new = once(old,argmark,args+tap+argmark)
    new = once(new,"        uint index = group.x * capacity + t;",
        """        const bool source = t < 32704u;
        const uint index = source ? group.x * 33792u + t : group.x * capacity + (t - 32704u);""")
    new = once(new,"osc_unpack_narrow(kc, ks, kb, index, lane)",
               "osc_unpack_narrow(source ? pkc : kc, source ? pks : ks, source ? pkb : kb, index, lane)")
    if dense:
        new = once(new,"float(vc[index*128u + 4u*lane + d])","float((source ? pvc : vc)[index*128u + 4u*lane + d])")
    else:
        new = once(new,"osc_unpack4(vc, vs, vb, index, lane)",
                   "osc_unpack4(source ? pvc : vc, source ? pvs : vs, source ? pvb : vb, index, lane)")
    observed = once(new,name,"osc_watch_value" if dense else "osc_watch_packed")
    inner = "        #pragma clang loop unroll(full)\n        for (uint i = 0; i < 5; ++i) {\n            float score"
    observed = once(observed,inner,TAP+inner)
    return once(s,old,new+"\n\n"+observed)


def adapt(files):
    core = "Sources/OscillaEngine/"
    def edit(path,func):
        files[core+path] = func(files[core+path].decode()).encode()
    edit("include/OscillaEngine.h",lambda s:once(s,"bool osc_prepare_project(",API+";\nbool osc_prepare_project("))
    edit("Backend.hpp",lambda s:once(once(s,"class Backend {",
        "struct TailRead { const OscProjectView *source; OscBuffer taps; bool observe; };\nclass Backend {"),
        "const ProjectKV *project) = 0;","const TailRead& split) = 0;"))
    edit("Engine.cpp",engine)
    edit("Metal/MetalBackend.mm",backend)
    edit("Metal/LongContext.hpp",lambda s:kernel(kernel(s,"osc_cache_attention4_gqa5",False),"osc_exact_value_gqa5",True))
