"""Isolated extension of the existing native tail. Keep the stock pipelines intact."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
API="""int32_t osc_vfix_select(OscProjectView source, const OscProjectView *fields,
        size_t fieldCount, uint32_t layer, uint32_t start, uint32_t rows,
        OscBuffer side, bool confirm);
"""
FIELDS="""bool observe; const OscProjectView *fix; bool apply; };"""
COUNTERS="""
    const uint nr = simd_sum(coverage), nx = simd_sum(present);
    const uint nc = simd_sum(changed), nb = simd_sum(badWords);
    if (lane == 0u) {
        atomic_fetch_add_explicit(counters+0,nr,memory_order_relaxed);
        atomic_fetch_add_explicit(counters+1,nx,memory_order_relaxed);
        atomic_fetch_add_explicit(counters+2,nc,memory_order_relaxed);
        atomic_fetch_add_explicit(counters+3,nb,memory_order_relaxed);
    }
"""
ARGS="""    device const uint *corrections [[buffer(20)]],
    device atomic_uint *counters [[buffer(21)]],
"""
VALUE="        float4 val = osc_unpack4(source ? pvc : vc, source ? pvs : vs, source ? pvb : vb, index, lane);"


def once(t,old,new):
    if t.count(old)!=1:
        raise ValueError("wrong source marker "+old[:38])
    return t.replace(old,new)


def engine(t):
    t=once(t,'(mixed || std::strcmp(policy,"64-64")==0)','(!mixed && std::strcmp(policy,"64-64")==0)')
    t=once(t,"        uintptr_t cursor = reinterpret_cast<uintptr_t>(kv[0].data);","""        if (split->fix)
            claim(split->fix->data,split->fix->bytes,40u*8u*33792u*8u);
        require(!split->apply || split->fix, "Missing repair plane");
        uintptr_t cursor = reinterpret_cast<uintptr_t>(kv[0].data);""")
    t=once(t,"    if (!model || model->projectPrepared || !source || !kv || sourceCount != 240 || kvCount != 240 ||",
           """    const char *role = std::getenv("OS_FREE_REPAIR");
    const bool bare = role && std::strcmp(role,"reference")==0;
    const bool shadow = role && std::strcmp(role,"shadow")==0;
    const bool applied = role && std::strcmp(role,"change")==0;
    const bool watched = role && std::strcmp(role,"observed")==0;
    if (!(bare || shadow || applied || watched) || !model || model->projectPrepared ||
        !source || !kv || sourceCount!=(bare ? 240u : 241u) || kvCount!=240 ||
        !mode || (std::strcmp(mode,"1")==0) != (shadow || watched) ||""")
    t=once(t,'    const TailRead split{source,taps,std::strcmp(mode,"1") == 0};',
           '''    const TailRead split{source,taps,shadow || watched,bare ? nullptr : source+240,applied || watched};''')
    return t+(HERE/"Select.cpp.in").read_text()


def kernel(t,name):
    i=t.index("kernel void "+name+"(")
    return t[i:t.index("\n}",i)+2]


def duplicate(source,name):
    section=kernel(source,name)
    t=once(section,name,"repair_"+name)
    k="    uint3 grid [[threadgroups_per_grid]]"
    t=once(t,k,ARGS+k)
    k="    const uint block = group.z;"
    t=once(t,k,"    uint coverage=0u, present=0u, changed=0u, badWords=0u;\n"+k)
    t=once(t,VALUE,VALUE+"\n"+(HERE/"Inject.metal.in").read_text().rstrip())
    return t[:-1]+COUNTERS+"}"


def metal(t):
    additions=[duplicate(t,n) for n in ("osc_cache_attention4_gqa5","osc_watch_packed")]
    return once(t,')metal";',"\n".join(additions)+'\n)metal";')


def backend(t):
    t=once(t,"    bool narrow = false;","""    bool narrow = false;
    Pipeline sparseV, sparseWatch;
    Buffer corrections = nil;
    bool applyV = false;""")
    t=once(t,'        verifyWrite = pipeline(relaxed, @"vp_verify");','''        verifyWrite = pipeline(relaxed, @"vp_verify");
        sparseV = pipeline(relaxed, @"repair_osc_cache_attention4_gqa5");
        sparseWatch = pipeline(relaxed, @"repair_osc_watch_packed");
        require(sparseV.threadExecutionWidth==32 && sparseWatch.threadExecutionWidth==32,
                "Unexpected repair SIMD width");''')
    t=once(t,"        observe = split.observe;","""        observe = split.observe;
        require(!corrections && !applyV, "Stale correction");
        if (split.fix)
            corrections = wrap(const_cast<void *>(split.fix->data),split.fix->bytes);
        applyV = split.apply;""")
    t=once(t,"        taps = nil;","""        corrections = nil;
        applyV = false;
        taps = nil;""")
    i=t.index("            dispatch(observe ? (narrow ? watch32")
    prior=t[i:t.index("            if (p->blocks)",i)]
    call=once(prior,"observe ? (narrow ? watch32 : watchPacked) : (narrow ? read32 : attention4GQA5)",
              "observe ? sparseWatch : sparseV")
    call=once(call,"Ref(taps,i*24576)}","""Ref(taps,i*24576),
                      Ref(corrections,i*8u*33792u*8u), Ref(taps,983040u+(i*63u+step)*16u)}""")
    return once(t,prior,"""            if (applyV) {
                require(!narrow && corrections && i<40 && step<63, "Missing correction binding");
"""+call+"            } else {\n"+prior+"            }\n")


def adapt(files,core):
    edits={"Engine.cpp":engine,"Metal/LongContext.hpp":metal,"Metal/MetalBackend.mm":backend,
           "include/OscillaEngine.h":lambda t:once(t,"bool osc_generate_tail(",API+"bool osc_generate_tail("),
           "Backend.hpp":lambda t:once(t,"bool observe; };",FIELDS)}
    for k,func in edits.items():
        files[core+k]=func(files[core+k].decode()).encode()
