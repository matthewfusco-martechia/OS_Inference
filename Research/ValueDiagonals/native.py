"""Source transformation only. No compilation, process creation or input access."""
def once(t, a, b):
    if t.count(a) != 1:
        raise ValueError("source anchor " + a[:40])
    return t.replace(a, b)


def cut(t, left, right, patch):
    first = t.index(left)
    return t[:first] + patch + t[t.index(right, first + len(left)):]


def common(t):
    for a,b in (("OS_RESEARCH_VALUE","OS_VALUE_PHASE"),("OS_TAIL_OBSERVE","OS_VALUE_OBSERVE"),
                ("OS_MIXED_","OS_VALUE_"),('"k32-vbf4"','"32-32"'),('"k32"','"64-64"')):
        t = t.replace(a,b)
    return t


def engine(t):
    t = common(t)
    t = once(t, "split->taps.bytes,262144", "split->taps.bytes,1048576+(split->observe ? 311296 : 0)")
    t = once(t, "const size_t layer = d/6;\n            const bool dense = mixed && (layer%10==5);",
             "const bool narrow = mixed;")
    return once(once(t,"{64,8,8,256,0,0}","{64,8,8,64,8,8}"),"(dense ? b : a)","(narrow ? b : a)")


def metal(k, g, verify):
    # Reuse both pinned append operators verbatim, changing one symbol. The V
    # accessor in G32 uses the same 32-channel routine as the K operand.
    a = "kernel void osc_cache_append4("
    b = "kernel void osc_cache_attention4_gqa5("
    c = "kernel void osc_watch_packed("
    d = "kernel void osc_exact_value_append("
    a32 = g[g.index(a):g.index("\n}",g.index(a))+2].replace("osc_cache_append4","vp_append32")
    gqa = k[k.index(b):k.index(c)]
    watch = k[k.index(c):k.index(d)]
    watch = cut(watch, "            const uint base = ((step*", "        }\n        #pragma", """            // Older prompt, one earlier generated row when available, current generated row.
            const uint base = ((step*8u + group.x)*3u + which)*4u;
            if (which != 1u || step != 0u) {
                for (uint j=0; j<4; ++j) witness[base+j] = as_type<uint>(val[j]);
            }
""")
    more = once(gqa+watch,"osc_cache_attention4_gqa5(","vp_read32(")
    more = once(more,"osc_watch_packed(","vp_watch32(")
    if more.count('osc_unpack4(source ? pvc') != 2:
        raise ValueError("V source")
    more = more.replace("osc_unpack4(source ? pvc","osc_unpack_narrow(source ? pvc")
    return k[:k.index(c)]+watch+a32+"\n"+more+verify+'\n)metal";\n'


def backend(m,margin):
    m = once(m,"Pipeline exactAppend, exactRead, watchDense, watchPacked;",
             "Pipeline append32, read32, watch32, watchPacked, verifyWrite;\n    bool narrow = false;")
    m = cut(m,"        exactAppend = pipeline", "        append4 = pipeline", """        append32 = pipeline(relaxed, @"vp_append32");
        read32 = pipeline(relaxed, @"vp_read32");
        watch32 = pipeline(relaxed, @"vp_watch32");
        watchPacked = pipeline(relaxed, @"osc_watch_packed");
        verifyWrite = pipeline(relaxed, @"vp_verify");
        require(append32.threadExecutionWidth == 32 && read32.threadExecutionWidth == 32 &&
                watch32.threadExecutionWidth == 32 && watchPacked.threadExecutionWidth == 32 &&
                verifyWrite.threadExecutionWidth == 32, "Unexpected SIMD width");
""")
    m = once(m,"observe = split.observe;", """observe = split.observe;
        narrow = split.source[4].bytes == 8u*33792u*8u;""")
    m = once(m,"        p->position = position;", """        require(step < 63 && position == 32704 + step && p->forced == -1, "Unregistered feedback");
        p->position = position;""")
    m = cut(m, "            const bool dense = cache[j+4]", "            if (p->blocks) {", """            require(cache[j+4] && projectCache[j+4] && i<40, "Missing packed V");
            dispatch(narrow ? append32 : append4,
                     {keys,values,cache[j],cache[j+1],cache[j+2],cache[j+3],
                      cache[j+4],cache[j+5],PARAM(capacity),PARAM(privatePosition)},
                     narrow ? size(c.kv_heads*4,2) : size(c.kv_heads*2,3), size(32));
            if (observe)
                dispatch(verifyWrite,{values,cache[j+3],cache[j+4],cache[j+5],
                         PARAM(privatePosition),PARAM(capacity),Ref(taps,i*24576),
                         PARAM(vocab)},size(1),size(32));
            dispatch(observe ? (narrow ? watch32 : watchPacked) : (narrow ? read32 : attention4GQA5),
                     {qr,cache[j],cache[j+1],cache[j+2],cache[j+3],cache[j+4],cache[j+5],
                      partials,sums,maxima,PARAM(count),PARAM(capacity),PARAM(scale),
                      projectCache[j],projectCache[j+1],projectCache[j+2],projectCache[j+3],
                      projectCache[j+4],projectCache[j+5],Ref(taps,i*24576)},
                     size(c.kv_heads,1,p->blocks),size(32));
""")
    # Put the explicit V width into a new trailing constant field. Preserve
    # all pre-existing offsets and the ring's 256-byte stride.
    m = once(m, "uint32_t prefix, pitch, privatePosition;", "uint32_t prefix, pitch, privatePosition, valueWidth;")
    m = once(m, "p->privatePosition = position - p->prefix;", """p->privatePosition = position - p->prefix;
        p->valueWidth = narrow ? 32u : 64u;""")
    m = once(m,"PARAM(vocab)},size(1),size(32));","PARAM(valueWidth)},size(1),size(32));")
    start = margin.index("        if (snapshots &&")
    extra = margin[start:margin.index("        commands[s] = cb;",start)]
    extra = once(extra,"snapshots && (step == 41 || step == 47)", "observe && step == 42")
    extra = once(extra,"(step == 41 ? 0 : 311296)", "1048576").replace("snapshots","taps")
    return once(m,"        commands[s] = cb;",extra+"        commands[s] = cb;")
