// Call only after all 12 service commands drained and all 138 checks passed.
static void peer147(Model& m,Runner& r,const char* path,const std::string& before) {
    static_assert(F==35651584 && F%1024==0 && guard==256 && budget==(3ull<<30));
    auto frozen=compile(r.dev,library(r.dev,path),@"frozen");
    Arena scratch;
    scratch.device=r.dev;
    scratch.bytes=m.a.bytes;
    constexpr size_t plane=2ull*F;
    B one=scratch.alloc(plane), out=scratch.alloc(plane);
    need(scratch.bytes==2746682624ull && scratch.written.size()==2,"charged scratch");
    need(one!=out && one.gpuAddress && out.gpuAddress &&
         !(one.gpuAddress%256) && !(out.gpuAddress%256),"alignment");
    std::fill_n(data(one),F,H(0x3f80));
    const auto unity=digest(data(one),plane);
    U calls=0;
    for (U j=0;j<4;++j) {
        auto& z=m.n[j];
        for (B buf:{z.gate,z.up,z.silu,z.active})
            need(buf!=one && buf!=out && sizeOf(buf)==plane,"peer layout");
        const H* silu=data(z.silu);
        for (U i=0;i<F;++i) {
            const U mag=silu[i]&0x7fffu;
            need(!mag || mag>=128,"SiLU subnormal");
        }
        for (U k=0;k<2;++k) @autoreleasepool {
            B up=k?z.up:one;
            B ref=k?z.active:z.silu;
            check(one); check(out); check(z.gate); check(up); check(ref);
            memset(data(out),255,plane);
            auto cmd=[r.projection commandBuffer];
            need(cmd!=nil,"peer command");
            auto enc=[cmd computeCommandEncoder];
            need(enc!=nil,"peer encoder");
            [enc setComputePipelineState:frozen];
            [enc setBuffer:z.gate offset:guard atIndex:0];
            [enc setBuffer:up offset:guard atIndex:1];
            [enc setBuffer:out offset:guard atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(F/1024,1,1)
                 threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            need(cmd.status==MTLCommandBufferStatusCompleted && !cmd.error,"peer failed");
            check(one); check(out); check(z.gate); check(up); check(ref);
            need(!memcmp(data(out),data(ref),plane),k?"frozen product":"frozen SiLU");
            need(digest(data(one),plane)==unity,"unity drift");
            ++calls;
        }
    }
    need(calls==8 && m.audit()==before,"peer completeness or service drift");
}
