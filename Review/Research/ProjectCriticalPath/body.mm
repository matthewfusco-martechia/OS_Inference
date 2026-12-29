// Appended to the stock BF16 operator host preamble, including fill(), library() and pipeline().
constexpr unsigned kvBytes=2*8*pitch*dim;
constexpr unsigned extent[4]={slots*dim*2,slots*4,slots*4,bytes};
constexpr unsigned pad=256;
static unsigned offset(unsigned layer,unsigned plane) {
    return pad+layer*(extent[plane]+2*pad);
}
static void verifySlot(Buffer b,unsigned plane,unsigned l) {
    auto p=static_cast<const uint8_t*>(b.contents)+offset(l,plane);
    for (unsigned j=0;j<pad;++j)
        check((p-pad)[j]==255 && p[extent[plane]+j]==255,"plane guard");
    if (plane==0 || plane==3) {
        auto u=reinterpret_cast<const uint16_t*>(p);
        for (unsigned j=0;j<extent[plane]/2;++j)
            check((u[j]&0x7f80)!=0x7f80,"invalid BF16");
    } else {
        auto u=reinterpret_cast<const float*>(p);
        for (unsigned j=0;j<extent[plane]/4;++j)
            check(std::isfinite(u[j]) && (plane!=1 || u[j]>0),"invalid FP32");
    }
}
// On the first rejected batch retain all eight synthetic arrays locally.
// Every failed head has a 256-bit bitmap of changed partitions, even when
// the eventual BF16 output happens to agree. The final plane has one bit.
static NSDictionary *differences(Buffer ref,Buffer test,unsigned p) {
    Buffer pair[2]={ref,test};
    for (unsigned b=0;b<2;b++) {
        char name[64];
        std::snprintf(name,sizeof(name),"failure-%u-%u.bin",p,b);
        auto f=std::fopen(name,"wbx");
        check(f!=nullptr,"diagnostic output");
        size_t n=std::fwrite(pair[b].contents,1,pair[b].length,f);
        check(std::fclose(f)==0 && n==pair[b].length,"diagnostic length");
    }
    auto a=static_cast<const uint8_t*>(ref.contents);
    auto b=static_cast<const uint8_t*>(test.contents);
    unsigned width=(p==0 || p==3)?2:4;
    unsigned per=extent[p]/width/heads;
    unsigned guard=0;
    NSMutableArray *bad=[NSMutableArray array];
    for (unsigned l=0;l<batch;l++) {
        auto head=offset(l,p);
        for (unsigned j=0;j<pad;j++) {
            guard+=a[head-pad+j]!=b[head-pad+j];
            guard+=a[head+extent[p]+j]!=b[head+extent[p]+j];
        }
        for (unsigned h=0;h<heads;h++) {
            auto base=head+h*per*width;
            if (!std::memcmp(a+base,b+base,per*width)) continue;
            unsigned count=0, first=0, old=0, now=0, bits[8]={};
            for (unsigned j=0;j<per;j++) {
                auto i=base+j*width;
                if (!std::memcmp(a+i,b+i,width)) continue;
                if (!count++) {
                    first=j;
                    std::memcpy(&old,a+i,width);
                    std::memcpy(&now,b+i,width);
                }
                unsigned block=width==2 ? j/dim : j;
                bits[block/32]|=1u<<(block%32);
            }
            NSMutableArray *row=[NSMutableArray arrayWithObjects:@(l),@(h),@(count),@(first),@(old),@(now),nil];
            for (unsigned mask:bits) [row addObject:@(mask)];
            [bad addObject:row];
        }
    }
    return @{@"control":sha(a,ref.length),@"actual":sha(b,test.length),
             @"guard_bytes":@(guard),@"bad":bad};
}
static int run() {
    Device d=MTLCopyAllDevices().firstObject;
    if (!d) d=MTLCreateSystemDefaultDevice();
    check([d.name isEqualToString:@"Apple M5 Pro"] && [d.architecture.name hasSuffix:@"s"] &&
          NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"wrong host");
    auto queue=[d newCommandQueue];
    auto base=[NSData dataWithContentsOfFile:@"stock.metal"];
    auto alt=[NSData dataWithContentsOfFile:@"g5.metal"];
    check(queue && base && alt,"missing dependencies");
    auto stock=library(d,base);
    Pipeline first[2]={pipeline(d,stock,@"sdpa_two_pass_1_d128_bf16",160),
        pipeline(d,library(d,alt),@"osc_rows_d128_bf16_g5_mt1",32)};
    Pipeline second=pipeline(d,stock,@"sdpa_two_pass_2_d128_bf16",1024);
    check(first[0]!=first[1] && first[0]!=second && first[1]!=second,"aliased pipeline");
    MTLSize grid=MTLSizeMake(8,1,blocks), threads[2]={MTLSizeMake(32,5,1),MTLSizeMake(32,1,1)};
    MTLSize mergeGrid=MTLSizeMake(heads,1,1), mergeThreads=MTLSizeMake(1024,1,1);
    unsigned calls[3]={};
    uint64_t allocated=0;
    auto alloc=[&](unsigned n) -> Buffer {
        Buffer b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
        check(b && b.length==n,"allocation");
        allocated+=n;
        return b;
    };
    Buffer q=alloc(batch*bytes), k=alloc(batch*kvBytes), v=alloc(batch*kvBytes), params=alloc(256);
    // Each layer owns disjoint Q, K and V. Preserve every intermediate until comparison.
    Buffer state[2][4];
    for (unsigned a=0;a<2;a++) for (unsigned p=0;p<4;p++)
        state[a][p]=alloc(batch*(extent[p]+2*pad));
    check(allocated==3111731456ull,"memory geometry");
    struct Params { unsigned count,stride,step; float scale; unsigned zero,blocks,one; };
    static_assert(sizeof(Params)==28);
    auto c=static_cast<Params*>(params.contents);
    fill(k,17311); fill(v,27463);
    auto kvStamp=[&]() -> NSArray* { return @[sha(k.contents,k.length),sha(v.contents,v.length)]; };
    NSArray *before=kvStamp();
    NSMutableArray *rows=[NSMutableArray array];
    NSDictionary *failure=nil;
    double gpuOrigin=0;
    auto hostOrigin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (unsigned n=16385;n<=16447 && !failure;n++) {
        @autoreleasepool {
            check(attentionBlocks('s',n,5)==blocks,"partition");
            *c={n,pitch*dim,dim,1.f/std::sqrt(128.f),0,blocks,1};
            fill(q,94531+193*n);
            auto qBefore=sha(q.contents,q.length);
            NSMutableArray *times=[NSMutableArray array];
            NSMutableArray *anchors=[NSMutableArray array];
            NSMutableArray *all=[NSMutableArray array];
            // Reference, two warm runs, then the 16 registered arms.
            for (unsigned phase=0;phase<19 && !failure;phase++) {
                @autoreleasepool {
                    const unsigned bank=phase?1:0;
                    const unsigned arm=phase<3?unsigned(phase==2):order[phase-3];
                    Buffer part=state[bank][0], sums=state[bank][1], peaks=state[bank][2], out=state[bank][3];
                    for (unsigned p=0;p<4;p++) {
                        Buffer b=state[bank][p];
                        std::memset(b.contents,255,b.length);
                    }
                    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    Command cb=[queue commandBuffer];
                    auto e=[cb computeCommandEncoder];
                    check(e!=nil,"encoder");
                    for (unsigned l=0;l<batch;l++) {
                        [e setComputePipelineState:first[arm]];
                        [e setBuffer:q offset:l*bytes atIndex:0];
                        [e setBuffer:k offset:l*kvBytes atIndex:1];
                        [e setBuffer:v offset:l*kvBytes atIndex:2];
                        [e setBuffer:part offset:offset(l,0) atIndex:3];
                        [e setBuffer:sums offset:offset(l,1) atIndex:4];
                        [e setBuffer:peaks offset:offset(l,2) atIndex:5];
                        for (unsigned j=0;j<5;j++) [e setBuffer:params offset:4*j atIndex:6+j];
                        if (arm) [e setBuffer:params offset:24 atIndex:11];
                        [e dispatchThreadgroups:grid threadsPerThreadgroup:threads[arm]];
                        ++calls[arm];
                        [e setComputePipelineState:second];
                        [e setBuffer:part offset:offset(l,0) atIndex:0];
                        [e setBuffer:sums offset:offset(l,1) atIndex:1];
                        [e setBuffer:peaks offset:offset(l,2) atIndex:2];
                        [e setBuffer:out offset:offset(l,3) atIndex:3];
                        [e setBuffer:params offset:20 atIndex:4];
                        [e setBuffer:params offset:16 atIndex:5];
                        [e dispatchThreadgroups:mergeGrid threadsPerThreadgroup:mergeThreads];
                        ++calls[2];
                    }
                    [e endEncoding];
                    complete(cb);
                    uint64_t end=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    check(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime &&
                          std::isfinite(cb.GPUEndTime),"GPU clock");
                    if (!gpuOrigin) gpuOrigin=cb.GPUStartTime;
                    long long t0=std::llround(1.e9*(cb.GPUStartTime-gpuOrigin));
                    long long t1=std::llround(1.e9*(cb.GPUEndTime-gpuOrigin));
                    check(t1>t0 && uint64_t(t1-t0)<=end-start,"command interval");
                    [times addObject:@[@(arm),@(t0),@(t1),@(start-hostOrigin),@(end-hostOrigin)]];
                    bool mismatch=false;
                    for (unsigned p=0;p<4;p++) {
                        Buffer actual=state[bank][p], ref=state[0][p];
                        auto data=static_cast<const uint8_t*>(actual.contents);
                        auto truth=static_cast<const uint8_t*>(ref.contents);
                        if (phase==0) {
                            for (unsigned l=0;l<batch;l++) verifySlot(ref,p,l);
                            auto h=sha(data+pad,extent[p]);
                            check(!std::strcmp(h.UTF8String,expected[n-16385][p]),"old control mismatch");
                            [anchors addObject:h];
                            [all addObject:sha(data,actual.length)];
                        } else if (std::memcmp(data,truth,actual.length)) mismatch=true;
                    }
                    if (mismatch) {
                        NSMutableArray *planes=[NSMutableArray array];
                        for (unsigned p=0;p<4;p++)
                            [planes addObject:differences(state[0][p],state[1][p],p)];
                        failure=@{@"n":@(n),@"phase":@(phase),@"arm":@(arm),@"planes":planes};
                    }
                }
            }
            check([qBefore isEqualToString:sha(q.contents,q.length)],"query mutation");
            [rows addObject:@{@"n":@(n),@"anchors":anchors,@"all":all,@"times":times}];
        }
    }
    auto section=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-hostOrigin;
    check([before isEqualToArray:kvStamp()],"cache mutation");
    auto triple=[](MTLSize s) -> NSArray* { return @[@(s.width),@(s.height),@(s.depth)]; };
    NSDictionary *report=@{@"schema":@1,@"device":d.name,@"blocks":@(blocks),@"batch":@(batch),
        @"pitch":@(pitch),@"allocated":@(allocated),@"sources":@[sha(base.bytes,base.length),sha(alt.bytes,alt.length)],
        @"geometry":@[triple(grid),triple(threads[0]),triple(threads[1]),triple(mergeGrid),triple(mergeThreads)],
        @"calls":@[@(calls[0]),@(calls[1]),@(calls[2])],@"section_ns":@(section),
        @"cache":before,@"rows":rows,@"failure":(failure ? (id)failure : (id)[NSNull null])};
    NSData *data=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nullptr];
    check(data && std::fwrite(data.bytes,1,data.length,stdout)==data.length && std::fputc('\n',stdout)!=EOF,
          "output failed");
    return failure ? 3 : 0;
}
int main() {
    @autoreleasepool {
        try {
            for (const char *key : {"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_CRITICAL_PASS1"}) {
                const char *s=std::getenv(key);
                check(s && !std::strcmp(s,"1"),"explicit authorization required");
            }
            return run();
        } catch (const std::exception& e) {
            std::fprintf(stderr,"BF16 pass-one guard: %s\n",e.what());
            return 1;
        }
    }
}
