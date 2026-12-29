
// One shape contains eight distinct tiles. In the streamed arm, each later
// K16 step has a separate device address. In the hot arm, reuse two steps.
struct Inputs {
    Buffer lhs, rhs;
    NSArray *hashes;
    NSString *source;

    Inputs(Device device, NSData *blob, const Case& s, unsigned kind, bool hot) {
        const unsigned bytes = s.n == 128 ? 4 : 2;
        const unsigned start = s.offset[kind];
        const unsigned length = 8*32*(16*bytes + s.n*2);
        verify(start+length <= blob.length, "fixture bounds");
        auto raw = static_cast<const uint8_t *>(blob.bytes)+start;
        source = sha(raw,length);
        auto expand = [&](unsigned h,unsigned item) {
            const unsigned stride = hot ? 32 : s.k;
            Buffer buf = alloc(device, 8*h*stride*item);
            for (unsigned row=0; row<8*h; ++row) {
                auto dest = data<uint8_t>(buf)+row*stride*item;
                for (unsigned j=0; j<stride; j+=32) std::memcpy(dest+j*item,raw,32*item);
                raw += 32*item;
            }
            return buf;
        };
        lhs = expand(16,bytes);
        rhs = expand(s.n,2);
        hashes = @[identity(lhs),identity(rhs)];
    }
    void unchanged() const {
        verify([hashes isEqualToArray:@[identity(lhs),identity(rhs)]],"input changed");
    }
};

static Pipeline op(Device d,id<MTLLibrary> l,const Case& s,const char *mode,unsigned arm) {
    return pipeline(d,l,[NSString stringWithFormat:@"hx_%s_%s_%u",s.prefix,mode,arm]);
}

static void encode(id<MTLCommandBuffer> cb,Pipeline p,const Inputs& in,Buffer out,Buffer flags,
                   unsigned k,unsigned tiles) {
    auto e=[cb computeCommandEncoder];
    verify(e && tiles%8==0 && k%32==0,"dispatch");
    [e setComputePipelineState:p];
    [e setBuffer:in.lhs offset:pad atIndex:0];
    [e setBuffer:in.rhs offset:pad atIndex:1];
    [e setBuffer:out offset:pad atIndex:2];
    [e setBytes:&k length:sizeof(k) atIndex:3];
    [e setBuffer:flags offset:pad atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(tiles/4,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    [e endEncoding];
}

static bool audit(Device d,Queue q,id<MTLLibrary> lib,NSData* blob,Pipeline cast,
                  unsigned i,unsigned kind) {
    const auto& s=shapes[i];
    record(@{@"audit":@(i),@"fixture":@(kind)});
    Inputs in(d,blob,s,kind,false);
    unsigned slice=8*16*s.n, steps=s.k/16, count=steps*slice;
    Buffer f[]={alloc(d,4*count),alloc(d,4*count)};
    Buffer h[]={alloc(d,2*count),alloc(d,2*count)};
    Buffer r[]={alloc(d,4*steps*8),alloc(d,4*steps*8)};
    for (unsigned arm=0; arm<2; ++arm) {
        Pipeline p=op(d,lib,s,"audit",arm);
        auto cb=[q commandBuffer];
        encode(cb,p,in,f[arm],r[arm],s.k,8);
        auto e=[cb computeCommandEncoder];
        verify(e!=nil,"cast encoder");
        [e setComputePipelineState:cast];
        [e setBuffer:f[arm] offset:pad atIndex:0];
        [e setBuffer:h[arm] offset:pad atIndex:1];
        [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        [e endEncoding];
        finish(cb);
        in.unchanged();
        guards(f[arm]); guards(h[arm]); guards(r[arm]);
    }
    unsigned badRoute=0, bad32=0, bad16=0, first=0, nonfinite=0;
    for (unsigned j=0; j<8*steps; ++j)
        badRoute += data<uint32_t>(r[0])[j] != 0 ||
                    data<uint32_t>(r[1])[j] != routes[i][kind][(j/8)%2];
    auto a=data<uint32_t>(f[0]), b=data<uint32_t>(f[1]);
    auto ah=data<uint16_t>(h[0]), bh=data<uint16_t>(h[1]);
    for (unsigned j=0; j<count; ++j) {
        float v=std::bit_cast<float>(a[j]);
        verify(std::isfinite(v) && bf(v)==ah[j] && (ah[j]&0x7f80)!=0x7f80,"reference words");
        bad32+=a[j]!=b[j]; bad16+=ah[j]!=bh[j];
        nonfinite+=!std::isfinite(std::bit_cast<float>(b[j])) || (bh[j]&0x7f80)==0x7f80;
        if (!first && (a[j]!=b[j] || ah[j]!=bh[j])) first=j/slice+1;
    }
    NSString *tail=sha(a+count-slice,4*slice);
    if (kind==1 || kind==2)
        verify([tail isEqualToString:[NSString stringWithUTF8String:s.prior[kind-1]]],"changed hot reference");
    record(@{@"input":in.source,@"words":@(count),@"first_step":@(first),
             @"bad32":@(bad32),@"bad16":@(bad16),@"nonfinite":@(nonfinite),
             @"fp32":@[identity(f[0]),identity(f[1])],@"bf16":@[identity(h[0]),identity(h[1])],
             @"reference_tail":tail,@"bad_route":@(badRoute),@"route":identity(r[1])});
    return !(badRoute || bad32 || bad16 || nonfinite);
}

static bool timed(Device d,Queue q,id<MTLLibrary> lib,NSData* blob,unsigned i) {
    const auto& s=shapes[i];
    Inputs hot0(d,blob,s,2,true), hot1(d,blob,s,5,true), stream(d,blob,s,2,false);
    record(@{@"timing":@(i),@"input":@[hot0.source, hot1.source, stream.source]});
    Pipeline kernels[2][2];
    for (unsigned mode=0; mode<2; ++mode) for (unsigned arm=0; arm<2; ++arm)
        kernels[mode][arm]=op(d,lib,s,mode ? "stream" : "hot",arm);
    unsigned slice=8*16*s.n, count=s.tiles*16*s.n;
    Buffer out=alloc(d,4*count), flags=alloc(d,4*s.tiles);
    std::vector<uint32_t> truth(slice);
    for (unsigned j=0; j<sizeof(order)/sizeof(*order); ++j) {
        @autoreleasepool {
            const unsigned mode=order[j][0], arm=order[j][1];
            const Inputs& in=mode ? stream : (arm ? hot1 : hot0);
            std::memset(data<uint32_t>(out),255,4*count);
            std::memset(data<uint32_t>(flags),255,4*s.tiles);
            auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto cb=[q commandBuffer];
            encode(cb,kernels[mode][arm],in,out,flags,s.k,s.tiles);
            finish(cb);
            auto host=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
            verify(cb.GPUStartTime>0 && cb.GPUEndTime>cb.GPUStartTime &&
                   std::isfinite(cb.GPUEndTime),"GPU timestamps");
            auto gpu=std::llround((cb.GPUEndTime-cb.GPUStartTime)*1.e9);
            verify(gpu>0 && uint64_t(gpu)<=host,"GPU interval");
            guards(out); guards(flags); in.unchanged();
            auto values=data<uint32_t>(out);
            if (!j) {
                std::memcpy(truth.data(),values,4*slice);
                verify([sha(truth.data(),4*slice) isEqualToString:
                        [NSString stringWithUTF8String:s.prior[1]]],"warm reference");
            }
            unsigned bad=0, badPath=0;
            for (unsigned off=0; off<count; off+=slice) {
                if (std::memcmp(values+off,truth.data(),4*slice))
                    for (unsigned t=0; t<slice; ++t) bad+=values[off+t]!=truth[t];
            }
            for (unsigned t=0; t<s.tiles; ++t)
                badPath+=data<uint32_t>(flags)[t]!=(arm ? s.k/16 : 0);
            record(@{@"trial":@(j),@"mode":@(mode),@"arm":@(arm),@"gpu_ns":@(gpu),@"host_ns":@(host),
                     @"words":@(count),@"bad32":@(bad),@"bad_route":@(badPath)});
            if (bad || badPath) return false;
        }
    }
    return true;
}

static int run() {
    Device d=MTLCreateSystemDefaultDevice();
    verify([d.name isEqualToString:@"Apple M5 Pro"] &&
           NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"host");
    auto metal=[NSData dataWithContentsOfFile:@"half.metal"];
    auto blob=[NSData dataWithContentsOfFile:@"fixtures.bin"];
    auto q=[d newCommandQueue];
    verify(metal && blob && q,"inputs");
    auto fx=sha(blob.bytes,blob.length);
    verify([fx isEqualToString:[NSString stringWithUTF8String:fixtureHash]],"fixture hashes");
    record(@{@"device":d.name,@"ram":@(48ull<<30),@"shader":sha(metal.bytes,metal.length),
             @"fixtures":fx});
    NSError *err=nil;
    auto options=[MTLCompileOptions new];
    options.languageVersion=MTLLanguageVersion4_0;
    auto lib=[d newLibraryWithSource:[[NSString alloc] initWithData:metal encoding:NSUTF8StringEncoding]
                options:options error:&err];
    verify(lib!=nil,err.localizedDescription.UTF8String ?: "compile");
    auto cast=pipeline(d,lib,@"cast_trace");
    for (unsigned i=0; i<sizeof(shapes)/sizeof(*shapes); ++i)
        for (unsigned kind=0; kind<5; ++kind) {
            @autoreleasepool {
                if (!audit(d,q,lib,blob,cast,i,kind)) return 0;
            }
        }
    record(@{@"arithmetic_exact":@YES});
    for (unsigned i:measured) {
        @autoreleasepool {
            if (!timed(d,q,lib,blob,i)) return 0;
        }
    }
    record(@{@"complete":@YES});
    return 0;
}
