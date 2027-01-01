#include <unistd.h>
#include <time.h>
#include <cmath>
#include <string>

using Word=uint64_t;
using Hash=std::array<uint8_t,32>;
static Word now257() {return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);}
static std::string commitment(const Hash* ids) {
    Hash h{};
    need(CC_SHA256(ids,160,h.data())!=nullptr,"commitment");
    const char* text="0123456789abcdef";
    std::string result;
    for (auto x:h) {result+=text[x>>4];result+=text[x&15];}
    return result;
}
static void poison257(Buf& z) {
    z.poison();
    const U* p=z.data<U>();
    U bad=0;
    for (size_t i=0;i<z.n/4;++i) bad|=~p[i];
    need(!bad,"poison");
}
static void capture257(char** argv) {
    static_assert(std::endian::native==std::endian::little && sizeof(double)==8 && sizeof(Hash)==32);
    constexpr U K=HIDDEN,N=D,T=M*N,F=M*K,W=N*K;
    static_assert(M==2048 && N==5120 && K==17408 && guard==256);
    static_assert(jobs[4].seed==5 && jobs[5].seed==6 && jobs[6].seed==7);
    std::array<Word,32> h={257,10,M,N,K,0,0,0};
    std::array<std::array<Word,16>,10> rows{};
    std::array<Hash,24> ids{};
    h[8]=now257();
    auto d=MTLCreateSystemDefaultDevice();
    need(d && [d.name isEqualToString:@"Apple M5 Pro"] &&
         NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"device");
    auto library=[&](const char* path) {
        NSString *s=[NSString stringWithUTF8String:path];
        need(s.length,"path");
        NSError *error=nil;
        auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:s] error:&error];
        need(lib && !error,"library");
        return lib;
    };
    auto queue=[d newCommandQueue];
    need(queue!=nil,"queue");
    auto cast=load(d,library(argv[2]),@"activate",128);
    auto ref=load(d,library(argv[3]),@"reference",32);
    auto frozen=load(d,library(argv[5]),@"frozen",128);
    h[14]=d.maxThreadgroupMemoryLength;
    h[15]=d.currentAllocatedSize;
    h[9]=now257();
    auto staged=load(d,library(argv[1]),@"service_local",128);
    h[16]=d.currentAllocatedSize;
    h[18]=staged.threadExecutionWidth;
    h[19]=staged.maxTotalThreadsPerThreadgroup;
    h[20]=staged.staticThreadgroupMemoryLength;
    h[10]=now257();
    auto candidate=load(d,library(argv[4]),@"cooperative_down",32);
    h[17]=d.currentAllocatedSize;
    h[21]=candidate.threadExecutionWidth;
    h[22]=candidate.maxTotalThreadsPerThreadgroup;
    h[23]=candidate.staticThreadgroupMemoryLength;
    h[11]=now257();
    need(h[8]<h[9] && h[9]<h[10] && h[10]<h[11],"pipeline clock");
    need(h[20]>=18432 && h[20]<=h[14] && !h[23],"static memory");

    Buf seed(d,2*T),dense(d,2*W),codes(d,W/2),scales(d,W/32),biases(d,W/32);
    Buf gate(d,2*F),up(d,2*F),silu(d,2*F),active(d,2*F),peer(d,2*F),unit(d,2*F);
    Buf fp(d,4*T),y(d,2*T),unused(d,256),out(d,2*T);
    const std::array<const Buf*,15> all={&gate,&up,&silu,&active,&peer,&seed,&codes,&scales,
                                        &biases,&dense,&fp,&y,&unit,&unused,&out};
    h[5]=peak;
    need(live==peak && peak==761077504,"arena");
    for (size_t i=0;i<all.size();++i) {
        const auto* z=all[i];
        need(reinterpret_cast<uintptr_t>(z->data())%guard==0 && z->b.gpuAddress &&
             z->b.gpuAddress%guard==0,"alignment");
        for (size_t j=0;j<i;++j) {
            const auto* a=all[j];
            need(z->b.gpuAddress+z->b.length<=a->b.gpuAddress ||
                 a->b.gpuAddress+a->b.length<=z->b.gpuAddress,"alias");
        }
    }
    auto guards=[&](){
        for (auto z:all) z->verify();
        auto p=unused.data();
        for (U i=0;i<128;++i) need(p[i]==0xffff,"unexpected prefix");
    };
    auto setup=[&](Pipe p,U nx,U ny,U nt,std::initializer_list<Bind> binds,const U* shape=nullptr){
        dispatch(queue,p,nx,ny,nt,binds,shape);
        guards();
        ++h[6];
    };
    auto weightsFor=[&](U k){
        weights(dense.data(),codes.data<U>(),scales.data(),biases.data(),W,k);
        for (U j=6;j<=9;++j) ids[j]=all[j]->digest();
    };
    inputs(seed.data(),T,5);
    ids[5]=seed.digest();
    const U producer[]={M,K,N,0};
    for (U r=0;r<2;++r) {
        weightsFor(5+r);
        Buf& dest=r?up:gate;
        poison257(dest);
        setup(staged,K/64,M/64,128,{{seed},{codes},{scales},{biases},{dest}},producer);
        for (U j=5;j<=9;++j) need(ids[j]==all[j]->digest(),"producer inputs");
        ids[r]=dest.digest();
    }
    poison257(silu);poison257(active);
    setup(cast,F/128,1,128,{{gate},{up},{silu},{active}});
    ids[2]=silu.digest();ids[3]=active.digest();
    auto a=silu.data(),b=up.data(),p=active.data();
    for (U i=0;i<F;++i) {
        const U mag=a[i]&0x7fff;
        need((mag==0 || mag>=128) && mag<0x7f80 && (p[i]&0x7f80)!=0x7f80 &&
             bf(std::bit_cast<float>(U(a[i])<<16)*std::bit_cast<float>(U(b[i])<<16))==p[i],"cast");
    }
    std::fill_n(unit.data(),F,H(0x3f80));
    ids[12]=unit.digest();
    poison257(peer);
    setup(frozen,F/1024,1,128,{{gate},{unit},{peer}});
    same(silu.data(),peer.data(),2*F,"SiLU");
    ids[13]=peer.digest();
    need(ids[13]==ids[2] && unit.digest()==ids[12],"unit");
    poison257(peer);
    setup(frozen,F/1024,1,128,{{gate},{up},{peer}});
    same(active.data(),peer.data(),2*F,"product");
    ids[4]=peer.digest();
    need(ids[3]==ids[4] && commitment(ids.data())==argv[6],"corrected commitment");
    for (U i=0;i<=5;++i) need(ids[i]==all[i]->digest(),"activation inputs");
    weightsFor(7);
    const U oracleShape[]={M,N,K,0};
    poison257(fp);poison257(y);
    setup(ref,N/32,M/16,32,{{active},{dense},{fp},{y},{unused}},oracleShape);
    casts(fp.data<U>(),y.data(),T);
    ids[10]=fp.digest();ids[11]=y.digest();
    auto audit=[&](){
        guards();
        for (U i=0;i<13;++i) need(all[i]->digest()==ids[i],"payload changed");
    };
    audit();
    need(h[6]==6,"setup count");
    h[24]=d.currentAllocatedSize;
    h[12]=now257();

    constexpr U order[]={0,1, 0,1, 1,0, 0,1, 1,0};
    double lastEnd=0;
    for (U i=0;i<10;++i) {
        auto& t=rows[i];
        t[0]=i;t[1]=order[i];
        t[3]=now257();
        poison257(out);
        t[4]=now257();
        @autoreleasepool {
            const U threads=order[i]?32u:128u;
            t[2]=threads;
            const U shape[]={M,N,K,0};
            Pipe pipe=order[i]?candidate:staged;
            t[12]=d.currentAllocatedSize;
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            need(enc!=nil,"encoder");
            t[5]=now257();
            [enc setComputePipelineState:pipe];
            U pos=0;
            for (auto z:{&active,&codes,&scales,&biases,&out}) {
                [enc setBuffer:z->b offset:guard atIndex:pos++];
            }
            [enc setBytes:shape length:sizeof(shape) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N/64,M/64,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            [enc endEncoding];
            [cmd commit];
            t[6]=now257();
            t[13]=d.currentAllocatedSize;
            [cmd waitUntilCompleted];
            need(cmd.status==MTLCommandBufferStatusCompleted && !cmd.error,"completion");
            t[7]=now257();
            t[14]=d.currentAllocatedSize;
            const double s=cmd.GPUStartTime,e=cmd.GPUEndTime;
            need(std::isfinite(s) && std::isfinite(e) && s>0 && e>s && s>=lastEnd,"GPU order");
            t[10]=std::bit_cast<Word>(s);t[11]=std::bit_cast<Word>(e);
            lastEnd=e;
        }
        t[15]=d.currentAllocatedSize;
        t[8]=now257();
        for (U j=4;j<=8;++j) need(t[j]>t[j-1],"host clock");
        ++h[7];
        guards();
        same(out.data(),y.data(),2*T,"down");
        casts(fp.data<U>(),out.data(),T);
        ids[14+i]=out.digest();
        need(ids[14+i]==ids[11],"output digest");
        audit();
        t[9]=now257();
        need(t[9]>t[8],"audit clock");
    }
    h[25]=d.currentAllocatedSize;
    h[13]=now257();
    static_assert(sizeof(h)+sizeof(rows)+sizeof(ids)==2304);
    need(h[7]==10 && h[13]>=rows.back()[9],"count");
    need(fwrite(h.data(),1,sizeof(h),stdout)==sizeof(h) &&
         fwrite(rows.data(),1,sizeof(rows),stdout)==sizeof(rows) &&
         fwrite(ids.data(),1,sizeof(ids),stdout)==sizeof(ids) && !fflush(stdout) && !ferror(stdout),"output");
}
