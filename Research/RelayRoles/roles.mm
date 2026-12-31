#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "fixture.hpp"
#include <initializer_list>
#include <CommonCrypto/CommonDigest.h>
#include <array>

using namespace roles;
using Pipe=id<MTLComputePipelineState>;
static size_t live=0,peak=0;
struct Buf {
    id<MTLBuffer> b;
    size_t n;
    Buf(id<MTLDevice> dev,size_t bytes):n(bytes) {
        need(bytes && bytes+2*guard<=limit-live,"buffer budget");
        b=[dev newBufferWithLength:bytes+2*guard options:MTLResourceStorageModeShared];
        need(b && b.contents && b.length==bytes+2*guard,"allocation");
        live+=b.length;
        peak=std::max(peak,live);
        memset(b.contents,255,b.length);
    }
    Buf(const Buf&)=delete;
    ~Buf(){live-=b.length;}
    template<typename T=H> T* data() const {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(b.contents)+guard);
    }
    void poison(){memset(data(),255,n);}
    auto digest() const {
        std::array<uint8_t,CC_SHA256_DIGEST_LENGTH> h{};
        need(n<=UINT32_MAX && CC_SHA256(data(),CC_LONG(n),h.data()),"input hash");
        return h;
    }
    void verify() const {
        auto p=static_cast<const uint8_t*>(b.contents);
        for (size_t j=0;j<guard;++j)
            need(p[j]==255 && p[guard+n+j]==255,"changed guard");
    }
};
struct Bind {const Buf& buf; size_t offset=0;};
static Pipe load(id<MTLDevice> dev,id<MTLLibrary> lib,NSString *name,U width) {
    auto f=[lib newFunctionWithName:name];
    need(f!=nil,"missing entry");
    NSError *err=nil;
    auto p=[dev newComputePipelineStateWithFunction:f error:&err];
    need(p && !err && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=width,"pipeline");
    return p;
}
static void dispatch(id<MTLCommandQueue> queue,Pipe p,U nx,U ny,U threads,
                     std::initializer_list<Bind> binds,const U* shape=nullptr) {
    @autoreleasepool {
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        need(enc!=nil,"command");
        [enc setComputePipelineState:p];
        U index=0;
        for (auto& arg:binds) {
            need(arg.offset<arg.buf.n && arg.offset%256==0,"offset");
            if (shape && index==6) ++index;
            [enc setBuffer:arg.buf.b offset:guard+arg.offset atIndex:index];
            ++index;
        }
        if (shape) [enc setBytes:shape length:16 atIndex:binds.size()==5?5:6];
        [enc dispatchThreadgroups:MTLSizeMake(nx,ny,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        need(cmd.status==MTLCommandBufferStatusCompleted && !cmd.error,"GPU error");
        for (auto& arg:binds) arg.buf.verify();
    }
}

static int run(const char* candidate,const char* control) {
    static_assert(std::endian::native==std::endian::little);
    need(putchar('R')!=EOF && !fflush(stdout) && getchar()=='G',"startup");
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
    auto left=library(control),right=library(candidate);
    auto ref=load(d,left,@"reference",32), act=load(d,left,@"activate",128);
    auto tap=load(d,right,@"relay_tap",128), panel=load(d,right,@"relay_panel",128);
    auto queue=[d newCommandQueue];
    need(queue!=nil,"queue");
    constexpr U plane=M*HIDDEN*2;
    Buf input(d,plane), gateRef(d,plane), gateTest(d,plane);
    size_t prefixes=0,coeff=0,outputs=0;
    for (Role role:jobs) @autoreleasepool {
        U n=role.n,k=role.k,out=M*n,nk=n*k;
        fprintf(stderr,"role=%s control\n",role.name);
        Buf weightsBF(d,2*nk), codes(d,nk/2), scales(d,nk/32), biases(d,nk/32);
        Buf fp(d,out*4),y(d,out*2),fpTest(d,out*4),yTest(d,out*2);
        if (role.seed!=7) inputs(input.data(),M*k,role.seed<=3?1:role.seed<=5?role.seed:5);
        weights(weightsBF.data(),codes.data<U>(),scales.data(),biases.data(),nk,role.seed);
        const auto before=input.digest();
        const U full[]={M,n,k,0},audit[]={M,n,k,1};
        dispatch(queue,ref,n/S,M/16,32,{{input},{weightsBF},{fp},{y},{fpTest}},full);
        need(before==input.digest(),"reference input changed");
        casts(fp.data<U>(),y.data(),out);
        {
            U len=M*S*k/16;
            Buf a(d,len*4),b(d,len*4),w(d,S*k*2);
            Buf f(d,M*S*4),t(d,M*S*4),u(d,M*S*2),v(d,M*S*2);
            const U shape[]={M,S,k,1};
            for (U j=0;j<3;++j) {
                U col=stripe(role,j),off=col*k;
                fprintf(stderr,"role=%s stripe=%u\n",role.name,col);
                for (auto z:{&a,&b,&w,&f,&t,&u,&v}) z->poison();
                dispatch(queue,ref,1,M/16,32,{{input},{weightsBF,off*2},{f},{u},{a}},shape);
                dispatch(queue,tap,1,M/64,128,{{input},{codes,off/2},{scales,off/32},
                    {biases,off/32},{v},{t},{w},{b}},shape);
                same(weightsBF.data()+off,w.data(),w.n,"coeff");
                finite(a.data<U>(),len);
                same(a.data(),b.data(),a.n,"prefix");
                same(a.data<U>()+len-M*S,f.data(),f.n,"last carry");
                same(f.data(),t.data(),f.n,"tap FP32");
                same(u.data(),v.data(),u.n,"tap BF16");
                casts(f.data<U>(),u.data(),M*S);
                for (U m=0;m<M;++m)
                    same(fp.data<U>()+m*n+col,f.data<U>()+m*S,S*4,"full vs tap");
                prefixes+=len;
                coeff+=S*k;
            }
        }
        fprintf(stderr,"role=%s full\n",role.name);
        fpTest.poison();
        dispatch(queue,panel,n/S,M/64,128,{{input},{codes},{scales},{biases},{yTest},{fpTest}},audit);
        same(fp.data(),fpTest.data(),fp.n,"full FP32");
        same(y.data(),yTest.data(),y.n,"full BF16");
        yTest.poison(); fpTest.poison();
        dispatch(queue,panel,n/S,M/64,128,{{input},{codes},{scales},{biases},{yTest},{fpTest}},full);
        same(y.data(),yTest.data(),y.n,"compact BF16");
        for (U i=0;i<out;++i) need(fpTest.data<U>()[i]==0xffffffffu,"compact witness write");
        need(before==input.digest(),"candidate input changed");
        outputs+=out;
        if (role.seed==5) {
            memcpy(gateRef.data(),y.data(),plane);
            memcpy(gateTest.data(),yTest.data(),plane);
        }
        if (role.seed==6) {
            Buf s(d,plane),sTest(d,plane),active(d,plane);
            input.poison();
            dispatch(queue,act,out/128,1,128,{{gateRef},{y},{s},{active}});
            dispatch(queue,act,out/128,1,128,{{gateTest},{yTest},{sTest},{input}});
            same(s.data(),sTest.data(),plane,"silu");
            same(active.data(),input.data(),plane,"swiglu");
            for (U i=0;i<out;++i) {
                float g=std::bit_cast<float>(U(s.data()[i])<<16);
                float u=std::bit_cast<float>(U(y.data()[i])<<16);
                need(bf(g*u)==input.data()[i],"activated product cast");
                need((s.data()[i]&0x7f80)!=0x7f80 && (input.data()[i]&0x7f80)!=0x7f80,"activation");
            }
        }
    }
    need(prefixes==591396864 && coeff==4620288 && outputs==106954752 &&
         peak==1140466688 && live==3*(plane+2*guard),"incomplete role accounting");
    need(printf("{\"ok\":true,\"roles\":7,\"rows\":2048,\"columns_per_tap\":96,"
                "\"prefixes\":%zu,\"coefficients\":%zu,\"full_words\":%zu,"
                "\"activation_words\":%u,\"peak_buffer_bytes\":%zu}\n",
                prefixes,coeff,outputs,2*M*HIDDEN,peak)>0 && !fflush(stdout) && getchar()=='E',"finish");
    return 0;
}
int main(int argc,char** argv) {
    @autoreleasepool {
        if (argc!=4 || strcmp(argv[3],"--barrier")) return 1;
        try { return run(argv[1],argv[2]); }
        catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 2; }
    }
}
