#include <unistd.h>
#include <string>

static std::string hash251(const void* p,size_t bytes) {
    uint8_t h[32];
    need(bytes>0 && bytes<=UINT32_MAX && CC_SHA256(p,CC_LONG(bytes),h),"digest");
    const char* digits="0123456789abcdef";
    std::string result;
    for (auto v:h) { result+=digits[v>>4]; result+=digits[v&15]; }
    return result;
}
static std::string hash251(const Buf& z) { return hash251(z.data(),z.n); }

static void capture251(char** argv) {
    static_assert(std::endian::native==std::endian::little && guard==256);
    constexpr U K=17408,N=5120,O=M*N;
    static_assert(M==2048 && K==jobs[6].k && N==jobs[6].n && sizeof(U)==4 && sizeof(H)==2);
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
    auto ref=load(d,library(argv[1]),@"reference",32);
    auto down=load(d,library(argv[2]),@"cooperative_down",32);
    auto trace=load(d,library(argv[3]),@"cooperative_down_trace",32);
    auto queue=[d newCommandQueue];
    need(queue!=nil,"queue");

    Buf x(d,M*K*2),codes(d,N*K/2),scales(d,N*K/32),biases(d,N*K/32),w(d,N*K*2);
    Buf x32(d,M*64),w32(d,N*64),prefix(d,8*O),fp32(d,4*O),y32(d,2*O);
    Buf fp(d,4*O),y(d,2*O),unused(d,256),plain(d,2*O),tap(d,12*O),traced(d,2*O);
    const std::array<const Buf*,16> all={&x,&codes,&scales,&biases,&w,&x32,&w32,
        &prefix,&fp32,&y32,&fp,&y,&unused,&plain,&tap,&traced};
    need(live==@ARENA@ && peak==live,"guarded footprint");
    for (size_t i=0;i<all.size();++i) {
        const auto* z=all[i];
        need(reinterpret_cast<uintptr_t>(z->data())%guard==0 && z->b.gpuAddress!=0 &&
             z->b.gpuAddress%guard==0,"alignment");
        for (size_t j=0;j<i;++j) {
            const auto* a=all[j];
            need(z->b.gpuAddress+z->b.length<=a->b.gpuAddress ||
                 a->b.gpuAddress+a->b.length<=z->b.gpuAddress,"alias");
        }
    }
    constexpr H lhs[]={@X@},rhs[]={@B@};
    static_assert(sizeof(lhs)==1024 && sizeof(rhs)==64);
    for (U m=0;m<M;++m) {
        H* dst=x.data()+m*K;
        for (U g=0;g<K/64;++g) {
            U phase=mix(m*(K/64)+g)&255;
            for (U i=0;i<64;++i) {
                U k=64*g+i;
                if (k<32) dst[k]=lhs[(m%16)*32+k];
                else if (k<64) dst[k]=0;
                else if (k==64) dst[k]=0x3f80;
                else if (k==65) dst[k]=0x3b80;
                else dst[k]=bf((int(mix(64*phase+i)%255)-127)/128.f);
            }
        }
        memcpy(x32.data()+m*32,dst,64);
    }
    for (U n=0;n<N;++n) {
        for (U g=0;g<K/64;++g) {
            U z=n*(K/64)+g, h=mix(z+7)&255;
            float s=1,b=0;
            if (n<32 && !g) b=std::bit_cast<float>(U(rhs[n])<<16);
            if (n>=32 && n<64 && g==1 && (n&2)) s=-1;
            if (n>=64) { s=(129+(h&63))/65536.f; b=-int(128+(h>>2))/8192.f; }
            scales.data()[z]=bf(s);
            biases.data()[z]=bf(b);
            for (U t=0;t<8;++t) {
                const U word=n>=64?mix(8*h+t):
                    ((n>=32 && g==1 && t==0)?((n&1)?0x31u:0x11u):0u);
                codes.data<U>()[8*z+t]=word;
                for (U i=0;i<8;++i)
                    w.data()[64*z+8*t+i]=bf(s*float((word>>(4*i))&15)+b);
            }
        }
        memcpy(w32.data()+32*n,w.data()+K*n,64);
    }
    const std::string fixed="@FIXED@";
    auto verify=[&](){
        for (auto z:all) z->verify();
        for (U i=0;i<7;++i) need(hash251(*all[i])==fixed.substr(i*64,64),"operand");
        for (U i=0;i<128;++i) need(unused.data()[i]==0xffff,"unexpected prefix write");
    };
    auto poison=[](const Buf& buf){
        U bad=0;
        for (size_t j=0;j<buf.n/4;++j) bad|=~buf.data<U>()[j];
        need(!bad,"output poison");
    };
    // An independently witnessed BF16 nearest-even condition at both tie parities and signs.
    auto ties=[](const U* raw,const H* rounded) {
        for (U m=0;m<M;++m) for (U n=32;n<64;++n) {
            const U expected=((n&2)?0x80000000u:0u)|((n&1)?0x3f818000u:0x3f808000u);
            const H yword=H(((n&2)?0x8000u:0u)|((n&1)?0x3f82u:0x3f80u));
            need(raw[m*N+n]==expected && rounded[m*N+n]==yword,"signed tie");
        }
    };
    std::array<U,1024> blocks{};
    auto cancellation=[&](const U* f,bool collect) {
        const char* gold[]={"@P0@","@P1@"};
        for (U p=0;p<2;++p) {
            for (U m=0;m<M;++m) {
                const U* src=f+p*O+m*N;
                U* dst=blocks.data()+p*512+(m%16)*32;
                if (collect && m<16) memcpy(dst,src,128);
                else need(!memcmp(dst,src,128),"cancel rows");
            }
            need(hash251(blocks.data()+p*512,2048)==gold[p],"cancel digest");
        }
    };
    verify();
    for (U i=7;i<16;++i) poison(*all[i]);
    const U narrow[]={M,N,32,1}, full[]={M,N,K,0};
    dispatch(queue,ref,N/32,M/16,32,{{x32},{w32},{fp32},{y32},{prefix}},narrow);
    verify();
    finite(prefix.data<U>(),2*O);
    cancellation(prefix.data<U>(),true);
    same(fp32.data<U>(),prefix.data<U>()+O,4*O,"K32 final");
    casts(fp32.data<U>(),y32.data(),O);
    const auto narrowHash=hash251(prefix);
    poison(fp);poison(y);
    dispatch(queue,ref,N/32,M/16,32,{{x},{w},{fp},{y},{unused}},full);
    verify();
    casts(fp.data<U>(),y.data(),O);
    ties(fp.data<U>(),y.data());
    for (U m=0;m<M;++m)
        same(fp.data<U>()+m*N,fp32.data<U>()+m*N,128,"zero continuation");
    const auto fullHash=hash251(fp)+hash251(y);
    poison(plain);
    dispatch(queue,down,N/64,M/64,32,{{x},{codes},{scales},{biases},{plain}},full);
    verify();
    same(plain.data(),y.data(),2*O,"ordinary");
    casts(fp.data<U>(),plain.data(),O);
    ties(fp.data<U>(),plain.data());
    poison(traced);poison(tap);
    dispatch(queue,trace,N/64,M/64,32,{{x},{codes},{scales},{biases},{traced},{tap}},full);
    verify();
    need(hash251(prefix)==narrowHash && hash251(fp)+hash251(y)==fullHash,"reference changed");
    same(fp32.data<U>(),prefix.data<U>()+O,4*O,"narrow changed");
    casts(fp32.data<U>(),y32.data(),O);
    cancellation(tap.data<U>(),false);
    cancellation(tap.data<U>(),true);
    same(prefix.data<U>(),tap.data<U>(),8*O,"prefix");
    same(fp.data<U>(),tap.data<U>()+2*O,4*O,"terminal");
    casts(tap.data<U>()+2*O,traced.data(),O);
    ties(tap.data<U>()+2*O,traced.data());
    same(y.data(),traced.data(),2*O,"traced output");
    same(plain.data(),traced.data(),2*O,"ordinary changed");
    auto two=[](const Buf& z) { return hash251(z.data<U>(),4*O)+hash251(z.data<U>()+O,4*O); };
    const auto proof=fixed+two(prefix)+fullHash+two(tap)+hash251(tap.data<U>()+2*O,4*O)+hash251(traced)+hash251(plain);
    need(proof.size()==1024 && sizeof(blocks)==4096,"proof");
    need(fwrite(blocks.data(),1,sizeof(blocks),stdout)==sizeof(blocks) &&
         fwrite(proof.data(),1,proof.size(),stdout)==proof.size() && !fflush(stdout) && !ferror(stdout),"output");
}
int main(int argc,char** argv) {
    if (argc!=5 || strcmp(argv[4],"--barrier")) return 1;
    int fd=-1;
    try {
        fd=channel();
        barrier(fd,'R','G');
        @autoreleasepool {
            capture251(argv);
        }
        need(live==0,"drain");
        barrier(fd,'D','E');
        const int status=::close(fd);
        fd=-1;
        need(status==0,"control close");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr,"%s\n",e.what());
        if (fd>=0 && ::close(fd)!=0) fprintf(stderr,"control close failed\n");
        return 2;
    }
}
