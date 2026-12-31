#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <map>
#include <cmath>
#include <string>
#include <vector>
#include "../RelayRoles/fixture.hpp"

using namespace roles;
using Clock=unsigned long long;
using B=id<MTLBuffer>;
using P=id<MTLComputePipelineState>;
using C=id<MTLCommandBuffer>;
constexpr U T=M*D, V=M*1024, F=M*HIDDEN;
constexpr size_t budget=3ull<<30;
constexpr U per=17,npass=4*per;
static Clock now(){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);}
static std::string digest(const void* p,size_t len){
    uint8_t h[32];
    need(len<=UINT32_MAX && CC_SHA256(p,CC_LONG(len),h),"digest");
    char out[65];
    for (U i=0;i<32;++i) snprintf(out+2*i,3,"%02x",h[i]);
    return out;
}
static size_t sizeOf(B b){return b.length-2*guard;}
template<typename A=H> static A* data(B b){
    return reinterpret_cast<A*>(static_cast<uint8_t*>(b.contents)+guard);
}
static void check(B b){
    auto p=static_cast<uint8_t*>(b.contents);
    for (U i=0;i<guard;++i) need(p[i]==255 && p[b.length-guard+i]==255,"overrun");
}
struct Arena {
    id<MTLDevice> device;
    size_t bytes=0;
    std::vector<B> fixed,written;
    B alloc(size_t n,bool permanent=false){
        need(n && n+guard*2<=budget-bytes,"allocation ceiling");
        B b=[device newBufferWithLength:n+guard*2 options:MTLResourceStorageModeShared];
        need(b && b.contents && b.length==n+guard*2,"allocation");
        memset(b.contents,255,b.length);
        bytes+=b.length;
        (permanent?fixed:written).push_back(b);
        return b;
    }
    std::string inspect(const std::vector<B>& buffers) {
        std::string hashes;
        for (B b:buffers) {
            check(b);
            hashes+=digest(data(b),sizeOf(b));
        }
        return digest(hashes.data(),hashes.size());
    }
};
struct Weight {
    B code,scale,bias;
    void init(Arena& mem,Role role,U layer) {
        U nk=role.n*role.k,seed=role.seed+layer*7;
        code=mem.alloc(nk/2,true); scale=mem.alloc(nk/32,true); bias=mem.alloc(nk/32,true);
        for (U g=0;g<nk/64;++g) {
            U h=mix(g+seed*98627);
            data(scale)[g]=bf((129+(h&63))/65536.f);
            data(bias)[g]=bf(-int(128+((h>>6)&63))/8192.f);
        }
        for (U i=0;i<nk/8;++i) data<U>(code)[i]=mix(i+seed*12711111u);
    }
};
struct Node {
    B pre,q,k,v,rq,rk,codes,scales,biases,dk,dv,context,o,residual,post,gate,up,silu,active,down,hidden;
    void init(Arena& a,U chunk){
        pre=a.alloc(2*T); q=a.alloc(2*T); k=a.alloc(2*V); v=a.alloc(2*V);
        rq=a.alloc(2*T); rk=a.alloc(2*V);
        codes=a.alloc(V); scales=a.alloc(V/16); biases=a.alloc(V/16);
        dk=a.alloc(2*V*(chunk+1)); dv=a.alloc(2*V*(chunk+1));
        context=a.alloc(2*T); o=a.alloc(2*T); residual=a.alloc(2*T); post=a.alloc(2*T);
        gate=a.alloc(2*F); up=a.alloc(2*F); silu=a.alloc(2*F); active=a.alloc(2*F);
        down=a.alloc(2*T); hidden=a.alloc(2*T);
    }
    void validate() const {
        for (B b:{pre,q,k,v,rq,rk,scales,biases,dk,dv,context,o,residual,post,gate,up,silu,active,down,hidden}) {
            U bad=0,normal=0;
            for (U j=0;j<sizeOf(b)/2;++j) {
                H x=data(b)[j]&0x7f80;
                bad|=x==0x7f80;
                normal|=x!=0;
            }
            need(!bad && normal,"nonfinite, unwritten or empty output");
        }
    }
};
struct Model {
    Arena a;
    B omega,seed[2],x[2],witness;
    Weight w[2][7];
    Node n[4];
    std::string fixed;
    explicit Model(id<MTLDevice> d) {
        a.device=d;
        omega=a.alloc(64*4,true);
        for (U i=0;i<64;++i) data<float>(omega)[i]=std::pow(1000000.f,-float(i)/64);
        for (U l=0;l<2;++l) {
            seed[l]=a.alloc(2*T,true); x[l]=a.alloc(2*T);
            inputs(data(seed[l]),T,88+l);
            for (U r=0;r<7;++r) w[l][r].init(a,jobs[r],l);
        }
        for (U i=0;i<4;++i) n[i].init(a,i%2);
        witness=a.alloc(4*F,true);
        fixed=a.inspect(a.fixed);
    }
    void reset(){
        for (B b:a.written) memset(data(b),255,sizeOf(b));
    }
    std::string audit(){
        need(a.inspect(a.fixed)==fixed,"input or compact witness changed");
        for (auto& node:n) node.validate();
        for (U c=0;c<2;++c) same(data(x[c]),data(seed[c]),2*T,"prepared input");
        return a.inspect(a.written);
    }
};
static id<MTLLibrary> library(id<MTLDevice> dev,const char* path) {
    NSString *s=[NSString stringWithUTF8String:path];
    need(s.length,"path");
    NSError *error=nil;
    auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:s] error:&error];
    need(lib && !error,"library");
    return lib;
}
static P compile(id<MTLDevice> d,id<MTLLibrary> lib,NSString* name) {
    auto fn=[lib newFunctionWithName:name];
    need(fn!=nil,"function");
    NSError *e=nil;
    P p=[d newComputePipelineStateWithFunction:fn error:&e];
    need(p && !e && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,"pipeline");
    return p;
}
struct Runner {
    id<MTLDevice> dev;
    id<MTLCommandQueue> projection,attention;
    id<MTLCounterSet> counter;
    P relay,activate,plain,local,rms,add,rotate,append,expand,attend;
    Runner(id<MTLDevice> d,char** argv):dev(d) {
        need([d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],"no stage counters");
        for (id<MTLCounterSet> c in d.counterSets)
            if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) counter=c;
        need(counter!=nil,"no timestamps");
        auto candidate=library(d,argv[1]),act=library(d,argv[2]),base=library(d,argv[3]);
        relay=compile(d,candidate,@"relay_panel"); activate=compile(d,act,@"activate");
        plain=compile(d,base,@"service_plain"); local=compile(d,base,@"service_local");
        rms=compile(d,base,@"rms"); add=compile(d,base,@"add_rows");
        rotate=compile(d,base,@"rotate_head"); append=compile(d,base,@"append_g64");
        expand=compile(d,base,@"expand_g64"); attend=compile(d,base,@"service_attention");
        projection=[d newCommandQueue]; attention=[d newCommandQueue];
        need(projection && attention && projection!=attention,"queue");
    }
};
struct Counters {
    id<MTLCounterSampleBuffer> samples;
    std::vector<U> labels;
    void init(Runner& r,U passes) {
        auto desc=[MTLCounterSampleBufferDescriptor new];
        desc.counterSet=r.counter; desc.storageMode=MTLStorageModeShared; desc.sampleCount=passes*2;
        NSError *err=nil;
        samples=[r.dev newCounterSampleBufferWithDescriptor:desc error:&err];
        need(samples && !err && samples.sampleCount==passes*2,"sample buffer");
    }
    MTLComputePassDescriptor* pass(U label) {
        auto desc=[MTLComputePassDescriptor computePassDescriptor];
        auto a=desc.sampleBufferAttachments[0];
        a.sampleBuffer=samples;
        a.startOfEncoderSampleIndex=labels.size()*2;
        a.endOfEncoderSampleIndex=labels.size()*2+1;
        labels.push_back(label);
        return desc;
    }
    void resolve(Clock (*ticks)[2],Clock lo,Clock hi) {
        need(labels.size()*2==samples.sampleCount,"incomplete samples");
        NSData* bytes=[samples resolveCounterRange:NSMakeRange(0,samples.sampleCount)];
        need(bytes.length==samples.sampleCount*sizeof(MTLCounterResultTimestamp),"unresolved");
        auto p=static_cast<const MTLCounterResultTimestamp*>(bytes.bytes);
        for (U i=0;i<labels.size();++i) {
            auto& row=ticks[labels[i]];
            need(!row[0],"duplicate stage");
            row[0]=p[2*i].timestamp;row[1]=p[2*i+1].timestamp;
            need(lo<=row[0] && row[0]<row[1] && row[1]<=hi && row[1]!=MTLCounterErrorValue,"timestamp");
        }
    }
};
struct Trial {
    Runner& r;
    Model& m;
    const bool mixed;
    Counters proj,att;
    id<MTLEvent> qready[4],context[4];
    C commands[12];
    U count=0;
    Clock times[5]={},ticks[npass][2]={};
    MTLTimestamp cpu[2]={},gpu[2]={};
    Trial(Runner& runner,Model& model,bool relay):r(runner),m(model),mixed(relay) {
        proj.init(r,48); att.init(r,20);
    }
    void op(C cb,U label,P pipeline,U nx,U ny,U threads,std::initializer_list<B> buffers,
            const void* arg=nullptr,size_t bytes=4,const U* length=nullptr) {
        Counters& ctr=(label%per>=4 && label%per<=8)?att:proj;
        auto enc=[cb computeCommandEncoderWithDescriptor:ctr.pass(label)];
        need(enc!=nil,"encoder");
        [enc setComputePipelineState:pipeline];
        U j=0;
        for (B b:buffers) [enc setBuffer:b offset:guard atIndex:j++];
        if (arg) [enc setBytes:arg length:bytes atIndex:j++];
        if (length) [enc setBytes:length length:4 atIndex:j];
        [enc dispatchThreadgroups:MTLSizeMake(nx,ny,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
        [enc endEncoding];
    }
    void project(C cb,U node,U role,U step,B x,B y){
        auto& w=m.w[node/2][role];
        auto job=jobs[role];
        U shape[]={M,job.n,job.k,0};
        if (mixed) op(cb,node*per+step,r.relay,job.n/32,M/64,128,
                      {x,w.code,w.scale,w.bias,y,m.witness},shape,16);
        else op(cb,node*per+step,role?r.local:r.plain,job.n/64,M/64,128,
                {x,w.code,w.scale,w.bias,y},shape,16);
    }
    C open(bool attention=false) {
        need(count<12,"command count");
        auto queue=attention && mixed ? r.attention : r.projection;
        C cb=[queue commandBuffer];
        need(cb!=nil,"command");
        commands[count++]=cb;
        return cb;
    }
    void query(U j) {
        C cb=open();
        auto& z=m.n[j];
        op(cb,j*per,r.rms,M,1,32,{j<2?m.x[j]:m.n[j-2].hidden,z.pre});
        project(cb,j,0,1,z.pre,z.q);
        project(cb,j,1,2,z.pre,z.k);
        project(cb,j,2,3,z.pre,z.v);
        [cb encodeSignalEvent:qready[j] value:1];
    }
    void history(U j) {
        C cb=open(true);
        [cb encodeWaitForEvent:qready[j] value:1];
        U b=j*per,start=(j%2)*M,len=M+start;
        auto& z=m.n[j];
        auto& previous=m.n[j&~1u];
        op(cb,b+4,r.rotate,40,M,32,{z.q,z.rq,m.omega},&start);
        op(cb,b+5,r.rotate,8,M,32,{z.k,z.rk,m.omega},&start);
        op(cb,b+6,r.append,V/64,2,32,{z.rk,z.v,z.codes,z.scales,z.biases});
        op(cb,b+7,r.expand,len*1024/128,2,128,
           {z.rk,z.v,previous.codes,previous.scales,previous.biases,z.dk,z.dv},&start);
        int64_t strides[]={T,128,D,1};
        op(cb,b+8,r.attend,M/64,40,128,{z.rq,z.dk,z.dv,z.context},strides,sizeof(strides),&len);
        [cb encodeSignalEvent:context[j] value:1];
    }
    void post(U j) {
        C cb=open();
        [cb encodeWaitForEvent:context[j] value:1];
        auto& z=m.n[j];
        U b=j*per;
        project(cb,j,3,9,z.context,z.o);
        op(cb,b+10,r.add,T/128,1,128,{j<2?m.x[j]:m.n[j-2].hidden,z.o,z.residual});
        op(cb,b+11,r.rms,M,1,32,{z.residual,z.post});
        project(cb,j,4,12,z.post,z.gate);
        project(cb,j,5,13,z.post,z.up);
        op(cb,b+14,r.activate,F/128,1,128,{z.gate,z.up,z.silu,z.active});
        project(cb,j,6,15,z.active,z.down);
        op(cb,b+16,r.add,T/128,1,128,{z.residual,z.down,z.hidden});
    }
    void run() {
        times[0]=now();
        for (U i=0;i<2;++i) memcpy(data(m.x[i]),data(m.seed[i]),T*2);
        for (U j=0;j<4;++j) {
            qready[j]=[r.dev newEvent]; context[j]=[r.dev newEvent];
            need(qready[j] && context[j],"events");
        }
        [r.dev sampleTimestamps:&cpu[0] gpuTimestamp:&gpu[0]];
        times[1]=now();
        if (mixed) {
            query(0);history(0);query(1);history(1);
            post(0);query(2);history(2);post(1);query(3);history(3);
            post(2);post(3);
        } else {
            for (U j:{0,2,1,3}) {query(j);history(j);post(j);}
        }
        need(count==12,"incomplete graph");
        for (C cmd:commands) [cmd commit];
        times[2]=now();
        [commands[11] waitUntilCompleted];
        times[3]=now();
        for (C cmd:commands) {
            [cmd waitUntilCompleted];
            need(cmd.status==MTLCommandBufferStatusCompleted && !cmd.error,"command failed");
        }
        [r.dev sampleTimestamps:&cpu[1] gpuTimestamp:&gpu[1]];
        times[4]=now();
        for (U i=1;i<5;++i) need(times[i]>times[i-1],"CPU order");
        need(cpu[0] && gpu[0] && cpu[1]>cpu[0] && gpu[1]>gpu[0],"GPU clock");
        proj.resolve(ticks,gpu[0],gpu[1]); att.resolve(ticks,gpu[0],gpu[1]);
        for (auto& row:ticks) need(row[0]>0,"missing counter");
    }
    void report(U index,const std::string& outputs){
        fprintf(stderr,"{\"index\":%u,\"path\":\"%s\",\"fixed\":\"%s\",\"outputs\":\"%s\","
                "\"wall\":[%llu,%llu,%llu,%llu,%llu],\"cpu\":[%llu,%llu],\"gpu\":[%llu,%llu],\"ticks\":[",
                index,mixed?"relay":"control",m.fixed.c_str(),outputs.c_str(),
                times[0],times[1],times[2],times[3],times[4],Clock(cpu[0]),Clock(cpu[1]),Clock(gpu[0]),Clock(gpu[1]));
        for (U i=0;i<npass;++i) fprintf(stderr,"%s[%llu,%llu]",i?",":"",ticks[i][0],ticks[i][1]);
        need(fputs("]}\n",stderr)>=0 && !fflush(stderr) && !ferror(stderr),"trace");
    }
};

static int run(char** argv) {
    need(putchar('R')!=EOF && !fflush(stdout) && getchar()=='G',"startup");
    auto d=MTLCreateSystemDefaultDevice();
    need(d && [d.name isEqualToString:@"Apple M5 Pro"] &&
         NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"device");
    Runner runner(d,argv);
    Model m(d);
    Clock elapsed[4]={};
    std::string reference;
    for (U i=0;i<4;++i) @autoreleasepool {
        m.reset();
        Trial t(runner,m,i==1 || i==2);
        t.run();
        auto actual=m.audit();
        t.report(i,actual);
        if (!i) reference=actual;
        need(reference==actual,"divergence");
        elapsed[i]=t.times[4]-t.times[0];
    }
    need(printf("{\"ok\":true,\"buffers\":%zu,\"fixed\":\"%s\",\"outputs\":\"%s\","
                "\"elapsed_ns\":[%llu,%llu,%llu,%llu]}\n",m.a.bytes,m.fixed.c_str(),reference.c_str(),
                elapsed[0],elapsed[1],elapsed[2],elapsed[3])>0 &&
         !fflush(stdout) && getchar()=='E',"finish");
    return 0;
}
int main(int argc,char** argv) {
    @autoreleasepool {
        if (argc!=5 || strcmp(argv[4],"--barrier")) return 1;
        try {return run(argv);}
        catch (const std::exception& e) {fprintf(stderr,"%s\n",e.what());return 2;}
    }
}
