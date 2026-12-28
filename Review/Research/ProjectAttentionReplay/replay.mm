// One disposable capture from the registered synthetic project. This
// standalone host never loads a model or writes a cache or vector.
// @RUNTIME

#include <array>
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr unsigned sessions = 4, layer = 20, partitions = 256;
constexpr size_t rowBytes = KV*(64+4+4)*2;
constexpr char shaderSHA[] = "@SHADER_SHA";
using Bytes = std::vector<uint8_t>;
using Batch = std::array<uint16_t,sessions*Q>;
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
static_assert(sizeof(Batch)==40960 && rowBytes==1152);

struct Handle {
    int value;
    explicit Handle(int descriptor) : value(descriptor) { require(value>=0,"missing private input"); }
    Handle(const Handle&)=delete;
    ~Handle() { close(value); }
};

static void checkDirectory(int root) {
    struct stat s{};
    require(!fstat(root,&s) && S_ISDIR(s.st_mode) && s.st_uid==geteuid() &&
            (s.st_mode&07777)==0700,"capture permissions");
    DIR *dir=fdopendir(dup(root));
    require(dir!=nullptr,"private capture directory");
    unsigned count=0;
    errno=0;
    while (auto *entry=readdir(dir)) {
        if (std::strcmp(entry->d_name,".") && std::strcmp(entry->d_name,"..")) ++count;
    }
    int failure=errno;
    closedir(dir);
    require(!failure && count==14,"unexpected capture inventory");
}

// The caller supplies only the directory. All filenames are internal and
// each digest binds the exact bytes later copied into shared Metal buffers.
static Bytes load(int root,const std::string& leaf,size_t expected,NSMutableDictionary *hashes) {
    Handle file(openat(root,leaf.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK));
    struct stat s{};
    require(!fstat(file.value,&s) && S_ISREG(s.st_mode) && s.st_uid==geteuid() &&
            s.st_nlink==1 && (s.st_mode&07777)==0600 && s.st_size==off_t(expected),
            "wrong input type, permissions or size");
    Bytes bytes(expected);
    size_t done=0;
    while (done<expected) {
        ssize_t n=read(file.value,bytes.data()+done,expected-done);
        if (n<0 && errno==EINTR) continue;
        require(n>0,"truncated input");
        done+=size_t(n);
    }
    uint8_t extra;
    require(read(file.value,&extra,1)==0,"extended input");
    hashes[text(leaf)]=text(sha(bytes.data(),bytes.size()));
    return bytes;
}

static unsigned nonfinite(const uint16_t *ptr,unsigned count) {
    unsigned invalid=0;
    for (unsigned i=0;i<count;++i) invalid+=((ptr[i]&0x7f80u)==0x7f80u);
    return invalid;
}

struct Capture {
    Bytes prefix;
    std::array<Bytes,sessions> tails;
    Batch query{},native{};
    NSMutableDictionary *digests;
    unsigned invalid=0;

    Capture(const char *path,const Trial& t) {
        require(path && path[0]=='/' && t.sessions==sessions,"absolute capture directory required");
        Handle dir(open(path,O_DIRECTORY|O_NOFOLLOW|O_RDONLY|O_CLOEXEC));
        checkDirectory(dir.value);
        digests=[NSMutableDictionary dictionary];
        unsigned rows=t.prompt+1-t.prefix;
        prefix=load(dir.value,"public.bin",rowBytes*t.prefix,digests);
        for (unsigned i=0;i<sessions;++i) {
            require(t.lengths[i]==t.prompt+1,"wrong decode position");
            auto suffix=std::to_string(i)+".bin";
            auto q=load(dir.value,"q"+suffix,Q*2,digests);
            auto out=load(dir.value,"out"+suffix,Q*2,digests);
            std::memcpy(query.data()+i*Q,q.data(),Q*2);
            std::memcpy(native.data()+i*Q,out.data(),Q*2);
            tails[i]=load(dir.value,"tail"+suffix,rowBytes*rows,digests);
        }
        NSDictionary *meta=@{
            @"schema":@1,@"source":@"625f87118665f65e4315b0594b01ecfc8264515f",
            @"manifest":@"87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7",
            @"layer":@(layer),@"prompt":@(t.prompt),@"step":@0,
            @"public_rows":@(t.prefix),@"tail_rows":@(rows),@"blocks":@(partitions),
            @"cases":@[@"baseline",@"agent_a",@"agent_b",@"chat"],@"sha256":[digests copy]
        };
        // Exact compact sorted JSON also rejects duplicate keys, alternative
        // scalar types, missing grants, unknown fields and reordered owners.
        NSData *canonical=[NSJSONSerialization dataWithJSONObject:meta
                            options:NSJSONWritingSortedKeys error:nullptr];
        require(canonical && digests.count==13,"metadata");
        auto raw=load(dir.value,"capture.json",canonical.length,digests);
        require(digests.count==14 && !std::memcmp(raw.data(),canonical.bytes,raw.size()),
                "unregistered synthetic capture");
        invalid=nonfinite(query.data(),query.size())+nonfinite(native.data(),native.size());
        require(!invalid,"nonfinite captured query or result");
    }
};

static void upload(Cache& cache,unsigned owner,const Bytes& bytes,unsigned rows) {
    require(rows>0 && rows<=cache.pitch && bytes.size()==rowBytes*rows,"cache extent");
    size_t offset=0;
    for (unsigned plane=0;plane<6;++plane) {
        size_t length=size_t(rows)*sizes[plane];
        for (unsigned h=0;h<KV;++h) {
            auto *dest=cache.row(plane,owner,h);
            require(offset+length<=bytes.size(),"short cache plane");
            std::memcpy(dest,bytes.data()+offset,length);
            if (plane%3) require(!nonfinite(reinterpret_cast<uint16_t*>(dest),rows*2),
                                 "nonfinite affine scale or bias");
            offset+=length;
        }
    }
    require(offset==bytes.size(),"extra packed rows");
}

static unsigned differences(const Result& r,const Batch& target) {
    require(r.b[3].length==sizeof(Batch),"output extent");
    const auto *result=static_cast<const uint16_t*>(r.b[3].contents);
    unsigned count=0;
    for (unsigned i=0;i<target.size();++i) count+=(result[i]!=target[i]);
    return count;
}

static void replay(Device d,const Pipelines& p,const Trial& t,const Capture& capture) {
    Grant grants[8]{};
    for (unsigned i=0;i<sessions;++i) grants[i]={1,t.prefix,i+1};
    require(t.sessions==sessions && selectRoute(t,grants,p.gpu)==shared &&
            p.gpu=='s' && attentionBlocks(p.gpu,t.prompt+1,5)==partitions,"unsupported route");
    unsigned denials=checkDenials(t,grants,p.gpu);
    require(denials==7,"denial coverage");
    const unsigned rows=t.prompt+1-t.prefix,last=sessions-1;
    Cache prefix(d,t.pitch,1),tails(d,t.capacity,sessions),flat(d,t.prompt+64,1);
    upload(prefix,0,capture.prefix,t.prefix);
    for (unsigned i=0;i<sessions;++i) upload(tails,i,capture.tails[i],rows);
    Buffer q=allocate(d,sizeof(Batch));
    std::memcpy(q.contents,capture.query.data(),sizeof(Batch));
    Result expected(d,sessions,partitions),actual(d,sessions,partitions);
    unsigned oracles=0,checked=0;
    auto stock = [&](unsigned owner) {
        flat.concatenate(prefix,tails,t.prefix,owner,t.lengths[owner]);
        submit(t,p,oracle,owner,q,prefix,flat,expected);
        ++oracles;
    };
    for (unsigned i=0;i<sessions;++i) stock(i);
    expected.finite();
    const auto original=expected.hash();
    const unsigned stockNative=differences(expected,capture.native);
    require(!stockNative,"contiguous stock and captured native BF16 disagree");

    NSMutableArray *timings=[NSMutableArray array];
    auto attempt = [&](unsigned method,bool timed) {
        require(method<=1 && selectRoute(t,grants,p.gpu)==shared,"route changed");
        actual.poison();
        auto times=submit(t,p,method ? grouped : separate,0,q,prefix,tails,actual);
        // Checks partial BF16, sum and maximum FP32, and final BF16 for
        // all sessions. No host validation work enters either clock.
        actual.compare(expected);
        ++checked;
        if (timed) [timings addObject:@[@(method),@(times.gpu),@(times.host)]];
    };

    // Intervene only in the last owner's private V bias. Leave all other
    // oracle bytes unchanged. Restore from authenticated in-memory bytes.
    for (unsigned h=0;h<KV;++h) {
        auto *bias=reinterpret_cast<uint16_t*>(tails.row(5,last,h));
        std::fill_n(bias,rows*2,static_cast<uint16_t>(0x4280)); // BF16 +64
    }
    stock(last);
    expected.finite();
    const auto *out=static_cast<const uint16_t*>(expected.b[3].contents);
    require(!std::memcmp(out,capture.native.data(),last*Q*2) &&
            std::memcmp(out+last*Q,capture.native.data()+last*Q,Q*2),
            "private intervention failed");
    attempt(0,false);
    attempt(1,false);
    upload(tails,last,capture.tails[last],rows);
    stock(last);
    require(expected.hash()==original,"stock restoration failed");

    attempt(0,false);
    Batch independent;
    std::memcpy(independent.data(),actual.b[3].contents,sizeof(Batch));
    unsigned separateNative=differences(actual,capture.native);
    attempt(1,false);
    unsigned groupedNative=differences(actual,capture.native);
    unsigned groupedSeparate=differences(actual,independent);
    require(!(separateNative || groupedNative || groupedSeparate),"warm-up BF16 mismatch");
    for (unsigned m:order) attempt(m,true);
    require(checked==20 && oracles==6 && timings.count==16,"incomplete replay");

    NSDictionary *metrics=@{
        @"schema":@1,@"n":@(t.prompt),@"device":d.name,
        @"ram":@(NSProcessInfo.processInfo.physicalMemory),@"layers":@40,@"layer":@(layer),
        @"position":@(t.prompt),@"sessions":@(sessions),@"tokens":@1,
        @"heads":@40,@"kv_heads":@(KV),@"dim":@128,@"values":@(sessions*Q),
        @"methods":@[@"separate",@"grouped"],
        @"mismatch":@{@"stock_native":@(stockNative),@"separate_native":@(separateNative),
                      @"grouped_native":@(groupedNative),@"grouped_separate":@(groupedSeparate)},
        @"nonfinite_count":@(capture.invalid),@"timings":timings,@"inputs":capture.digests,
        @"source":text(shaderSHA),@"public_rows":@(t.prefix),@"tail_rows":@(rows),
        @"blocks":@(partitions),@"denials":@(denials),@"independent_oracles":@(oracles),
        @"verified_batches":@(checked),@"private_changes":@1,@"fallback_dispatches":@0
    };
    NSData *record=[NSJSONSerialization dataWithJSONObject:metrics options:NSJSONWritingSortedKeys error:nullptr];
    require(record && std::fwrite(record.bytes,1,record.length,stdout)==record.length &&
            std::fputc('\n',stdout)!=EOF && !std::fflush(stdout),"metrics write");
}

static bool held(const char *key) {
    const auto *flag=std::getenv(key);
    return flag && !std::strcmp(flag,"1");
}
} // namespace

int main(int argc,const char *argv[]) {
    @autoreleasepool {
        try {
            require(held("OS_CORE_QUEUE") && held("OS_LOCAL_M5_QUEUE"),"serial M5 queue required");
            require(argc==3,"expected N and synthetic capture directory");
            const Trial *trial=nullptr;
            for (const auto& t:trials)
                if (std::to_string(t.prompt)==argv[1]) trial=&t;
            require(trial,"unsupported prompt");
            Capture capture(argv[2],*trial);
            Device d=MTLCreateSystemDefaultDevice();
            require([d.name isEqualToString:@"Apple M5 Pro"] &&
                    NSProcessInfo.processInfo.physicalMemory==(48ull<<30),"wrong host");
            NSData *bytes=[NSData dataWithContentsOfFile:@"decode.metal"];
            require(bytes && sha(bytes.bytes,bytes.length)==shaderSHA,"wrong grouped shader");
            auto source=[[NSString alloc] initWithData:bytes encoding:NSUTF8StringEncoding];
            require(source!=nil,"invalid Metal source");
            Pipelines pipes(d,source);
            replay(d,pipes,*trial,capture);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr,"attention replay failed (%s)\n",e.what());
            return 1;
        }
    }
}
