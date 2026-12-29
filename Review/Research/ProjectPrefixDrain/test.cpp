#include "Backend.hpp"
#include "PrefixDrain.h"
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
std::atomic<unsigned> checks{0},maps{0},unmaps{0};
#define CHECK(x) do { ++checks; if (!(x)) { std::cerr<<"failed at "<<__LINE__<<'\n'; std::abort(); } } while(false)
bool failMap=false,failUnmap=false;
void *original=nullptr;
size_t extent=0;
}
extern "C" void *record_map(void *p,size_t size,int prot,int flags,int fd,off_t pos) {
    CHECK(p==nullptr && prot==(PROT_READ|PROT_WRITE) && flags==(MAP_ANON|MAP_PRIVATE));
    CHECK(fd==-1 && !pos && !original);
    ++maps;
    if (failMap) { errno=ENOMEM; return MAP_FAILED; }
    original=::mmap(p,size,prot,flags,fd,pos);
    CHECK(original!=MAP_FAILED);
    extent=size;
    return original;
}
extern "C" int record_unmap(void *p,size_t size) {
    CHECK(p==original && extent==size);
    ++unmaps;
    if (failUnmap) { errno=EINVAL; return -1; }
    const int result=::munmap(p,size);
    CHECK(!result);
    original=nullptr;
    return result;
}

// Only metadata validation and mapping functions are linked. No decoder.
struct OscModel {};
extern "C" OscConfig osc_config(const OscModel *) {
    return {5120,17408,40,40,8,151936,131072,0,0,false,4};
}
void oscilla::setProjectError(const std::exception&) {}
bool oscilla::projectDecode(OscModel *,const ProjectKV&,const uint32_t *,size_t,
    const OscBuffer *,size_t,uint32_t,uint32_t,uint32_t,OscEmit,void*) { std::abort(); }

namespace {
OscModel metadata;
constexpr uint32_t id=1;
constexpr size_t row=TEST_ROW;
using Observer=std::unique_ptr<OscPrefixWatch,decltype(&osc_prefix_unwatch)>;
struct Case {
    OscPrefixKey key{7,8,9,10,11,size_t(getpagesize())/32*row};
    Observer watch{osc_prefix_watch(key),osc_prefix_unwatch};
    OscPrefixRecord r{};
    OscProjectPrefix *p=nullptr;
    void create(bool load=true) {
        CHECK(watch && osc_prefix_take(watch.get(),key,&r)==OSC_PREFIX_PENDING);
        p=osc_prefix_create_observed(&metadata,"public",&id,1,1,watch.get(),key);
        CHECK(p && osc_project_bytes(p)==key.bytes && extent==key.bytes);
        CHECK(osc_prefix_inspect(watch.get(),key,&r)==OSC_PREFIX_PENDING);
        CHECK(r.started && r.mapped && !r.detached && !r.unmapAttempts && r.bytes==extent);
        CHECK(!osc_prefix_create_observed(&metadata,"public",&id,1,1,watch.get(),key));
        if (load) {
            std::vector<unsigned char> layer(row/40,0x33);
            for (uint32_t i=0;i<40;++i)
                CHECK(osc_project_import(p,"public",0,i,layer.data(),layer.size()));
        }
    }
    void destroy() { osc_project_destroy(p); p=nullptr; }
    int take() { return osc_prefix_take(watch.get(),key,&r); }
    ~Case() { if (p) std::abort(); }
};

void lifecycle() {
    Case a;
    auto wrong=a.key; ++wrong.scope;
    CHECK(!osc_project_create(&metadata,"public",&id,1,1));
    CHECK(!osc_prefix_create_observed(&metadata,"public",&id,1,1,a.watch.get(),wrong));
    CHECK(osc_prefix_inspect(a.watch.get(),a.key,&a.r)==OSC_PREFIX_PENDING && !a.r.started);
    CHECK(osc_prefix_inspect(a.watch.get(),wrong,&a.r)==OSC_PREFIX_INVALID);
    a.create();
    auto v=osc_project_plane(a.p,"public",1);
    CHECK(v.data && !osc_prefix_borrow_mlx(a.p,"elsewhere",1,v.data));
    CHECK(!osc_prefix_borrow_mlx(a.p,"public",2,v.data));
    auto *array=osc_prefix_borrow_mlx(a.p,"public",1,v.data);
    CHECK(array);
    osc_prefix_wrapped(array,true);
    bool refused=false;
    try { (void)osc::drain::metal(a.p,1,v.data,v.bytes); }
    catch (const std::exception&) { refused=true; }
    CHECK(refused && osc_project_seal(a.p,"public"));
    auto held=osc::drain::metal(a.p,1,v.data,v.bytes);
    osc_prefix_wrapped(held.get(),true);
    auto block=held;
    held.reset();
    const auto start=unmaps.load();
    a.destroy();
    CHECK(a.take()==OSC_PREFIX_PENDING && a.r.detached && a.r.mlx.live==1 && a.r.metal.live==1);
    CHECK(*static_cast<const unsigned char *>(v.data)==0x33);
    osc_prefix_return_mlx(array);
    osc_prefix_dispose(array);
    CHECK(a.take()==OSC_PREFIX_PENDING && !a.r.mlx.live && a.r.metal.live && unmaps==start);
    osc::drain::returned(block.get(),v.data,v.bytes);
    CHECK(a.take()==OSC_PREFIX_PENDING && a.r.metal.callbacks==1 && unmaps==start);
    block.reset();
    CHECK(a.take()==OSC_PREFIX_RELEASED && a.r.unmapAttempts==1 && a.r.unmapped && a.r.taken);
    CHECK(unmaps==start+1 && !original && !a.r.metal.live);
    CHECK(a.take()==OSC_PREFIX_ALREADY && unmaps==start+1);
    CHECK(!osc_prefix_create_observed(&metadata,"public",&id,1,1,a.watch.get(),a.key));
}

void rollback() {
    Case a; a.create(false); // abandoned before first completed chunk
    CHECK(!osc_prefix_borrow_mlx(a.p,"public",0,original));
    a.destroy();
    CHECK(a.take()==OSC_PREFIX_RELEASED && !a.r.metal.opened && !a.r.mlx.opened);
    Case b; b.create();
    auto view=osc_project_plane(b.p,"public",0);
    auto *raw=osc_prefix_borrow_mlx(b.p,"public",0,view.data);
    CHECK(raw);
    osc_prefix_return_mlx(raw); // finalizer can precede the constructor result
    osc_prefix_wrapped(raw,true);
    osc_prefix_dispose(raw);
    CHECK(b.take()==OSC_PREFIX_PENDING && b.r.mlx.callbacks==1);
    b.destroy(); // unsealed candidate
    CHECK(b.take()==OSC_PREFIX_RELEASED);
}

void errors() {
    auto before=maps.load(),prior=unmaps.load();
    Case a;
    a.watch.reset();
    ++a.key.bytes;
    a.watch.reset(osc_prefix_watch(a.key));
    CHECK(!osc_prefix_create_observed(&metadata,"public",&id,1,1,a.watch.get(),a.key));
    CHECK(a.take()==OSC_PREFIX_FAILED && a.r.createFailed && !a.r.mapped && maps==before);
    Case b;
    failMap=true;
    CHECK(!osc_prefix_create_observed(&metadata,"public",&id,1,1,b.watch.get(),b.key));
    failMap=false;
    CHECK(b.take()==OSC_PREFIX_FAILED && b.r.mapError==ENOMEM && unmaps==prior);
    Case c; c.create(false);
    failUnmap=true;
    c.destroy();
    failUnmap=false;
    CHECK(c.take()==OSC_PREFIX_FAILED && !c.r.unmapped && c.r.unmapError==EINVAL);
    CHECK(c.take()==OSC_PREFIX_FAILED && c.r.unmapAttempts==1 && unmaps==prior+1);
    CHECK(::munmap(original,extent)==0); // test-only disposal of deliberately failed mapping
    original=nullptr;
}

void wrappers() {
    Case a; a.create();
    auto v=osc_project_plane(a.p,"public",0);
    auto *ml=osc_prefix_borrow_mlx(a.p,"public",0,v.data);
    CHECK(ml);
    osc_prefix_wrapped(ml,false);
    osc_prefix_dispose(ml);
    CHECK(osc_project_seal(a.p,"public"));
    auto mp=osc::drain::metal(a.p,0,v.data,v.bytes);
    osc_prefix_wrapped(mp.get(),false);
    a.destroy();
    CHECK(a.take()==OSC_PREFIX_FAILED && a.r.mlx.failed==1 && a.r.metal.failed==1);
    CHECK(!a.r.unmapAttempts && a.r.metal.live);
    mp.reset();
    CHECK(a.take()==OSC_PREFIX_FAILED && a.r.unmapped && a.r.unmapAttempts==1);
    Case b; b.create();
    CHECK(osc_project_seal(b.p,"public"));
    v=osc_project_plane(b.p,"public",0);
    auto bad=osc::drain::metal(b.p,0,v.data,v.bytes);
    osc_prefix_wrapped(bad.get(),true);
    osc::drain::returned(bad.get(),v.data,v.bytes-1);
    b.destroy();
    bad.reset();
    CHECK(b.take()==OSC_PREFIX_FAILED && b.r.errors && !b.r.unmapAttempts && original);
    CHECK(::munmap(original,extent)==0); // missing callback, no automatic retry
    original=nullptr;
    Case c; c.create();
    v=osc_project_plane(c.p,"public",0);
    auto *dup=osc_prefix_borrow_mlx(c.p,"public",0,v.data);
    CHECK(dup);
    osc_prefix_wrapped(dup,true);
    osc_prefix_return_mlx(dup);
    osc_prefix_return_mlx(dup);
    osc_prefix_dispose(dup);
    c.destroy();
    CHECK(c.take()==OSC_PREFIX_FAILED && c.r.mlx.callbacks==1 && c.r.unmapped);
}

void failedAfterUnwatch(bool reported) {
    // A failed constructor can drop the last block after both the observer
    // and owner are gone. Missing its result must not silently free the map.
    Case a; a.create();
    CHECK(osc_project_seal(a.p,"public"));
    auto v=osc_project_plane(a.p,"public",0);
    auto held=osc::drain::metal(a.p,0,v.data,v.bytes);
    const auto totals=osc_prefix_losses();
    const auto prior=unmaps.load();
    a.watch.reset();
    a.destroy();
    CHECK(unmaps==prior && original);
    if (reported) osc_prefix_wrapped(held.get(),false);
    held.reset();
    auto finish=osc_prefix_losses();
    CHECK(finish.unclaimed==totals.unclaimed+1 && finish.failed==totals.failed+1);
    CHECK(finish.unresolved==totals.unresolved+!reported && unmaps==prior+reported);
    if (!reported) {
        CHECK(::munmap(original,extent)==0);
        original=nullptr;
    }
}

void orphan(bool fail) {
    Case a; a.create();
    CHECK(osc_project_seal(a.p,"public"));
    auto v=osc_project_plane(a.p,"public",239);
    auto h=osc::drain::metal(a.p,239,v.data,v.bytes);
    osc_prefix_wrapped(h.get(),true);
    const auto totals=osc_prefix_losses();
    const auto start=unmaps.load();
    a.watch.reset();
    a.destroy();
    CHECK(unmaps==start);
    failUnmap=fail;
    std::thread worker([v,h=std::move(h)]() mutable {
        CHECK(*static_cast<const unsigned char *>(v.data)==0x33);
        osc::drain::returned(h.get(),v.data,v.bytes);
        h.reset();
    });
    worker.join();
    failUnmap=false;
    CHECK(unmaps==start+1);
    auto finish=osc_prefix_losses();
    CHECK(finish.unclaimed==totals.unclaimed+1 && finish.failed==totals.failed+fail &&
          finish.unresolved==totals.unresolved+fail);
    if (fail) {
        CHECK(::munmap(original,extent)==0);
        original=nullptr;
    }
}

void concurrent() {
    Case a; a.create();
    CHECK(osc_project_seal(a.p,"public"));
    std::vector<std::shared_ptr<OscPrefixBorrow>> handles;
    for (size_t i=0;i<240;++i) {
        auto view=osc_project_plane(a.p,"public",i);
        handles.emplace_back(osc::drain::metal(a.p,i,view.data,view.bytes));
        osc_prefix_wrapped(handles.back().get(),true);
    }
    CHECK(a.take()==OSC_PREFIX_PENDING && a.r.metal.live==240);
    const auto start=unmaps.load();
    a.destroy();
    auto finish=[&](unsigned parity) {
        for (size_t i=parity;i<240;i+=2) {
            // Get the original addresses without touching the dead owner.
            size_t offset=0;
            auto bytes=[](size_t index) {
                auto stride=index%3==0?64:row==48640 && index%6<3?8:4;
                return size_t(getpagesize())/32*8*stride;
            };
            for (size_t j=0;j<i;++j) offset+=bytes(j);
            osc::drain::returned(handles[i].get(),static_cast<unsigned char *>(original)+offset,bytes(i));
            handles[i].reset();
        }
    };
    std::thread t(finish,0);
    finish(1);
    t.join();
    CHECK(unmaps==start+1 && a.take()==OSC_PREFIX_RELEASED && a.r.metal.callbacks==240);
    CHECK(!a.r.metal.live && a.r.unmapAttempts==1);
}
} // namespace

int main() {
    lifecycle();
    rollback();
    errors();
    wrappers();
    failedAfterUnwatch(true);
    failedAfterUnwatch(false);
    orphan(false);
    orphan(true);
    concurrent();
    CHECK(!original && maps==unmaps+3);
    std::cout<<"row="<<row<<" checked="<<checks<<" mappings="<<maps<<" attempts="<<unmaps<<'\n';
}
