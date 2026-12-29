"""Build a source-only child of the fixed independent-sender host."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"ProjectPathCheck/veto.py"
if PRIOR.resolve()!=PRIOR or sha256(PRIOR.read_bytes()).hexdigest()!="1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848":
    raise ValueError("different parent replay")
V = runpy.run_path(str(PRIOR))
check, read, encode, digest = (V[k] for k in ("check","read","encode","digest"))
REVISION = "56630cc93be24618996fee4819be20b2f85f1706"
BASE = "217e258329104c4e404da04743b370c4190747b4b9348eb97ccdfdc47eb398a1"
SOURCE = "76c652b6d892c0351f0d5b176b12aa58f4295df7897a8d15d2099c458b33136a"
CORE, HOST = "Sources/OscillaEngine/","Research/ProjectSession/"
BUILD = "scripts/project/build.sh"


def inventory(root):
    root = Path(root).resolve(strict=True)
    files = {BUILD:read(root,BUILD)}
    for folder in (CORE,HOST,"Apps/BaselineBench/Sources/OscillaSessionKit"):
        for p in (root/folder).rglob("*"):
            check(not p.is_symlink(),"linked source")
            if p.is_file() and p.suffix in {".swift",".h",".hpp",".cpp",".mm",".metal"}:
                key=str(p.relative_to(root))
                files[key]=read(root,key)
    return files


def tree(files):
    return digest(encode({k:digest(v) for k,v in files.items()}))


def render(root):
    files=inventory(root)
    check(tree(files)==BASE,"expected the corrected independent sender")
    def patch(name,old,new):
        raw=files[name].decode()
        check(raw.count(old)==1,"different source anchor in "+name)
        files[name]=raw.replace(old,new).encode()

    patch(BUILD,"umask 077",'''umask 077
[[ "$#" == 3 && "$2" == bindings && "$3" == veto ]] || exit 64''')
    files[CORE+"PublicBindings.hpp"]=read(HERE,"PublicBindings.hpp")
    patch(HOST+"WarmRing.h","    uint32_t capacity, recheck,",'''    uint32_t suspend_public, saved_planes, restored_planes;
    uint64_t release_start_ns, release_end_ns, rebind_start_ns, rebind_end_ns;
    uint32_t capacity, recheck,''')

    # Revalidation is a private synchronous closure. The original checked
    # prefix, host bridge, prompt, plane descriptors and lane are borrowed
    # until dynamicDecode returns. The public API remains unchanged.
    backend=CORE+"Backend.hpp"
    patch(backend,'#include "BeforeCommit.hpp"','''#include "BeforeCommit.hpp"
#include "PublicBindings.hpp"
#include <functional>''')
    patch(backend,'bool (*)(void *, uint32_t, uint32_t, bool));',
          'bool (*)(void *, uint32_t, uint32_t, bool), const std::function<bool()>&);')
    patch(backend,'virtual void begin(', 'virtual size_t begin(')
    patch(backend,'const ProjectKV *project) = 0;', '''const ProjectKV *project, const bindings::Key *restore = nullptr,
                       bindings::Ticket ticket = {}) = 0;
    virtual bindings::Ticket park(const bindings::Key&) = 0;''')
    prefix=CORE+"ProjectPrefix.cpp"
    patch(prefix,'''    return dynamicDecode(model, project, prompt, count, suffix, kvCount, capacity, first, limit,
                         emit, context, pending, after);''',
          '''    std::array<OscBuffer, layers*planes> bound;
    std::copy_n(suffix,kvCount,bound.begin());
    bool completed = false;
    return checked([&] {
      completed = dynamicDecode(model, project, prompt, count, suffix, kvCount, capacity, first, limit,
                         emit, context, pending, after, [&] {
        if (!p || p->owner != model || p->capacity != project.capacity ||
            p->views.data() != project.planes || p->complete() != reused ||
            !reused || shareable != reused || p->tokens.size() < reused ||
            p->base != p->views[0].data || p->bytes != p->capacity * layers * layerBytes ||
            p->match(scope,prompt,count,shareable,width) != reused) return false;
        for (size_t i = 0; i < kvCount; ++i)
            if (suffix[i].data != bound[i].data || suffix[i].bytes != bound[i].bytes ||
                p->overlaps(suffix[i].data,suffix[i].bytes)) return false;
        return true;
      });
    }) && completed;''')
    engine=CORE+"Engine.cpp"
    patch(engine,'bool (*after)(void *, uint32_t, uint32_t, bool)) {',
          'bool (*after)(void *, uint32_t, uint32_t, bool), const std::function<bool()>& validate) {')
    patch(engine,'''        auto begin = [&](uint32_t anchor) { gpu.begin(kv, capacity, anchor, true, &prefix); };''',
          '''        auto current = [&] {
            require(m->gpu.get() == &gpu && m->projectPrepared && m->projectDecoding &&
                    m->dynamicSession && m->prefix.empty() && context == input->receiver &&
                    validate(), "Changed public owner or source");
            return bindings::Key{&gpu,m,context,&prefix,prefix.planes,
                                 uint32_t(count),prefix.length,prefix.capacity};
        };
        auto begin = [&](uint32_t anchor, bindings::Ticket held) {
            if (!held) return gpu.begin(kv,capacity,anchor,true,&prefix);
            const auto key = current();
            return gpu.begin(kv,capacity,anchor,true,&prefix,&key,std::move(held));
        };
        auto pause = [&] { return gpu.park(current()); };''')
    patch(engine,'                            , *input\n','                            , *input, pause\n')
    dynamic=CORE+"DynamicDecode.hpp"
    patch(dynamic,'#include "BeforeCommit.hpp"','#include "BeforeCommit.hpp"\n#include "PublicBindings.hpp"')
    patch(dynamic,'class Pending, class AfterDrain>','class Pending, class AfterDrain, class Pause>')
    patch(dynamic,'OscDynamicContext& trace\n','OscDynamicContext& trace, Pause pause\n')
    patch(dynamic,'    startAttempts(trace, limit);',
          '    startAttempts(trace, limit);\n    bindings::Window window(trace);')
    patch(dynamic,'            begin(anchor);','            window.begin(initial,anchor,begin);')
    patch(dynamic,'        } catch (...) {','''            if (initial && requested > 1 && !stopped && emitted < limit && trace.recheck)
                window.release(requested,emitted,limit,queued,pause);
        } catch (...) {''')
    patch(dynamic,'        gpu.finish();\n    };','''        gpu.finish();
        if (initial && trace.release_start_ns) window.drained();
    };''')
    metal=CORE+"Metal/MetalBackend.mm"
    patch(metal,'''    void begin(const OscBuffer *kv, uint32_t capacity, uint32_t first, bool packed,
               const ProjectKV *project) override {
        require(c.yarn_factor''', '''    bool ringIdle() const {
        for (auto& cb : commands) if (cb) return false;
        return true;
    }
    static OscProjectView backing(Buffer b) { return {b.contents,size_t(b.length)}; }
    bindings::Ticket park(const bindings::Key& key) override {
        require(key.backend == static_cast<Backend*>(this) && packedCache && c.layers == 40 &&
                key.rows == defaults.prefix && key.pitch == defaults.pitch &&
                cache.size() == bindings::planesPerPrefix, "Cannot suspend current decode");
        return bindings::Public<Buffer>::detach(key,projectCache,ringIdle(),backing);
    }
    size_t begin(const OscBuffer *kv, uint32_t capacity, uint32_t first, bool packed,
               const ProjectKV *project, const bindings::Key *restore, bindings::Ticket ticket) override {
        require(cache.empty() && projectCache.empty() && !defaults.prefix && !defaults.pitch &&
                ringIdle() && bool(restore) == bool(ticket), "Old bindings in a new segment");
        if (restore) {
            require(restore->backend == static_cast<Backend*>(this) && packed && c.layers == 40 &&
                    project && project->planes == restore->planes && project->length == restore->rows &&
                    project->capacity == restore->pitch, "Unexpected binding destination");
            bindings::Public<Buffer>::attach(std::move(ticket),*restore,projectCache,ringIdle(),backing);
        }
        require(c.yarn_factor''')
    patch(metal,"*(uint32_t *)tokens.contents = first;",
          "*(uint32_t *)tokens.contents = first;\n        return restore ? projectCache.size() : 0;")
    patch(metal,'''            for (uint32_t i = 0; i < 6*c.layers; ++i) {
                const auto& plane = project->planes[i];''',
          '''            if (!restore) for (uint32_t i = 0; i < 6*c.layers; ++i) {
                const auto& plane = project->planes[i];''')

    # The only modified trace is the private precommit side channel. The
    # existing sender, notifications, admission, claims and ACK stay intact.
    v=HOST+"VetoControl.swift"
    patch(v,"case old, recheck","case rebuild, park")
    patch(v,'env["OS_PROJECT_VETO"]','env["OS_PROJECT_BINDINGS"]')
    patch(v,"    private let capacity = 256","    private var binding: Evidence?\n    private let capacity = 256")
    patch(v,"ptr.pointee.recheck = arm == .recheck && ptr.pointee.depth == 1 ? 1 : 0",
          '''ptr.pointee.recheck = ptr.pointee.depth == 1 ? 1 : 0
        ptr.pointee.suspend_public = arm == .park && ptr.pointee.depth == 1 ? 1 : 0''')
    patch(v,'        attempted = c.attempted','''        if c.release_start_ns > 0 {
            binding = ["release_start_ns": c.release_start_ns, "release_end_ns": c.release_end_ns,
                       "rebind_start_ns": c.rebind_start_ns, "rebind_end_ns": c.rebind_end_ns,
                       "saved_planes": c.saved_planes, "restored_planes": c.restored_planes]
        } else if c.release_end_ns != 0 || c.rebind_start_ns != 0 || c.rebind_end_ns != 0 ||
                  c.saved_planes != 0 || c.restored_planes != 0 { return }
        attempted = c.attempted''')
    patch(v,'return ["attempted": attempted,','return ["binding": binding ?? [:], "attempted": attempted,')
    patch(HOST+"WarmControl.swift",'Data("PROJECT_VETO ".utf8)','Data("PROJECT_BINDINGS ".utf8)')
    return files


def stage(root,out=None,verify=False):
    files=render(root)
    check(tree(files)==SOURCE,"changed staged sources")
    if out is None:
        check(not verify,"missing slot")
        return SOURCE
    target=Path(out).absolute()
    check(target.resolve()==target,"linked target")
    if not verify:
        target.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,data in files.items():
            path=target/name
            path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
            path.chmod(0o700 if name==BUILD else 0o600)
    check(inventory(target)==files,"different native stage")
    return SOURCE


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    print(stage(args.base,args.out,args.check))
