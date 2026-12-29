"""Dry composition of one guarded residual-continuation comparison. No file output."""
from hashlib import sha256
from pathlib import Path
from types import FunctionType
import json
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
Y=ROOT/"Review/Research/ProjectDecodeYield"
BASE="348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
REFERENCE="3e75c8964c1c7027c00c42ff72f0e60aa019ac01c729a935ae999e9ef98eccc8"
HOLDER="c3c1b87da1bab0314253590c5697d7a12c0d1970ee7774d34d003657664f06cd"
OUT="ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db"
H="Research/ProjectSession/"
E="Sources/OscillaEngine/"
K=E+"Metal/MetalBackend.mm"


def require(ok,why):
    if not ok: raise ValueError(why)


def pinned(path,expected):
    require(path.resolve(strict=True)==path and sha256(path.read_bytes()).hexdigest()==expected,
            "unrecognized source")
    return path


pinned(Y.parent/"ProjectPathCheck/veto.py","1d3bc2baab79bc8a58af58a6def43f2ba41c6bced3e07d39dd0e3f9a43889848")
A=runpy.run_path(str(pinned(Y/"stage.py","de429d325c07049db4a68143d2cd24682f96843a9de9afd41590bab0a2648dbb")))
digest=A["digest"]


def reference():
    # Pin all 44 files separately from the historical experiment's old checkout.
    raw=A["inventory"](ROOT)
    require(len(raw)==44 and digest(raw)==BASE,"canonical native drift")
    f=A["generate"]
    generate=FunctionType(f.__code__,dict(f.__globals__,BASE=BASE,inventory=lambda _:raw))
    old=generate(ROOT)
    require(digest(old)==REFERENCE,"changed split recipe")
    return old


def transform(parent):
    require(digest(parent)==REFERENCE,"incompatible native receipt")
    files=dict(parent)
    def replace(name,old,new):
        code=files[name].decode()
        require(code.count(old)==1,"source anchor "+name)
        files[name]=code.replace(old,new).encode()
    replace(A["BUILD"],"umask 077",'''umask 077
[[ "$#" == 3 && "$2" == layer-handoff && "$3" == veto ]] || exit 64''')
    header=H+"WarmRing.h"
    replace(header,"    uint32_t blocks;",'''    uint32_t blocks;
    uint32_t saved_layers, restored_layers, saved_bytes, checked_bytes, private_entry;
    uint64_t carry_ns;''')
    replace(header,"    uint32_t split, capacity,", "    uint32_t retain_cut, split, capacity,")

    h=E+"BeforeCommit.hpp"
    replace(h,'#include "WarmRing.h"', '''#include "WarmRing.h"
#include <cstdint>
#include <cstring>
#include <memory>''')
    part=pinned(HERE/"Continuation.hpp.in",HOLDER).read_text()
    replace(h,"// Stack-only gate.",part+"\n// Stack-only gate.")
    replace(h,"    bool split = false;",'''    bool split = false;
    Continuation *cut = nullptr;
    const void *receiver = nullptr;
    uint32_t seed = 0;''')
    replace(h,"if (trace.split > trace.recheck", "if (trace.retain_cut > trace.split || trace.split > trace.recheck")
    replace(h,"uint32_t delivered) {","uint32_t delivered, Continuation& cut, uint32_t seed) {")
    replace(h,"    gate.split = recheck && trace.split;",'''    gate.split = recheck && trace.split;
    if (trace.retain_cut && (recheck || (!initial && !step))) {
        gate.cut = &cut;
        gate.receiver = trace.receiver;
        gate.seed = seed;
    }''')
    dyn=E+"DynamicDecode.hpp"
    replace(dyn,"         , OscDynamicContext& trace","""         , OscDynamicContext& trace
#ifdef OS_PROJECT_VETO
         , Continuation& cut
#endif""")
    replace(dyn,"queued, i, emitted))", "queued, i, emitted, cut, anchor))")
    replace(dyn,"    if (resume) segment(false);",'''    if (resume) segment(false);
#ifdef OS_PROJECT_VETO
    if (!cut.settled()) throw std::logic_error("Unconsumed layer continuation");
#endif''')

    engine=E+"Engine.cpp"
    replace(engine, "    bool dynamicSession = false;",'''    bool dynamicSession = false;
#ifdef OS_PROJECT_VETO
    dynamic::Continuation *paused = nullptr; // borrowed only inside after()
#endif''')
    replace(engine, "    return generate(m, prompt, count, kv, kvCount, capacity, first, limit, emit, context, &prefix);",'''#ifdef OS_PROJECT_VETO
    if (auto *state=m->paused) {
        if (!state->permit(m->gpu.get(),count,limit,
                m->dynamicSession && !prefix.planes && !prefix.capacity && !prefix.length,
                kv,kvCount,capacity)) {
            error = "Invalid nested decoder";
            return false;
        }
        bool ok=generate(m,prompt,count,kv,kvCount,capacity,first,limit,emit,context,&prefix);
        state->completed(ok);
        return ok;
    }
#endif
    return generate(m, prompt, count, kv, kvCount, capacity, first, limit, emit, context, &prefix);''')
    replace(engine, "        auto begin = [&](uint32_t anchor)",'''#ifdef OS_PROJECT_VETO
        dynamic::Continuation cut;
        require(!m->paused && (!input->retain_cut || (count==32704 && prefix.length==30660 &&
                prefix.capacity==30720 && capacity==2560 && limit==64)), "Wrong continuation scope");
#endif
        auto begin = [&](uint32_t anchor)''')
    replace(engine, "                                return after(context, request, delivered, resume);",'''#ifdef OS_PROJECT_VETO
                                if (cut.waiting()) {
                                    require(!m->projectDecoding && m->dynamicSession && !m->paused,
                                            "Decoder not drained");
                                    cut.open(&gpu,context,request,delivered,resume);
                                    struct Clear {
                                        OscModel *model;
                                        ~Clear() { model->paused=nullptr; }
                                    } clear{m};
                                    m->paused=&cut;
                                    if (!after(context,request,delivered,resume)) return false;
                                    cut.close();
                                    return true;
                                }
#endif
                                return after(context, request, delivered, resume);''')
    replace(engine, "                            , *input",'''                            , *input
#ifdef OS_PROJECT_VETO
                            , cut
#endif''')

    replace(K, "        auto e = embeddings;",'''        unsigned lower=0;
#ifdef OS_PROJECT_VETO
        // Scratch is shared between predictions. No scratch reference or
        // MTLBuffer escapes this native command. Retain only copied words.
        auto readBinding = [&](unsigned j) -> dynamic::Continuation::Span {
            require(packedCache && d==5120 && c.layers==40 && c.kv_heads==8 &&
                    cache.size()==240 && projectCache.size()==240 && p->capacity==2560 &&
                    p->prefix==30660 && p->pitch==30720 && j<=481,
                    "Changed continuation geometry");
            Buffer b = j<240 ? cache[j] : j<480 ? projectCache[j-240] : j==480 ? x : xn;
            require(b && b.storageMode==MTLStorageModeShared, "Non-shared layer scratch");
            return {b.contents,b.length};
        };
        auto quiet = [&](bool justDrained) {
            for (auto& active:commands) require(!active,"Unfinished prediction");
            require(cb && (justDrained ? cb.status==MTLCommandBufferStatusCompleted && !cb.error
                                       : cb.status==MTLCommandBufferStatusNotEnqueued),
                    "Outstanding work");
        };
        auto abandon = [&](unsigned boundary) -> bool {
            if (check && check->cut && check->record.blocks) {
                // The post-command hint still references the command it waited on.
                // A precommit hint refers to a new, wholly unsubmitted command.
                const auto& e = check->record;
                const bool justDrained=boundary==10*e.blocks;
                require(boundary==10*(e.blocks+(justDrained ? 0 : 1)) &&
                        (!justDrained || e.encoded_ns==e.trace[e.blocks-1].completed_ns),
                        "Invalid discarded segment");
                quiet(justDrained);
                require(static_cast<const uint32_t *>(tokens.contents)[s]==check->seed,
                        "Changed abandoned seed");
                check->cut->save(static_cast<Backend*>(this),check->receiver,position,check->seed,
                                check->record,readBinding);
                check->record.carry_ns=check->clock();
            }
            return false;
        };
        if (check && check->cut && check->cut->authorized()) {
            quiet(false);
            require(step==0 && !check->hint && !check->split &&
                    *static_cast<const uint32_t *>(tokens.contents)==check->seed, "Changed seed");
            lower=check->cut->take(static_cast<Backend*>(this),check->receiver,position,check->seed,
                                   check->record,readBinding);
            check->record.carry_ns=check->clock();
        }
#endif
        if (lower==0) {
        auto e = embeddings;''')
    replace(K,'''        for (unsigned i = 0; i < c.layers; ++i) {
            const auto& l = layers[i];''','''        }
        for (unsigned i = lower; i < c.layers; ++i) {
            const auto& l = layers[i];''')
    replace(K,"                    })) return false;","                    })) return abandon(i+1);")
    replace(K,'''            if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))
                return false;''','''            if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))
                return abandon(40);''')

    host=H+"VetoControl.swift"
    replace(host,"case full, quarters","case full, quarters, retained")
    replace(host,'["8192","32704"].contains(args[2])',
            'args[2] == "32704", env["OS_PROJECT_RESUME_LAYER"] == "1"')
    replace(host,"        ptr.pointee.split = arm == .quarters && ptr.pointee.depth == 1 ? 1 : 0",
            '''        ptr.pointee.split = arm != .full && ptr.pointee.depth == 1 ? 1 : 0
        ptr.pointee.retain_cut = arm == .retained && ptr.pointee.split == 1 ? 1 : 0''')
    replace(host,"            return entry",'''            if s.saved_layers != 0 || s.restored_layers != 0 || s.saved_bytes != 0 ||
                s.checked_bytes != 0 || s.private_entry != 0 || s.carry_ns != 0 {
                let carry: Evidence = ["saved_layers": s.saved_layers, "saved_bytes": s.saved_bytes,
                    "restored_layers": s.restored_layers, "checked_bytes": s.checked_bytes,
                    "private_entry": s.private_entry, "carry_ns": s.carry_ns]
                entry["carry"] = carry
            }
            return entry''')
    replace(H+"WarmControl.swift",'Data("PROJECT_YIELD ".utf8)','Data("PROJECT_CONTINUATION ".utf8)')
    return files


def render():
    result=transform(reference())
    require(digest(result)==OUT,"unexpected composition")
    return result


if __name__=="__main__":
    files=render()
    print(json.dumps(dict(base=BASE,control=REFERENCE,holder=HOLDER,rendered=digest(files),
                          count=len(files),launch=False),sort_keys=True))
