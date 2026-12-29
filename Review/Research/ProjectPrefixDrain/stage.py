"""Source-only overlay of actual native project prefix ownership. Writes nothing."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
LIVE=HERE.parent/"ProjectLiveAdmission"
CORE="Sources/OscillaEngine/"
SWITCH="OS_PROJECT_PREFIX_DRAIN"
READER={
    "g64":"66798ccb5fc67dc8fe73f42f01eadaf0dfdb1ca803408f8008efdbdb5cc54c8d",
    "k32":"b02ab0a2b81095480b4d9c8005cdba5c9cd07fcd735f34b9b7fa930b0c9ca99f",
}


def sha(data):
    return sha256(data).hexdigest()


def need(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,pin=None):
    need(path.resolve()==path and path.is_file(),"noncanonical source")
    raw=path.read_bytes()
    need(not pin or sha(raw)==pin,"changed input "+path.name)
    return raw


def once(text,old,new):
    need(text.count(old)==1,"ambiguous source anchor "+str(old[:40]))
    return text.replace(old,new)


def native(prefix,backend):
    c=prefix.decode()
    h=backend.decode()
    h=once(h,"};\nvoid setProjectError",'''#ifdef OS_PROJECT_PREFIX_DRAIN
    const OscProjectPrefix *observed = nullptr;
#endif
};
void setProjectError''')
    c=once(c,'#include "Backend.hpp"','#include "Backend.hpp"\n#include "PrefixDrain.h"\n#include <cerrno>\n#include <utility>')
    c=once(c,"struct OscProjectPrefix {","struct OscProjectPrefix {\n    osc::drain::Owner drain;")
    c=once(c,"size_t count, uint32_t chunk)\n        : owner(model)",
           "size_t count, uint32_t chunk, osc::drain::Owner&& lease)\n        : drain(std::move(lease)), owner(model)")
    c=once(c,"        void *map = mmap(","        drain.plan(bytes);\n        void *map = mmap(")
    c=once(c,'if (map == MAP_FAILED) throw std::runtime_error("Cannot allocate project cache");',
           '''if (map == MAP_FAILED) {
            drain.mapFailed(errno);
            throw std::runtime_error("Cannot allocate project cache");
        }
        drain.mapped(map);''')
    c=once(c,"    ~OscProjectPrefix() { munmap(base, bytes); }","    ~OscProjectPrefix() = default;")
    c=once(c,"    OscProjectPrefix *result = nullptr;",'''    // Under this opt-in build unobserved creation cannot bypass the host.
    return osc_prefix_create_observed(model, scope, ids, count, width, nullptr, {});
}

extern "C" OscProjectPrefix *osc_prefix_create_observed(const OscModel *model, const char *scope,
    const uint32_t *ids, size_t count, uint32_t width, OscPrefixWatch *watch, OscPrefixKey key) {
    OscProjectPrefix *result = nullptr;''')
    c=once(c,"        require(validProfile(model) && scope && *scope && ids",
           "        osc::drain::Owner lease(watch, key);\n        require(validProfile(model) && scope && *scope && ids")
    c=once(c,"new OscProjectPrefix(model, scope, ids, count, width);",
           "new OscProjectPrefix(model, scope, ids, count, width, std::move(lease));")
    entries=1+int("osc_probe_resume_project" in c)
    need(c.count("    const ProjectKV project{")==entries and
         c.count("    return projectDecode(")==entries,"unexpected project call")
    c=c.replace("    const ProjectKV project{","    ProjectKV project{").replace(
        "    return projectDecode(","    project.observed = p;\n    return projectDecode(")
    c+="\n"+read(HERE/"Borrow.cpp.in").decode()
    return ("#ifdef "+SWITCH+"\n"+c+"\n#else\n").encode()+prefix+b"#endif\n",h.encode()


def metal(src):
    code=src.decode()
    code=once(code,'#include "../Backend.hpp"',
              '#include "../Backend.hpp"\n#ifdef OS_PROJECT_PREFIX_DRAIN\n#include "PrefixDrain.h"\n#endif')
    old="                projectCache.push_back(wrap(const_cast<void *>(plane.data), plane.bytes));"
    return once(code,old,"#ifdef "+SWITCH+"\n"+read(HERE/"Metal.mm.in").decode()+
                "#else\n"+old+"\n#endif").encode()


def reader(raw):
    marker="\n#else\nimport CryptoKit\n"
    need(raw.count(marker.encode())==1,"missing original reader")
    active,rest=raw.decode().split(marker)
    active=once(active,"#if OS_PROJECT_LIVE_ADMISSION",'''#if OS_PROJECT_PREFIX_DRAIN && !OS_PROJECT_LIVE_ADMISSION
#error("Prefix drain requires an authorized live ledger")
#endif
#if OS_PROJECT_LIVE_ADMISSION''')
    init='''    init(owner: NativeHandle, scope: String, ids: [UInt32], width: Int) throws {
        guard let p = osc_project_create(owner.value, scope, ids, ids.count, UInt32(width))
        else { throw EngineError() }'''
    enabled='''
    init(owner: NativeHandle, scope: String, ids: [UInt32], width: Int,
         observed: (ProjectPrefixWitness, OscPrefixKey)? = nil) throws {
        guard let (watch, key) = observed else { throw ProjectAccessError.mismatched }
        guard let p = withExtendedLifetime(watch, {
            osc_prefix_create_observed(owner.value, scope, ids, ids.count, UInt32(width), watch.raw, key)
        }) else { throw EngineError() }
'''
    # Swift conditional compilation must not split the initializer's braces.
    # Keep the full original initializer on the disabled path.
    suffix='''        self.owner = owner
        self.scope = scope
        self.ids = ids
        self.width = width
        self.value = p
        self.capacity = Int(osc_project_capacity(p))
    }'''
    original=init+"\n"+suffix
    active=once(active,original,"#if "+SWITCH+enabled+suffix+"\n#else\n"+original+"\n#endif")
    plane='''        let plane = MLXArray(rawPointer: raw, [1, 8, capacity, words], dtype: dtype) { [self] in
            withExtendedLifetime(self) {}
        }'''
    active=once(active,plane,"#if "+SWITCH+'''
        guard let hold = osc_prefix_borrow_mlx(value, scope, index, raw) else {
            throw ProjectAccessError.mismatched
        }
        let borrow = ProjectPlaneBorrow(hold)
        let plane = MLXArray(rawPointer: raw, [1, 8, capacity, words], dtype: dtype) { [self, borrow] in
            withExtendedLifetime(self) { osc_prefix_return_mlx(borrow.raw) }
        }
        let wrapped = plane.ctx.ctx != nil
        osc_prefix_wrapped(borrow.raw, wrapped)
        guard wrapped else { throw EngineError("Missing prefix array") }
#else
'''+plane+"\n#endif")
    make='''            let p = try ProjectMapping(owner: handle, scope: scope, ids: Array(prompt.prefix(spec.authorized)),
                                       width: spec.width)'''
    active=once(active,make,"#if "+SWITCH+'''
            guard let authority = authorization as? any ProjectPrefixAuthority else {
                throw ProjectAccessError.mismatched
            }
            let key = OscPrefixKey(reader: ticket.reader, generation: ticket.generation, scope: ticket.scope,
                                  serial: ticket.serial, prefix: ticket.prefix, bytes: charge.1.candidate_bytes)
            let watch = try authority.observePrefix(key)
            try checkpoint()
            let p = try ProjectMapping(owner: handle, scope: scope, ids: Array(prompt.prefix(spec.authorized)),
                                       width: spec.width, observed: (watch, key))
#else
'''+make+"\n#endif")
    return (active+"\n#if "+SWITCH+"\n"+read(HERE/"Reader.swift.in").decode()+"#endif"+marker+rest).encode()


def sources(combined,layout):
    need(layout in READER,"unsupported layout")
    read(LIVE/"reader.py","319e03f87b2280c4645b59cd9b27c88526466d33debfe418f802ba952f40eade")
    r=runpy.run_path(str(LIVE/"reader.py"))
    body=r["render"](combined,layout)
    need(sha(body)==READER[layout],"live overlay changed")
    original=r["K"]["compose"](combined)[0] if layout=="k32" else r["G"]["inventory"](combined)
    files={k:v for k,v in original.items() if k!="build.sh"}
    key=r["G"]["READER"]
    files[key]=reader(body)
    need(files[key].endswith(b"#else\n"+original[key]+b"#endif\n"),"original reader changed")
    p,h,b=[CORE+k for k in ("ProjectPrefix.cpp","Backend.hpp","Metal/MetalBackend.mm")]
    files[p],files[h]=native(files[p],files[h])
    files[b]=metal(files[b])
    files[CORE+"include/LiveAdmission.h"]=read(LIVE/"LiveAdmission.h",
        "90eac3917900450a66592ebbf504d75a0e6027f23c952cd7d9427ae140a0ef2b")
    files[CORE+"include/PrefixDrain.h"]=read(HERE/"PrefixDrain.h")
    files[CORE+"PrefixDrain.cpp"]=read(HERE/"PrefixDrain.cpp")
    return files


def pin(files):
    index={name:sha(raw) for name,raw in files.items()}
    return sha(json.dumps(index,sort_keys=True,separators=(",",":")).encode()+b"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--layout",choices=list(READER),required=True)
    a=p.parse_args()
    print(pin(sources(a.combined.resolve(strict=True),a.layout)))
