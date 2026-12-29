"""Render the pinned reader and host bridge in memory. No compile, model or device access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
R = HERE.parent
DRAIN = R/"ProjectPrefixDrain"
REGISTRY = R/"ProjectPrefixRegistry"
LIVE = R/"ProjectLiveAdmission"
PARENTS = {"g64":"3f498626afb6fa3332327092d9d900542ff1fd56340171eeadbe51a3ffcfb7ea",
           "k32":"94caff5994b36153ba511c718125daf83fb02fe07887c61f626cbb192eff99ec"}
PINS = {
    DRAIN/"stage.py":"19ff5893b990c3af69679dce84b154ce47acf84a6a94af46662eece6f7d65725",
    DRAIN/"PrefixDrain.h":"9902c6112099504da1428a5c5aee13294e0c33a28ce353dd31bf0eadb19ec534",
    DRAIN/"PrefixDrain.cpp":"62116bb3d0523f1a3af6cef9d6b1417de1ede3f7cd759f9ecb4254114f7887e7",
    REGISTRY/"PrefixRegistry.h":"834a1396ec18be0d43fb6baf493a9034a8e81fc4a7841a2a13b96cb26d7beb8c",
    REGISTRY/"PrefixRegistry.cpp":"8f5e11a60e2473908738a371a64d09bdeb895891da92c3616d34fcdba0b4984f",
    LIVE/"LiveAdmission.h":"90eac3917900450a66592ebbf504d75a0e6027f23c952cd7d9427ae140a0ef2b",
    LIVE/"LiveAdmission.cpp":"12cbac975799499df666e1e208ddff21f310554f4000a7bf51051fdb53033e8d",
    R/"ProjectWidthAdmission/WidthAdmission.h":"d348fda377b072c9b154295fbf2b8aae86480fa3035a06d9a09a40e70cb19a77",
    R/"ProjectWidthAdmission/WidthAdmission.cpp":"a32991dbc921234963bc3ae5222248927287a9899743113c06a22dd14f9552ec",
    R/"ProjectWidthAdmission/check.py":"0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db",
}


def read(path,pin=None):
    if path!=path.resolve() or not path.is_file():
        raise ValueError("noncanonical input")
    data=path.read_bytes()
    if pin and sha256(data).hexdigest()!=pin:
        raise ValueError("changed "+path.name)
    return data


for path,pin in PINS.items():
    read(path,pin)
D=runpy.run_path(str(DRAIN/"stage.py"))
W=runpy.run_path(str(R/"ProjectWidthAdmission/check.py"))
PINS.update({path:pin for path,pin in W["PIN"].items() if path.parent in (W["BASE"],W["METRICS"])})
need, once, core = D["need"], D["once"], D["CORE"]


def reader(raw):
    marker = "\n#else\nimport CryptoKit\n"
    need(raw.count(marker.encode())==1,"reader fallback")
    a,tail=raw.decode().split(marker)
    a=once(a,"    private let liveGate: OpaquePointer",
           "    private let prefixBridge: OpaquePointer\n    private let liveGate: OpaquePointer")
    a=once(a,"guard let trusted = authorization as? any ProjectAdmissionAuthority",
           "guard let trusted = authorization as? any ProjectBridgeAuthority")
    a=once(a,"        let gate = try trusted.bindLiveAdmission(owner: scope)",'''        let bridge = try trusted.bindPrefixBridge(owner: scope)
        let gate = try trusted.bindLiveAdmission(owner: scope)
        guard osc_prefix_bridge_gate(bridge) == gate else { throw ProjectAccessError.mismatched }
        self.prefixBridge = bridge''')
    a=once(a,"            osc_live_revoke(liveGate)\n            authorization?.revoke()",
           "            _ = osc_prefix_bridge_stop(prefixBridge, liveGate)\n            osc_live_revoke(liveGate)\n            authorization?.revoke()")
    a=once(a,"        let verdict = prompt.withUnsafeBufferPointer {",'''        if paused == 0 && !osc_prefix_bridge_clear(prefixBridge, liveGate) {
            throw ProjectAccessError.deferForMemory
        }
        let verdict = prompt.withUnsafeBufferPointer {''')
    a=once(a,"        var held = liveHeld(mapping: project)",'''        guard osc_prefix_bridge_clear(prefixBridge, liveGate) else {
            throw ProjectAccessError.deferForMemory
        }
        var held = liveHeld(mapping: project)''')
    a=once(a,'''         observed: (ProjectPrefixWitness, OscPrefixKey)? = nil) throws {
        guard let (watch, key) = observed else { throw ProjectAccessError.mismatched }
        guard let p = withExtendedLifetime(watch, {
            osc_prefix_create_observed(owner.value, scope, ids, ids.count, UInt32(width), watch.raw, key)
        }) else { throw EngineError() }''','''         observed: (OpaquePointer, OpaquePointer, OscLiveTicket)? = nil) throws {
        guard let (bridge, gate, ticket) = observed,
              let p = osc_prefix_bridge_create(bridge, gate, ticket, owner.value, scope, ids,
                                               ids.count, UInt32(width))
        else { throw ProjectAccessError.mismatched }''')
    old='''            guard let authority = authorization as? any ProjectPrefixAuthority else {
                throw ProjectAccessError.mismatched
            }
            let key = OscPrefixKey(reader: ticket.reader, generation: ticket.generation, scope: ticket.scope,
                                  serial: ticket.serial, prefix: ticket.prefix, bytes: charge.1.candidate_bytes)
            let watch = try authority.observePrefix(key)
'''
    a=once(a,old,"")
    a=once(a,"width: spec.width, observed: (watch, key))",
           "width: spec.width, observed: (prefixBridge, liveGate, ticket))")
    begin,end="// One record per pre-authorized issue.", "private final class ProjectPlaneBorrow"
    need(a.count(begin)==1 and a.count(end)==1,"missing lifetime block")
    a=a[:a.index(begin)]+read(HERE/"Reader.swift.in").decode()+"\n"+a[a.index(end):]
    need("osc_prefix_take(" not in a and "osc_prefix_watch(" not in a,"separate observer")
    header='''#if OS_PROJECT_PREFIX_BRIDGE
#if !OS_PROJECT_PREFIX_DRAIN || !OS_PROJECT_LIVE_ADMISSION
#error("Prefix bridge requires both lifetime and admission guards")
#endif
'''
    return (header+a+marker+tail+"\n#else\n").encode()+raw+b"#endif\n"


def sources(combined,layout):
    files=D["sources"](combined,layout)
    need(D["pin"](files)==PARENTS[layout],"unexpected parent inventory")
    path=next(k for k in files if k.endswith("/ProjectReader.swift"))
    files[path]=reader(files[path])
    for source,pin in PINS.items():
        if source.suffix not in (".cpp",".h"):
            continue
        name=core+("include/" if source.suffix==".h" else "")+source.name
        data=read(source,pin)
        need(name not in files or files[name]==data,"conflicting native source")
        files[name]=data
    for name in ("PrefixBridge.h","PrefixBridge.cpp"):
        files[core+("include/" if name.endswith(".h") else "")+name]=read(HERE/name)
    return files


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path,required=True)
    p.add_argument("--layout",choices=list(PARENTS),required=True)
    a=p.parse_args()
    print(D["pin"](sources(a.combined.resolve(strict=True),a.layout)))
