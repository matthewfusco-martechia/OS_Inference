"""In-memory, synthetic-only phase locator. No executable or system access."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "b4715df6d6f586c82c9484830b853fbe2883e84957f1974df26287f0a63d0b3f"
APP = "/lab301/trial/program/cancel284"
SEAL = "/lab301/trial/anchor/approved"
CODES = {
    215: "missing application constructor observation",
    216: "nonempty at application constructor",
    217: "nonempty at first Swift main guard",
    218: "nonempty at initial trusted seal context",
    219: "nonempty at subsequent context before Python preinitialization",
    220: "nonempty immediately before Python preinitialization",
    221: "nonempty immediately after successful Python preinitialization",
    222: "nonempty immediately before interpreter initialization",
    223: "nonempty immediately after successful interpreter initialization",
    224: "nonempty at context after runtime and GIL release",
}


def need(ok):
    if not ok:
        raise ValueError("startup299 drift")


def pinned(name, digest):
    path = {"startup293": "classify.py", "fixture287": "adapter.py"}[name]
    p = HERE.parent / "CancellationTrace" / path
    need(p.resolve(strict=True)==p and p.stat().st_nlink==1)
    raw = p.read_bytes()
    need(sha256(raw).hexdigest()==digest)
    ns = {"__file__":str(p)}
    exec(compile(raw,str(p),"exec"),ns)
    return ns


def baseline(executable, seal, environment):
    need(type(environment) is tuple and environment==())
    need(type(executable) is type(seal) is str and executable.endswith(APP))
    need(seal == executable[:-len(APP)] + SEAL)
    stage = pinned("startup293", PIN)
    parent = pinned("fixture287", stage["BASE"])
    # Apply 293's exact predicate edits to the 287 material for this new path only.
    raw = parent["materials"](executable,seal,environment)
    out, codes = stage["derive"](raw)
    need(not codes.keys() & CODES.keys() and codes[24]=="nonempty environment")
    return out, {**codes, **CODES}


HOOK = """static _Atomic int constructor299;
static _Atomic int phase299=218;
static int empty299(int code) {
    char ***slot=_NSGetEnviron();
    char **env=slot ? *slot : NULL;
    if (!env) return !veto293(19);
    return !env[0] || !veto293(code);
}
__attribute__((constructor)) static void observe299(void) {
    (void)empty299(216);
    atomic_store(&constructor299,1);
}
__attribute__((visibility("hidden"))) int32_t orchard299_swift_entry(void);
int32_t orchard299_swift_entry(void) {
    if (!atomic_load(&constructor299)) return !veto293(215);
    return !atomic_load(&first293) && empty299(217);
}
"""


def edits():
    yield "Probe.h", "int32_t orchard293_reason(void);", "int32_t orchard299_swift_entry(void);\nint32_t orchard293_reason(void);"
    yield "Probe.swift", "guard orchard269_start() == 1 else", "guard orchard299_swift_entry() == 1, orchard269_start() == 1 else"
    c = "Bridge.c"
    yield c, "n<=214 ?", "n<=224 ?"
    yield c, "#include <dirent.h>", HOOK+"#include <dirent.h>"
    yield c, "OK293(24,!env[i])", "OK293(atomic_load(&phase299),!env[i])"
    yield c, "return snapshot287(retained287,seal->sha);", """int ok=snapshot287(retained287,seal->sha);
    atomic_store(&phase299,219);
    return ok;"""
    pre = "if (BAD293(9,PyStatus_Exception(Py_PreInitialize(&pre)))) return refused();"
    yield c, pre, "if (!empty299(220)) return refused();\n    "+pre+"\n    if (!empty299(221)) return refused();"
    init = "CHECK269(214,Py_InitializeFromConfig(&c));"
    yield c, init, "if (!empty299(222)) goto fail;\n    "+init+"\n    int post299=empty299(223);"
    ready = "if (!ok || !sealed287(&product) || BAD293(11,!move269(STARTING,READY))) return refused();"
    yield c, ready, """atomic_store(&phase299,224);
    if (!post299 || !ok || !sealed287(&product) || BAD293(11,!move269(STARTING,READY))) return refused();
    atomic_store(&phase299,24);"""


def transform(files, inverse=False):
    out = files.copy()
    for key,old,new in (reversed(list(edits())) if inverse else edits()):
        a,b = (new,old) if inverse else (old,new)
        need(out[key].count(a.encode())==1)
        out[key] = out[key].replace(a.encode(), b.encode())
    return out


def materials(executable,seal,environment=()):
    base,_ = baseline(executable,seal,environment)
    out = transform(base)
    need(transform(out,True)==base)
    return out


def statuses():
    return baseline("/synthetic"+APP,"/synthetic"+SEAL,())[1]


def verify(files,executable,seal,environment=()):
    need(type(files) is dict and all(type(v) is bytes for v in files.values()))
    need(files==materials(executable,seal,environment))
    pins = {k:sha256(v).hexdigest() for k,v in files.items()}
    return dict(sha256=sha256(json.dumps(pins,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                launch=False,authority=False,runtime_verified=False)
