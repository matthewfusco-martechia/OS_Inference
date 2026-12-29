"""The approved C++ selector and KV planner, called in-process on the CPU."""
from contextlib import contextmanager
import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
R, ENGINE = HERE.parent, HERE.parents[1]/"Sources/OscillaEngine"
ADAPT, METRIC = R/"ProjectAdaptiveDispatch", R/"ProjectAdmissionMetrics"
ENV, DATA = R/"ProjectMemoryEnvelope", R/"ProjectRouteEvidence"
PINS = {
    HERE/"Bridge.cpp": "df53aefcd05c48c5dae3fb7cc52aecac7dc8387275a902caa73dc7f3030ebf52",
    ENGINE/"ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    ENGINE/"include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
    ENV/"MemoryEnvelope.cpp": "4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
    ENV/"MemoryEnvelope.h": "b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
    METRIC/"AdmissionMetrics.cpp": "87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
    METRIC/"AdmissionMetrics.h": "4a60b8472d7235d40b2e95a3f5c155cb9772c1d497b3a38b8cd3b78e6b787f6f",
    ADAPT/"Policy.h": "f3cbdb83e883d8b0d33008d91e828c4ef7d7609c44ee073cdbd4d8b60a787a8e",
    ADAPT/"Policy.cpp": "6ac35d2fb0051d042394a67137eb9a44b98f7e0af00c808ba9ed2ca0d5710bc7",
    DATA/"Evidence.h": "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
}
ACTIONS = "Denied ExistingPolicy Defer Compare".split()
CAUSES = ("Authority UnknownDevice MissingFallback Scope Pressure Model Request Original "
          "Alternative NoEvidence Unconfirmed Ledger Invalid KvLimit TotalLimit SampleLimit "
          "InsufficientBound PairedReplay").split()
KEY = "device reader profile lease generation ledger request route"
FLAGS = "authorized serialized fallback replay thermal pressure loaded forced"
U = c.c_uint64


def require(ok, why):
    if not ok:
        raise ValueError(why)


def layout(text, numbers):
    return [(k,c.c_char_p) for k in text.split()] + [(k,U) for k in numbers.split()]


class Call(c.Structure):
    _fields_ = layout("host power checkpoint tokenizer execution plan prompt",
                      "ram n width out reused page kv reserve ceiling "+FLAGS+" "+KEY)


class Lease(c.Structure):
    _fields_ = layout("build binary config reservedPrompt reservedConfig",
                      "id allocated issued expires zero count "+KEY) + [("costs",(U*3)*5)]


class Seen(c.Structure):
    _fields_ = layout("build binary config prompt predictions marker",
                      "alt kv reuse tokens admitted start first "+KEY)


class Result(c.Structure):
    _fields_ = layout("", "action cause") + [("orig",U*5),("alt",U*5),("matched",U)]


def integer(x, bits=64):
    require(type(x) is int and 0 <= x < (1 << bits), "unsigned integer")
    return x


def wire(kind, record):
    values = dict(record)
    if kind == Lease:
        costs = values.pop("costs")
        require(type(costs) is list and len(costs) <= 5 and "count" not in values, "charges")
        values["count"] = len(costs)
    else:
        costs = []
    out = kind()
    for name,t in kind._fields_:
        if name == "costs":
            continue
        val = values.pop(name)
        if t is c.c_char_p:
            require(type(val) is str and val.isascii() and val.isprintable(), "identity")
            val = val.encode("ascii")
        elif name in FLAGS.split() or name == "alt":
            require(type(val) is bool, "flag")
            val = int(val)
        else:
            val = integer(val,32 if name in ("width","page","out","n","reused","reuse","tokens") else 64)
        setattr(out,name,val)
    require(not values, "extra argument")
    for i,row in enumerate(costs):
        require(type(row) is list and len(row)==3, "charge layout")
        out.costs[i][:] = list(map(integer,row))
    return out


def evaluate(fn, grant, now, seen=None):
    require(set(grant)=={"call","original","current"}, "grant schema")
    call = wire(Call,grant["call"])
    require(call.ceiling < 12 << 30, "12 GiB ceiling")
    bounds = (Lease*2)(*[wire(Lease,grant[k]) for k in ("original","current")])
    record = None if seen is None else wire(Seen,seen)
    out = Result()
    size = sum(c.sizeof(t) for t in (Call,Lease,Lease,Seen,Result))
    require(fn(call,bounds,integer(now),record,out,size), "bridge rejected input")
    def limits(v):
        return dict(zip(("status","extra_kv","kv","total","process"),v))
    return dict(action=ACTIONS[out.action],cause=CAUSES[out.cause],
                original=limits(out.orig),current=limits(out.alt),matched=bool(out.matched))


@contextmanager
def policy():
    # Do this once as setup, before accepting any jobs. Compile only the small
    # CPU policy. No engine, network, packages, device APIs or input tensors.
    for path,pin in PINS.items():
        require(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==pin,
                "changed source "+path.name)
    with TemporaryDirectory(dir=HERE) as work:
        env = dict(os.environ,TMPDIR=work,CLANG_MODULE_CACHE_PATH=work+"/cache")
        binary = Path(work)/"gate.so"
        args = ["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic","-fPIC",
                "-dynamiclib" if sys.platform=="darwin" else "-shared"]
        for d in (ADAPT,METRIC,ENV,DATA,ENGINE/"include"):
            args.extend(["-I",d])
        subprocess.run([*args,*(p for p in PINS if p.suffix==".cpp"),"-o",binary],
                       env=env,check=True)
        fn = c.CDLL(str(binary)).rehearsal
        fn.restype = c.c_bool
        fn.argtypes = (c.POINTER(Call), c.POINTER(Lease), U, c.POINTER(Seen), c.POINTER(Result), U)
        yield lambda grant,now,seen=None: evaluate(fn,grant,now,seen)
