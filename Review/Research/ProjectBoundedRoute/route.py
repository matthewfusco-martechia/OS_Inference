"""Read-only charge observer. No subprocess, owner, grant or inference entry point."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import stat
from types import FunctionType


ROOT = Path(__file__).resolve().parents[2]
ENGINE = "Sources/OscillaEngine/"
ADAPTER = "Research/ProjectAdaptiveLaunch/launch.py"
FOOTPRINT = "Research/ProjectLaunchFootprint/study.py"
AC = "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440"
PINS = {
    ADAPTER:"d640bb43ffccbe69e3dd19fd9c1a5aa7610e919ebd8fbe015186c19d758ad61c",
    FOOTPRINT:"60bc7c0cb8c04547aa8cfeffe58c0143c19317d05be9417374b32d7aabec1066",
    ENGINE+"Engine.cpp":"855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    ENGINE+"Checkpoint.mm":"3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    ENGINE+"Metal/MetalBackend.mm":"ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
}
PAGE, ROW, STOP = 16384, 46080, 12 << 30
CHAT = 2560*ROW
SHARDS = ("model-00001-of-00002.safetensors","model-00002-of-00002.safetensors")
SHAPE = dict(hidden_size=5120,intermediate_size=17408,num_hidden_layers=40,
             num_attention_heads=40,num_key_value_heads=8,vocab_size=151936,head_dim=128)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def pin(name):
    p = ROOT/name
    require(p.resolve() == p and sha256(p.read_bytes()).hexdigest()==PINS[name], "source drift")
    return p


def payload():
    """Payload of one load and one setYarn in the REVIEWED native source only."""
    pin(ENGINE+"Engine.cpp")
    pin(ENGINE+"Checkpoint.mm")
    source = pin(ENGINE+"Metal/MetalBackend.mm").read_text()
    require("static constexpr unsigned ring = 3;" in source and
            source.count("newBufferWithLength:") == 1, "native buffer sources")
    terms = {"d":5120,"mid":17408,"qd":40*128,"kd":8*128,"c.heads":40,
             "ring":3,"c.vocab":151936,"sizeof(float)":4}
    charges = {}
    for key, expr in re.findall(r"(\w+) = allocate\(([^;]+)\);",source):
        require(key not in charges, "repeat allocation")
        size = 1
        for field in expr.replace(" ","").split("*"):
            size *= int(field) if field.isdigit() else terms[field]
        charges[key] = size
    require(len(charges) == 25 and source.count("allocate(")==26, "native buffer coverage")
    return charges


def mapping(sizes):
    require(len(sizes)==2 and all(type(x) is int and 10<=x<=8589869056 for x in sizes),
            "shard sizes")
    return tuple((n+PAGE-1)//PAGE*PAGE for n in sizes)


def _bind(fn, **changes):
    # Original bytecode, private globals. No writes into the parent modules.
    return FunctionType(fn.__code__,dict(fn.__globals__,**changes),fn.__name__,
                        fn.__defaults__,fn.__closure__)


def _json(fh, stamp, expected):
    # Recheck only the two small metadata records, on the descriptor that
    # supplied the authenticated bytes. No second checkpoint-shard read.
    require(stamp[2] <= 2**21, "metadata size")
    data = os.pread(fh.fileno(),stamp[2],0)
    require(len(data)==stamp[2] and sha256(data).hexdigest()==expected, "metadata changed")
    def pairs(items):
        require(len(dict(items))==len(items),"duplicate metadata")
        return dict(items)
    return json.loads(data, object_pairs_hook=pairs)


def _identity(s):
    # Include stable ownership, file type, link count and both change clocks.
    # Reading the file itself may change atime. Never publish this tuple.
    return (s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid,s.st_nlink,
            s.st_size,s.st_mtime_ns,s.st_ctime_ns,getattr(s,"st_gen",None),
            getattr(s,"st_birthtime_ns",None),getattr(s,"st_flags",None))


def _directory(path):
    s = path.lstat()
    require(stat.S_ISDIR(s.st_mode), "linked or non-directory ancestor")
    return path,s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid


def _chain(path, allow_link):
    """Either an ordinary file or one relative leaf to a canonical regular file."""
    require(path.parent.resolve(strict=True)==path.parent,"noncanonical parent")
    dirs = [_directory(path.parent)]
    leaf = path.lstat()
    target,terminal = None,path
    if stat.S_ISLNK(leaf.st_mode):
        require(allow_link,"link outside approved leaves")
        target = os.readlink(path)
        parts = Path(target).parts
        require(parts and not os.path.isabs(target) and parts[-1]!="..","relative target required")
        base = path.parent
        # A target can point into a sibling tree. Inspect every component,
        # including directories that would disappear under normpath("a/..").
        for part in parts[:-1]:
            base = base.parent if part==".." else base/part
            dirs.append(_directory(base))
        terminal = base/parts[-1]
    st = terminal.lstat()
    require(stat.S_ISREG(st.st_mode) and terminal.resolve(strict=True)==terminal
            and _identity(path.stat())==_identity(st)
            and _identity(path.lstat())==_identity(leaf), "unsupported or changed chain")
    return path,tuple(dirs),target,_identity(leaf),terminal,_identity(st)


def _hold_link(path, lifetime):
    # Holding the link itself prevents inode recycling on a same-target swap.
    if hasattr(os,"O_SYMLINK"):
        flags = os.O_SYMLINK | os.O_RDONLY | os.O_NONBLOCK
    elif hasattr(os,"O_PATH") and hasattr(os,"O_NOFOLLOW"):
        flags = os.O_PATH | os.O_NOFOLLOW
    else:
        raise ValueError("no link-descriptor support")
    fd = os.open(path,flags|os.O_CLOEXEC)
    lifetime.callback(os.close,fd)
    require(stat.S_ISLNK(os.fstat(fd).st_mode) and not os.get_inheritable(fd),
            "link pin refused")
    return fd


def _check_files(files, expected):
    order = ["probe",*expected["order"]]
    require(list(files)==order and tuple(order[-2:])==SHARDS, "file order")
    def metadata(name):
        _,fh,initial = files[name]
        return _json(fh,initial,expected["inputs_sha256"][name])
    cfg = metadata("config.json")
    q = cfg["quantization"]
    require(cfg["model_type"]=="qwen3" and all(type(cfg[k]) is int and cfg[k]==v
            for k,v in SHAPE.items()) and q["bits"]==4 and q["group_size"]==64
            and q.get("mode","affine")=="affine" and cfg["rope_scaling"]["factor"]==4
            and cfg["rope_scaling"]["rope_type"]=="yarn", "reader geometry")
    index = metadata("model.safetensors.index.json")["weight_map"]
    require(type(index) is dict and set(index.values())==set(SHARDS), "shard set")
    return tuple(files[name][2][2] for name in SHARDS)


class _Lease:
    """Borrow the real inspector's open descriptors until all its checks pass."""
    def __init__(self, lease, checkpoint, lifetime):
        self.lease, self.checkpoint, self.lifetime = lease,checkpoint,lifetime
        self.held, self.chains, self.links = {},{},{}

    def _namespace(self, paths):
        # Snapshot before the original scanner opens any input. Repeat before
        # postflight, then again with every authenticated descriptor open.
        initial = not self.chains
        seen = set()
        for name,path in paths.items():
            chain = _chain(path,name not in ("probe","config.json"))
            if initial:
                self.chains[name] = chain
                if chain[2] is not None:
                    self.links[name] = _hold_link(path,self.lifetime)
            require(self.chains[name]==chain,"changed link or terminal identity")
            if name in self.links:
                require(_identity(os.fstat(self.links[name]))==chain[3],"link substitution")
            require(chain[-1][:2] not in seen,"aliased terminal inode")
            seen.add(chain[-1][:2])

    def recheck(self, files=None):
        current = self.held if files is None else files
        require(list(current)==["probe",*self.checkpoint["order"]],"missing retained files")
        self._namespace({name:v[0] for name,v in current.items()})
        for name,(_,fh,initial) in current.items():
            require(not fh.closed,"closed terminal")
            st = os.fstat(fh.fileno())
            require(initial==self.lease["stamp"](st) and _identity(st)==self.chains[name][-1],
                    "stale descriptor")

    def inspect(self, model, binary):
        expected, lease = self.checkpoint,self.lease
        require(lease["ORDER"]==expected["order"] and lease["INPUTS"]==expected["inputs_sha256"],
                "changed registration")
        names = ["probe",*lease["ORDER"]]
        paths = {name:(binary if name=="probe" else model/name).absolute() for name in names}
        self._namespace(paths)
        files = {}
        # Capture exactly the existing ExitStack.enter_context calls, in the
        # pinned inspect() order, without wrapping the reader or its hash loop.
        class Capture(ExitStack):
            def enter_context(stack, manager):
                fh = super().enter_context(manager)
                name = names[len(files)]
                st = os.fstat(fh.fileno())
                require(_identity(st)==self.chains[name][-1],"descriptor opened on different file")
                files[name] = (paths[name],fh,lease["stamp"](st))
                return fh

        def registered(probe):
            receipt = lease["registration"](probe)
            require(receipt==expected,"checkpoint or reference binary")
            self.recheck(files)
            sizes = _check_files(files,expected)
            mapping(sizes)
            if not self.held:
                for name in names:
                    path,fh,initial = files[name]
                    fd = os.dup(fh.fileno())  # non-inheritable, same open file description
                    try:
                        copy = os.fdopen(fd,"rb")
                    except BaseException:
                        os.close(fd)
                        raise
                    self.held[name] = (path,self.lifetime.enter_context(copy),initial)
            self.recheck()
            return receipt

        parent = _bind(lease["inspect"],ExitStack=Capture,registration=registered)
        return parent(model,binary)


def _charge(job, veto, sizes):
    t = job["ticket"]
    n, kv = t["n"], t["allocated"]
    require(n in (8192,32704) and t["width"]==(2048 if n==8192 else 2044)
            and t["page"]==PAGE and t["plan"]==AC and t["out"]==64 and t["reused"]==0
            and (t["cache_bits"],t["cache_group"])==(4,64)
            and kv==(9728 if n==8192 else 33792)*ROW, "wrong request")
    spans = mapping(sizes)
    core = sum(spans)+kv
    floor = max(core,veto)
    ticket = sha256(json.dumps(t,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return dict(schema=1,slot=t["slot"],arm=job["arm"],n=n,checkpoint=t["checkpoint"],ticket=ticket,
                binary=job["spec"]["binary"],plan=AC,shard_bytes=list(sizes),
                mapped_bytes=list(spans),cli_kv_bytes=kv,protected_chat_bytes=CHAT,
                required_kv_bytes=kv+CHAT,logical_mapping_and_kv_bytes=core,
                archived_process_veto_bytes=veto,minimum_process_allowance_bytes=floor,
                minimum_host_allowance_bytes=floor+CHAT,
                process_cutoff_exclusive_bytes=STOP,
                status="TooSmall" if floor>=STOP else "NotBounded",
                child_mapping_attested=False,whole_process_bound_bytes=None,
                route_scratch_bound_bytes=None,dispatch_allowed=False)


class NotBounded(RuntimeError):
    """The full host callback must never return to a spawn-capable driver."""


class _Observer:
    def __init__(self, data, job):
        self._plan, self._job = data["plan"],job
        require(job["ticket"]["checkpoint"]==self._plan["checkpoint"]["checkpoint_sha256"],
                "wrong checkpoint")
        self._life = ExitStack()
        c = data["c"]
        self._lease = _Lease(c["lease"],self._plan["checkpoint"],self._life)
        self._host = _bind(c["host"],lease=dict(c["lease"],inspect=self._lease.inspect))
        arm,n = job["arm"],job["ticket"]["n"]
        self._veto = data["profiles"][n]["peakBytes" if arm=="current" else "originalPeakBytes"]
        for entry in data["entries"].values():
            row = entry["row"]
            if row["binary_sha256"] == job["spec"]["binary"] and row["cache_allocated_bytes"] == job["ticket"]["allocated"]:
                self._veto = max(self._veto,row["peak_rss_bytes"])
        self._phase = "new"

    def __enter__(self):
        require(self._phase=="new","observer reused")
        self._phase = "open"
        return self

    def __exit__(self,*_):
        self._phase = "closed"
        self._life.close()

    def _scan(self, phase, next_phase):
        require(self._phase==phase,"unexpected scan")
        self._phase = "failed"
        try:
            require(os.sysconf("SC_PAGE_SIZE")==PAGE,"host page")
            self._host(self._plan,True)
            self._lease.recheck()
            sizes = tuple(self._lease.held[k][2][2] for k in SHARDS)
            result = _charge(self._job,self._veto,sizes)
            self._phase = next_phase
            return result
        except BaseException:
            self._life.close()
            raise

    def preflight(self):
        return self._scan("open","held")

    def postflight(self):
        return self._scan("held","verified")

    def host(self, spec, full):
        """Drop-in fence for the future combined host. Current code stops here."""
        require(full is True and spec==self._plan,"full AC identity required")
        raise NotBounded(self.preflight())


def _setup():
    payload()
    launch = runpy.run_path(str(pin(ADAPTER)))
    data = launch["setup"]()
    require(all(p["plan"]==AC for p in data["profiles"].values()),"unexpected parent")
    return data,launch["prepare"]


def observer(index):
    """Future owner API. Validates archived sources only until preflight()."""
    data,prepare = _setup()
    return _Observer(data,prepare(data,index))


def linked(footprint, pin_f, sha_f, timed, pin_t, sha_t):
    """Optional offline job geometry only, after both complete sealed panels."""
    study = runpy.run_path(str(pin(FOOTPRINT)))
    doc = study["link"](footprint,pin_f,sha_f,timed,pin_t,sha_t)
    require(doc["disposition"]=="NotBounded" and not doc["adaptive_authority"] and
            doc["allocation_bound_bytes"] is None and doc["disjoint_scratch_bound_bytes"] is None and
            doc["linked_timed_state"]["matched_jobs"]==8, "missing link")
    sizes = doc["shard_bytes"]
    require(list(mapping(sizes))==study["mapped"](sizes),"mapping geometry")
    data,prepare = _setup()
    require(study["T"]["CHECKPOINT"]==data["plan"]["checkpoint"]["checkpoint_sha256"]
            and study["T"]["S"]["AC"]==AC, "different profile")
    slots = {}
    for i, name in enumerate(data["plan"]["schedule"]):
        if name.startswith("audit-"):
            continue
        instance = _Observer(data,prepare(data,i))
        cost = _charge(instance._job,instance._veto,sizes)
        slots[cost["binary"]+":"+str(cost["n"])] = {k:v for k,v in cost.items()
                                                   if k not in ("slot","ticket")}
    require(len(slots)==4,"route inventory")
    return dict(footprint_sha256=sha_f,timed_sha256=sha_t,
                basis="matching checkpoint file sizes only, unobserved AC-02 mappings",
                routes=list(slots.values()),dispatch_allowed=False)


def offline():
    data,prepare = _setup()
    inventory = {}
    for i, name in enumerate(data["plan"]["schedule"]):
        if not name.startswith("audit-"):
            job = prepare(data,i)
            inventory[i] = [job["spec"]["build"],job["ticket"]["allocated"]]
    native = payload()
    return dict(plan=AC,slot_build_and_kv=inventory,source_only_metal_request_bytes=native,
                source_only_payload_bytes=sum(native.values()),mapped_bytes=None,
                process_bound_bytes=None,dispatch_allowed=False)


if __name__=="__main__":
    print(json.dumps(offline(),sort_keys=True,indent=2))
