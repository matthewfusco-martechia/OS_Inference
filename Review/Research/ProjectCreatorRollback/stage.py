"""In-memory C++ overlay on the reviewed, still disabled PrefixBridge."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"ProjectPrefixBridge"
PINS={
    "PrefixBridge.h":"393aacbcbb8dae5a46132a4dc4264132ede2726c1d32363d48ea39d2506c7d3d",
    "PrefixBridge.cpp":"eed55b59f59f1596789da0042d0b5a323be6cbfed3370d04186c263641c1306d",
    "stage.py":"7de13d5b917753e17c1eb1ec49fd87f314eacf206aa4257078e4c4cfa6cd0b32",
    "typecheck.json":"7e492911dc3c347a770e17bcb9f83c357ee91bcee146cf3a561b2ab91c4ef312",
}
for name,pin in PINS.items():
    src=BASE/name
    if src.resolve()!=src or sha256(src.read_bytes()).hexdigest()!=pin:
        raise ValueError("changed bridge "+name)
B=runpy.run_path(str(BASE/"stage.py"))
read,once,need=B["read"],B["once"],B["need"]
FLAG="OS_PROJECT_CREATOR_ROLLBACK"
INVENTORY=json.loads(read(BASE/"typecheck.json",PINS["typecheck.json"]))["inventories"]


def originals():
    out={k:read(BASE/k,v) for k,v in PINS.items() if k.startswith("PrefixBridge.")}
    for path,pin in B["PINS"].items():
        data=read(path,pin)
        if path.parent==B["REGISTRY"]:
            out[path.name]=data
    need(set(out)=={"PrefixRegistry.cpp","PrefixRegistry.h","PrefixBridge.h","PrefixBridge.cpp"},
         "bridge sources")
    return out


def overlay():
    old=originals()
    new={name:raw.decode() for name,raw in old.items()}
    def change(name,a,b):
        new[name]=once(new[name],a,b)

    change("PrefixRegistry.h","namespace osc::research::prefix {",
           "struct OscPrefixBridge;\n\nnamespace osc::research::prefix {")
    change("PrefixRegistry.h","    // These may race.",'''    // Only the bridge can construct this passkey. The private user-provided
    // constructor also excludes aggregate initialization in C++17.
    class CreatorCancellation final {
        friend struct ::OscPrefixBridge;
        CreatorCancellation() noexcept {}
        CreatorCancellation(const CreatorCancellation&)=delete;
    };
    [[nodiscard]] Window closeCancelled(const SettlementSource::Notice&,CreatorCancellation) noexcept;

    // These may race.''')
    change("PrefixRegistry.cpp","bool Registry::matches(",
           read(HERE/"Close.cpp.in").decode()+"\nbool Registry::matches(")

    change("PrefixBridge.h","    virtual Ack reconcile(const Identity&,const Change&,const Observation&) noexcept=0;",
           '''    virtual Ack reconcile(const Identity&,const Change&,const Observation&) noexcept=0;
    // Obtain current independent evidence from the serial owner. Never infer
    // cancellation from abort, or retention authority from a populated slot.
    struct RetainedChatReceipt {
        uint64_t reader{}, generation{}, scope{}, lease{}, ledger{};
        uint64_t creatorOwner{}, creatorRequest{}, creatorSerial{}, candidate{};
        uint64_t chatOwner{}, chatRequest{}, chatSerial{}, prompt{}, backing{};
        uint64_t active{}, observedNs{};
    };
    virtual RetainedChatReceipt retainedAfterCancellation() noexcept { return {}; }''')
    change("PrefixBridge.h","    bool valid(Snapshot&) noexcept;",
           "    bool valid(Snapshot&) noexcept;\n    bool confirmedCancellation(const Snapshot&,const Change&) noexcept;")
    change("PrefixBridge.cpp","bool OscPrefixBridge::valid(Snapshot& s) noexcept {",
           read(HERE/"Confirm.cpp.in").decode()+"\nbool OscPrefixBridge::valid(Snapshot& s) noexcept {")
    change("PrefixBridge.cpp","    lastNs_=s.nowNs;\n    return true;",'''    lastNs_=s.nowNs;
    if (window_.transition && gate_.pending().child.serial)
        return confirmedCancellation(s,gate_.pending());
    return true;''')
    # The first confirmation happens only on the genuine synchronous retirement
    # notice, after Gate::settle has proved that both calls have returned.
    change("PrefixBridge.cpp","    window_=registry_.close(notice,notice.change.ledger);",
           '''    if (notice.change.child.serial) {
        Snapshot fresh{};
        if (!valid(fresh) || !confirmedCancellation(fresh,notice.change)) { fault_=true; return; }
        window_=registry_.closeCancelled(notice,p::Registry::CreatorCancellation{});
    } else {
        window_=registry_.close(notice,notice.change.ledger);
    }''')
    return {k:("#if defined("+FLAG+") && ("+FLAG+" == 1)\n").encode()+new[k].encode()+
            b"\n#else\n"+raw+b"#endif\n" for k,raw in old.items()}


def sources(combined,layout):
    """Optional original-source rendering. The portable test never requires this checkout."""
    files=B["sources"](combined,layout)
    need(B["D"]["pin"](files)==INVENTORY[layout],"bridge parent mismatch")
    base=originals()
    for name,data in overlay().items():
        key=B["core"]+("include/" if name.endswith(".h") else "")+name
        need(files[key]==base[name],"different native parent")
        files[key]=data
    return files


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--combined",type=Path)
    args=p.parse_args()
    result={"overlay":B["D"]["pin"](overlay()),"live_authority":False}
    if args.combined:
        result["full"]={k:B["D"]["pin"](sources(args.combined.resolve(strict=True),k))
                        for k in INVENTORY}
    print(json.dumps(result,sort_keys=True))
