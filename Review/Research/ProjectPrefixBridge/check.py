"""Compile a C11 interface probe and a one-page C++17 CPU host fixture."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE/"stage.py"))
R,D,W,read,once,need = (S[k] for k in ("R","D","W","read","once","need"))


def fixture():
    # Keep the pinned LiveAdmission test ledger, fake proof data, original
    # double-observation/debit and proposal methods. Bind it to the new ABI.
    t=read(S["LIVE"]/"test.cpp","33bf106e66ca4a8283d0df17c75b6dc1e1a96b5fbcc8c65bab68f585bc24dcb9").decode()
    t=t.split("    void seed(bool maxChat=false)")[0]+"};\n}\n"
    t=once(t,"Owner final : Authority","Owner final : OscPrefixBridge")
    t=once(t,"    explicit Owner(uint64_t row=K,uint64_t kv=limit,uint64_t total=12ULL<<30) {",
           """    static Snapshot initial(uint64_t row,uint64_t kv,uint64_t total,uint64_t scope) {
        Snapshot s{};""")
    t=once(t,"s.current={1,2,3,4,5,6,7,8,","s.current={1,2,3,4,5,scope,7,8,")
    t=once(t,"s.nowNs=now;","s.nowNs=50;")
    t=once(t,"        prompt[0]=1337;",'''        return s;
    }
    bool proofRequired=false, cancelAfterPermit=false;
    unsigned certified=0;
    explicit Owner(uint64_t row,uint64_t kv,uint64_t total,uint64_t scope)
        :OscPrefixBridge(initial(row,kv,total,scope)),s(initial(row,kv,total,scope)) {
        prompt[0]=1337;''')
    t=once(t,"    Ack settle(const Identity& i,const Settlement& r) noexcept override {",'''    bool snapshot(Snapshot& out) noexcept override {
        out=s;
        return !inactive;
    }
    const char *scopeName() const { return s.current.scope==6 ? "one" : "two"; }
    bool permitsMapping(const Claim& c,const OscModel *m,const char *scope,const uint32_t *ids,
                        size_t n,uint32_t width) noexcept override {
        if (cancelAfterPermit) inactive=true;
        return c.grant.approved.publicRevision==revision && n==hit && width==2044 &&
               m==&metadata && std::strcmp(scope,scopeName())==0 &&
               std::equal(ids,ids+n,prompt.begin());
    }
    Ack reconcile(const Identity& i,const Settlement& r,const Observation& proof) noexcept override {
        OscBridgeReport x{};
        CHECK(!gate()->settle());
        CHECK(!osc_prefix_bridge_progress(this,gate(),&held,nullptr,&x));
        CHECK(!osc_prefix_bridge_stop(this,gate()));
        CHECK(!proofRequired || proof.retiredPrefix);
        if (proof.retiredPrefix) {
            CHECK(proof.state==osc::research::prefix::State::Retired);
            CHECK(proof.retiredPrefix==30720ULL*s.layout.bytesPerRow);
            CHECK(proof.pendingKV+proof.retiredPrefix==r.pendingBytes);
            if (!stuck && !overrideAck.serial) ++certified;
        }''')
    t=once(t,"    OscLiveGate gate;","    OscLiveGate& gate;")
    t=once(t,"uint64_t ceiling=12ULL<<30)\n        :owner(width,kv,ceiling),gate(owner,owner.s)",
           "uint64_t ceiling=12ULL<<30,uint64_t scope=6)\n"
           "        :owner(width,kv,ceiling,scope),gate(*osc_prefix_bridge_gate(&owner))")
    return t


def test(engine):
    for path,h in S["PINS"].items():
        read(path,h)
    read(S["REGISTRY"]/"SmallUnmap.h","4231f52efcd8a8cc974725cc24d63c369ae224da9d2e49c797df776fb0e4f905")
    read(engine/"include/OscillaProjectBudget.h",W["API"])
    raw=read(engine/"ProjectBudget.cpp",W["STOCK"])
    drain,live,registry=S["DRAIN"],S["LIVE"],S["REGISTRY"]
    width,base,metrics=R/"ProjectWidthAdmission",W["BASE"],W["METRICS"]
    with TemporaryDirectory(dir=HERE,prefix=".cpu-") as temp:
        d=Path(temp)
        def run(*cmd,**opts):
            subprocess.run(cmd,check=True,cwd=d,timeout=45,
                           env=dict(os.environ,TMPDIR=temp,CLANG_MODULE_CACHE_PATH=temp+"/cache"),**opts)
        (d/"GateFixture.inc").write_text(fixture())
        (d/"K32.cpp").write_bytes(W["budget"](raw))
        include=["-I"+str(p) for p in (engine/"include",base,metrics,width,live,registry,drain,HERE,d)]
        flags=["-Wall","-Wextra","-Werror","-pedantic",*include]
        run("cc","-std=c11",*flags,"-x","c","-fsyntax-only","-",input=b'#include "PrefixBridge.h"\n')
        cc=["c++","-std=c++17","-pthread",*flags]
        run(*cc,"-Dosc_project_budget=osc_project_budget_k32","-c","K32.cpp","-o","K32.o")
        run(*cc,"-include",registry/"SmallUnmap.h","-c",drain/"PrefixDrain.cpp","-o","drain.o")
        run(*cc,"K32.o","drain.o",engine/"ProjectBudget.cpp",base/"MemoryEnvelope.cpp",
            metrics/"AdmissionMetrics.cpp",width/"WidthAdmission.cpp",live/"LiveAdmission.cpp",
            registry/"PrefixRegistry.cpp",HERE/"PrefixBridge.cpp",HERE/"test.cpp","-o","fixture")
        run(d/"fixture")


def source_test(combined):
    for layout in S["PARENTS"]:
        files=S["sources"](combined,layout)
        old=D["sources"](combined,layout)
        key=next(k for k in files if k.endswith("/ProjectReader.swift"))
        need(all(k==key or files[k]==v for k,v in old.items()),"changed native parent")
        reader=files[key]
        need(reader.endswith(b"\n#else\n"+old[key]+b"#endif\n"),"lost disabled path")
        body=reader[:-len(old[key])-7]
        need(body.count(b"osc_prefix_bridge_create(")==1 and body.count(b"osc_prefix_bridge_clear(")==2
             and b"osc_prefix_take(" not in body and b"osc_prefix_watch(" not in body,"observer mismatch")
        for start,end in [(b"p.liveID = ticket.prefix",b"published = true"),
                          (b"guard let hold = osc_prefix_borrow_mlx",b"guard wrapped"),
                          (b"let authority = try releaseAuthority",b"try liveDetach(11)")]:
            def region(data):
                need(data.count(start)==1,"unexpected source")
                return data.split(start)[1].split(end)[0]
            need(region(body)==region(old[key]),"generation or authorization changed")
        need(body.index(b"if paused == 0 && !osc_prefix_bridge_clear")<body.index(b"osc_live_begin(")<
             body.index(b"observed: (prefixBridge, liveGate, ticket)")<body.index(b"osc_live_publish("),
             "unsafe placement")
        print(layout,D["pin"](files),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path,default=R.parent/"Sources/OscillaEngine")
    p.add_argument("--combined",type=Path,help="also verify optional pinned reader overlay in memory")
    args=p.parse_args()
    if args.combined:
        source_test(args.combined.resolve(strict=True))
    test(args.engine.resolve(strict=True))
