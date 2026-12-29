"""Render the private-history veto over the pinned LiveAdmission. No files written, no builds."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LIVE=ROOT/"ProjectLiveAdmission"
FLAG="OS_PROJECT_RETIRING_HISTORIES"
PINS={
    LIVE/"LiveAdmission.h":"90eac3917900450a66592ebbf504d75a0e6027f23c952cd7d9427ae140a0ef2b",
    LIVE/"LiveAdmission.cpp":"12cbac975799499df666e1e208ddff21f310554f4000a7bf51051fdb53033e8d",
    ROOT/"ProjectWidthAdmission/WidthAdmission.h":"d348fda377b072c9b154295fbf2b8aae86480fa3035a06d9a09a40e70cb19a77",
    ROOT/"ProjectWidthAdmission/WidthAdmission.cpp":"a32991dbc921234963bc3ae5222248927287a9899743113c06a22dd14f9552ec",
    ROOT/"ProjectWidthAdmission/check.py":"0aac1f9aa961491ab6c9468853499c603f65547f4af364f024bedf087ec9a8db",
    HERE/"Retiring.h.in":"161b7c2d0d784304d9e4b08f7c0be659bd086c964275412d52dff3afe97f2049",
    HERE/"Retiring.cpp.in":"fe61a92adb8209b10af3ac4ebe0b9d363554edb3f7d32becb8c8961054ae1c17",
}


def digest(data):
    return sha256(data).hexdigest()


def check(value,reason):
    if not value:
        raise ValueError(reason)


def frozen(path):
    check(path.resolve()==path and path.is_file(),"invalid input")
    data=path.read_bytes()
    check(digest(data)==PINS[path],"source drift "+path.name)
    return data.decode()


def planners(engine):
    # Reuse the exact K32 source transformation and both native budget pins.
    helper=ROOT/"ProjectWidthAdmission/check.py"
    frozen(helper)
    w=runpy.run_path(str(helper))
    folder=Path(engine).resolve(strict=True)
    native=w["pinned"](folder/"ProjectBudget.cpp",w["STOCK"])
    w["pinned"](folder/"include/OscillaProjectBudget.h",w["API"])
    return dict(g64=digest(native),k32=digest(w["budget"](native)),header=w["API"])


def render():
    sources={k:frozen(k) for k in PINS}
    def splice(text,anchor,block):
        check(text.count(anchor)==1,"ambiguous hook")
        return text.replace(anchor,block+anchor)
    h=sources[LIVE/"LiveAdmission.h"]
    h=splice(h,"struct Evidence {",sources[HERE/"Retiring.h.in"]+"\n")
    h=splice(h,"};\nstruct Claim {", "    PrivateDebt retiring{};\n")
    h=splice(h,"    virtual Ack settle(",'''    // Caller is the actual gate on the serialized owner lane. Return
    // false only for unavailable evidence. Latch a failed return in batch.
    virtual bool privateReturns(const PrivateExit&, ReturnBatch&) noexcept = 0;
''')
    h=splice(h,"    Authority& host_;","    RetirementProgress retirement_{};\n    uint64_t blockedLedger_{};\n")
    cpp=sources[LIVE/"LiveAdmission.cpp"]
    cpp=splice(cpp,"namespace osc::research::live {",
               'extern "C" bool osc_project_budget_k32(const OscProjectBudgetInput*, OscProjectBudget*);\n\n')
    cpp=splice(cpp,"Gate::Gate(Authority&",sources[HERE/"Retiring.cpp.in"]+"\n")
    cpp=splice(cpp,"    const auto a=host_.settle(",'''    if (retirement_.serial && retirement_.serial!=transition_.serial) {
        failed_=true;
        return false;
    }
    if (transition_.pendingBytes) {
        PrivateExit key{};
        if (!privateExit(bound_,transition_,key)) {
            failed_=true;
            return false;
        }
        ReturnBatch batch{};
        if (!host_.privateReturns(key,batch)) {
            if (batch.failed || batch.count || batch.reports) failed_=true;
            return false;
        }
        const auto state=inspectReturns(retirement_,key,batch);
        if (state==Returns::Corrupt) failed_=true;
        if (state!=Returns::Ready) return false;
    }
''')
    stale="a.ledger<=std::max(transition_.ledger,lastLedger_)) return false;"
    check(cpp.count(stale)==1,"missing settlement check")
    cpp=cpp.replace(stale,'''a.ledger<=std::max(transition_.ledger,lastLedger_)) {
        // The empty refusal certifies that nothing was paid. Partial or
        // stale replies can never be retried as if payment were known.
        if (a.reader || a.generation || a.serial || a.ledger || a.pendingBytes) failed_=true;
        return false;
    }
    retirement_={};''')
    cpp=splice(cpp,"        if (result.status!=Status::WithinBounds",'''        // Both observe passes, before the only conditional debit. No host
        // method between the check and acquire invalidates native borrows.
        const auto pressure=retiringProjection(s,c.job,result,e.retiring);
        if (pressure.status==Veto::Invalid || e.retiring.detachedBytes ||
            s.ledger<=blockedLedger_) {
            // Neither a later zero on this same ledger nor a child veto
            // can let an overcommitted parent publish after the interruption.
            blockedLedger_=std::max(blockedLedger_,s.ledger);
            if (depth_) invalid_|=1u;
            return pressure.status==Veto::Invalid ? OSC_LIVE_DENY : OSC_LIVE_DEFER;
        }
        if (pressure.status!=Veto::NoExtraVeto) return OSC_LIVE_DEFER;
''')
    def guarded(k,text):
        prior=sources[LIVE/k]
        check(prior.endswith("\n") and text.endswith("\n"),"unterminated source")
        return ("#if defined("+FLAG+") && "+FLAG+"\n"+text+"#else\n"+prior+"#endif\n").encode()
    return {"LiveAdmission.h":guarded("LiveAdmission.h",h),
            "LiveAdmission.cpp":guarded("LiveAdmission.cpp",cpp)}


def fixture():
    """Return the optional CPU issuer test separately. Never part of the overlay."""
    test=LIVE/"test.cpp"
    end=HERE/"Fixture.cpp.in"
    check(test.resolve()==test and end.resolve()==end,"linked fixture")
    src,more=test.read_bytes(),end.read_bytes()
    check(digest(src)=="33bf106e66ca4a8283d0df17c75b6dc1e1a96b5fbcc8c65bab68f585bc24dcb9" and
          digest(more)=="3705845a3fde3839dcbeb46a79ef30a824218f63159f1833b1da915efa11e21e","fixture drift")
    src=src[:src.index(b"void lifecycle(")].decode()
    src=src.replace("        v.call.bounds=&b;",'''        v.retiring={b.key,x.current.scope,x.current.checkpoint,x.current.binary,
                    consuming?extraDebt:0,true};
        v.call.bounds=&b;''')
    src=src.replace("    Ack settle(",'''    uint64_t extraDebt{};
    unsigned returned{},mutation{};
    std::array<PlaneReturn,240> returns{};
    bool privateReturns(const PrivateExit& key,ReturnBatch& batch) noexcept override {
        for (unsigned p=0;p<240;++p) {
            const uint64_t token=key.tail*256+p+1;
            const uint64_t column=p%3==0?64:(p%6<3 && key.rowBytes==K?8:4);
            batch.registered[p]=token;
            returns[p]={key,token,8*column*key.pitch,p,true};
        }
        if (mutation==1) returns[239]=returns[0];
        if (mutation==2) returns[239].exit.owner++;
        if (mutation==3) returns[239].exit.generation++;
        if (mutation==4) returns[239].finalReturn=false;
        if (mutation==5) returns[239].bytes++;
        if (mutation==7) batch.registered[239]++;
        if (mutation==8) batch.failed=true;
        batch.reports=returns.data();
        batch.count=returned;
        return true;
    }
    Ack settle(''')
    return src.encode()+more


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path)
    a=parser.parse_args()
    print(json.dumps(dict(flag=FLAG,fixture=digest(fixture()),source={k:digest(v) for k,v in render().items()},
                          planners=planners(a.engine) if a.engine else None),sort_keys=True))
