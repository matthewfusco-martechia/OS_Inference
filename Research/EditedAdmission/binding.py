"""Dry source composition of the numeric half of an edited-tail comparison."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PARENT = "67ba51cc762d6f78435bccff306ca36c17fbc2499439ac353c025a3027417737"
SLICE = "16a38fca03e2a76dc13fb8dc8da8f6c65c07a20ed11b41c9278ec245d2e9749e"
PINS = {
    "ProjectAdmissionMetrics/AdmissionMetrics.h":"4a60b8472d7235d40b2e95a3f5c155cb9772c1d497b3a38b8cd3b78e6b787f6f",
    "ProjectAdmissionMetrics/AdmissionMetrics.cpp":"87318af3a06522a423682a89937e0c9765b6274ef5fd45b6594bf1c015409c6b",
    "ProjectMemoryEnvelope/MemoryEnvelope.h":"b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
    "ProjectMemoryEnvelope/MemoryEnvelope.cpp":"4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546"
}
PRIVATE = 'ROOT = HERE.parents[1] / "Concurrency"'
PUBLIC = 'ROOT = HERE.parents[1]'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def parent_text(source, public):
    """The single allowed relocation. Authenticate the original bytes before execution."""
    require(type(public) is bool, "root mode")
    line=PUBLIC if public else PRIVATE
    require(source.splitlines().count(line)==1, "unexpected parent location")
    original=source.replace("\n"+line+"\n","\n"+PRIVATE+"\n")
    require(sha256(original.encode()).hexdigest()==PARENT, "modified parent")
    return original


def compose():
    public=HERE.name=="EditedAdmission"
    root=HERE.parent / ("EditedTail" if public else "edited_tail")
    path=root/"render.py"
    require(path.resolve(strict=True)==path and path.is_file(), "untrusted source")
    parent_text(path.read_bytes().decode(),public)
    p=runpy.run_path(str(path))
    files=p["render"](candidate=True)
    require(p["inventory"](files)==SLICE, "unknown parent composition")
    files.update(p["pins"](p["ROOT"]/"Review/Research",PINS))
    h,c=list(PINS)[:2]
    def patch(file,old,new,n=1):
        files[file]=p["once"](files[file],old,new,n)
    # Fresh names and a zero run bit. This arithmetic check cannot accept
    # ownership evidence, reserve physical memory or authorize a caller.
    for name in (h,c):
        patch(name,"osc_observe_memory(", "osc_compare_edited_shadow(")
        patch(name,"observeMemory(","compareEditedNumeric(",2 if name==c else 1)
    patch(c,"r.estimate.admission == osc::research::Admission::Run,","0,")
    patch(h,"OSC_METRIC_ALL        = (1u << 9) - 1,",
          """OSC_METRIC_OTHER_KV   = 1u << 9,  // disjoint retired or additional KV
    OSC_METRIC_FUTURE_KV  = 1u << 10, // separate from the current ticket
    OSC_METRIC_INCOMING   = 1u << 11, // proposed map or tail
    OSC_METRIC_ALL        = (1u << 12) - 1,""")
    patch(c,"a.candidate_rows == b.candidate_rows && a.work == b.work;",
          """a.candidate_rows == b.candidate_rows && a.work == b.work &&
           a.edited_pitch == b.edited_pitch && a.other_kv == b.other_kv;""")
    patch(c,"uint64_t prefix = 0, held = 0, flight = 0;", """uint64_t prefix = 0, held = 0, flight = 0;
    uint64_t otherKV = 0, futureKV = 0, incoming = 0;""")
    patch(c,"            case OSC_METRIC_FLIGHT:", """            case OSC_METRIC_OTHER_KV: value = &otherKV; break;
            case OSC_METRIC_FUTURE_KV: value = &futureKV; break;
            case OSC_METRIC_INCOMING: value = &incoming; break;
            case OSC_METRIC_FLIGHT:""")
    patch(c,"bool(foreground) != (q.work != OSC_KV_CHAT && q.chat_reserve_bytes != 0)",
          "!foreground || !futureKV || !incoming")
    patch(c,"// These three charges are already included by osc_project_budget.",
          """// These KV charges reconcile only. The edited planner already includes them.
    if (otherKV != q.other_kv || futureKV != q.chat_reserve_bytes ||
        incoming != live.observed.extra_bytes) return {OSC_METRIC_DRIFT};""")
    patch(c,"if (!same(e.kv, live.observed)", """if (e.kv.required_bytes < e.kv.peak_bytes ||
        e.kv.required_bytes - e.kv.peak_bytes != futureKV ||
        live.ceiling >= (uint64_t{12} << 30)) return {OSC_METRIC_DRIFT};
    if (!same(e.kv, live.observed)""")
    patch(c,"return {OSC_METRIC_CONFIRMED, memory, route, e};",
          """// Never surface Admission::Run without the separate owner, lifecycle and grant proof.
    auto shadow = e;
    shadow.admission = Admission::Defer;
    return {OSC_METRIC_CONFIRMED, memory, route, shadow};""")
    return files,p["inventory"](files)


if __name__=="__main__":
    print(json.dumps(dict(parent=SLICE,composition=compose()[1],live=False),sort_keys=True))
