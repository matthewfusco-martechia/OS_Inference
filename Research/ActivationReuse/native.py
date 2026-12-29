"""In-memory source experiment only. The CLI uses reviewed public sources only."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2] / "Review"
S = "scripts/first_read/"
PINS = {
    S+"M5Packed.swift":"85d0dc3e2ede6df2421239e7fcfe6a344d18f8343366c844a121eb4d265c8367",
    S+"m5_more.py":"c882bd6e73be4984492e20762e4737605f93b33517a793317e43a086f3a2d04a",
    S+"M5Unified.swift":"db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    S+"M5UnifiedFusion.swift":"6b6a2b71847372e1de26ead9663ea51384586cc916ec928307e0a5d46de56b5b",
    S+"m5_unified_fusion_source.py":"113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
    "Research/ProjectDeviceMatrix/probe.py":"8d3bb437b03b56b943034ffeefc602645aedf76e47449dc7bc95c90500cc0176",
    "Research/ProjectPalette/probe.py":"8ebb83a5e3e328beffa9fa475c4cf86c0ce6a38087aa29e1e4668e411a70acc4",
    "Research/ProjectPromptOverlap/probe.py":"dc440e4a33b1df0ffbf63dbb62d565989a66b2b00ab13619b4d4aac1f1b9d158",
    "Research/ProjectFreshArchitecture/README.md":"87c2340fa5634373413514bee459a7169ac9677225b6ea883767b78f17c77c3f",
}
INPUTS = {
    "M5PackedSource.swift":"af309b2600f33522a3c5b86a11dd6c46f2f1b622192dad2221e9f1fb0d6b8a9b",
    "M5UnifiedFusionSource.swift":"8f8e2ef7837d9520a2540598f55def929783859cdfe077a687c4c1ea9dfc5c29",
}
CONTROL = "2e55b64c0f896d4508e151156c7d6341d876995b0e3d1bfdcccb9839b12e6f5f"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return sha256(b).hexdigest()


def read(name, pin):
    p = ROOT/name
    need(p.is_file() and p.resolve() == p, "noncanonical dependency")
    b = p.read_bytes()
    need(digest(b) == pin, "changed dependency " + name)
    return b.decode()


def once(text, old, new):
    need(text.count(old) == 1, "changed anchor " + old[:56])
    return text.replace(old, new)


def assigned(text, key):
    item, = [n.value for n in ast.parse(text).body if isinstance(n, ast.Assign)
             and getattr(n.targets[0],"id","") == key]
    return ast.literal_eval(item)


def controls():
    src = {k:read(k,v) for k,v in PINS.items()}
    p = assigned(src["Research/ProjectDeviceMatrix/probe.py"],"CONTROL")
    need(all(p[k] == h for k,h in INPUTS.items()),"external identities")
    packed = runpy.run_path(str(ROOT/S/"m5_more.py"))["kernel"](src[S+"M5Packed.swift"])
    need(digest(packed.encode()) == CONTROL == p["M5Packed.swift"], "expanded adapter")
    need("Wider chunk projections" in src["Research/ProjectFreshArchitecture/README.md"],
         "earlier M evidence")
    for key, off in (("short",3),("long",4)):
        modes = ["naxlocal64"]*7
        modes[off] = "nax64"
        need('let '+key+' = "'+','.join(modes)+'"' in src[S+"M5Unified.swift"], "route")
    return packed,src[S+"M5UnifiedFusion.swift"],assigned(src["Research/ProjectPalette/probe.py"],"AUDIT")


def wrappers():
    """Old roles, two adjacent output owners per threadgroup. No 128-row mode."""
    p,f,_ = controls()
    out = {}
    for capture in (False, True):
        name = "TwinTap" if capture else "Twin"
        single = once(p,"enum M5Packed {","enum "+name+"Packed {")
        # Remove every unused tile instantiation and switch case.
        i = single.index("    static let modes =")
        j = single.index("    private struct Tile",i)
        single = single[:i]+'    static let modes = ["nax64","naxlocal64"]\n'+single[j:]
        i = single.index("    private static let wide =")
        j = single.index("    // x must",i)
        single = single[:i]+'    private static let local = Tile("naxlocal64", rows: 64, rowsPerGroup: 16, vector: true, local: true)\n\n'+single[j:]
        i = single.index('        case "nax128"')
        j = single.index("        default:",i)
        single = single[:i]+'        case "naxlocal64": tile = local\n'+single[j:]
        for a,b in [
            ('"oscilla_m5_gate_', '"osc_xshare_'+name+'_'),
            ("N/64 columns, 16 or 32 rows","N/128 column pairs, 32 rows"),
            ("uint(codes_shape[0]) / 64u", "uint(codes_shape[0]) / 128u"),
            ("n / 64 * tile.threads","n / 128 * tile.threads"),
            ("qmm_t_nax_staged_impl<", "osc_xshare_single<"),
            ("M5PackedSource.vector : M5PackedSource.header",
             "(M5PackedSource.vector + TwinSource.single) : (M5PackedSource.header + TwinSource.single)")]:
            single = once(single,a,b)
        if capture:
            for a,b in [
                ('["resultRows"]','["resultRows","fpRows"]'),
                ("resultRows, rhsTiles,", "resultRows, fpRows, rhsTiles,"),
                ("osc_xshare_single<","osc_xshare_tap<"),
                (") -> MLXArray {",") -> [MLXArray] {"),
                ("[[1, m, n]], outputDTypes: [.bfloat16])[0]",
                 "[[1, m, n],[1, m, n]], outputDTypes: [.bfloat16,.float32])")]:
                single = once(single,a,b)
            need(single.count("TwinSource.single")==2,"tap header")
            single = single.replace("TwinSource.single","TwinSource.tap")
        fused = f
        for a,b in [
            ("enum M5UnifiedFusion {","enum "+name+"Fusion {"),
            ('"oscilla_m5_fused_gate_up_swiglu_64x32"', '"osc_xshare_fused_'+name+'"'),
            ("uint(gateCodes_shape[0]) / 32u","uint(gateCodes_shape[0]) / 64u"),
            ("n / 32 * 128","n / 64 * 128"),
            ("[2048, 2047, 2044, 2043]", "[2044, 2043]"),
            ("m5_gate_up_swiglu<","osc_xshare_pair<"),
            ("M5UnifiedFusionSource.helper","TwinSource.pair")]:
            fused = once(fused,a,b)
        if capture:
            for a,b in [
                ('["activeRows"]','["activeRows","gateCheck","upCheck"]'),
                ("activeRows, rhsTiles,","activeRows, gateCheck, upCheck, rhsTiles,"),
                (") -> MLXArray? {",") -> [MLXArray]? {"),
                ("[[1, m, n]], outputDTypes: [.bfloat16])[0]",
                 "Array(repeating:[1,m,n],count:3), outputDTypes: [.bfloat16,.float32,.float32])"),
                ("osc_xshare_pair<","osc_xshare_capture<"),("TwinSource.pair","TwinSource.capture")]:
                fused = once(fused,a,b)
        out[name+"Packed.swift"] = single.encode()
        out[name+"Fusion.swift"] = fused.encode()
    return out


BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"
LOOP = "  for (int k = 0, it = 0; k < k_end; k += BK, it++) {"
DECL = "  NAXTile<float, TM, BN / 16> Dtile;"
YS = "  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;"
ACTIVE = "  NAXTile<bfloat16_t, 1, 2> active;"
STORE = """  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }"""


def helper(old, fused, observer=""):
    """Reuse each original K64 X register block. Preserve its rounded consumers."""
    fn = "m5_gate_up_swiglu" if fused else "qmm_t_nax_staged_impl"
    kind = ("capture" if observer else "pair") if fused else ("tap" if observer else "single")
    step = "32" if fused else "BN"
    off = " + panel_offset" if fused else ""
    need(old.startswith("template <") and old.endswith("\n}") and
         old.count(BARRIER)==2 and old.count("tid.x")==1 and old.count("return;")==1 and
         old.count("loader_w.fetch(")==old.count("loader_w.store(")==2,
         "original owner")
    i = old.index(LOOP)
    j = old.index("  if (rows <= 0)",i)
    head,body,tail = old[:i],old[i:j],old[j:]
    head = once(head,"METAL_FUNC void "+fn+"(","METAL_FUNC void osc_xshare_"+kind+"(")
    head = once(head,"const int y_col = tid.x * "+step+";",
                'static_assert(BM==64 && SM==16 && BK==64 && BN==64 && BK_padded==72 && '
                'bits==4 && group_size==64, "paired operand geometry");\n'
                '  const int y_col = tid.x * '+step+' * 2;')
    # Two immutable sources. In fused mode upper lanes own up for BOTH panels.
    a = head.index("  loader_w_t loader_w(")
    b = head.index("      simd_lid);",a)+len("      simd_lid);")
    loader = head[a:b]
    need(loader.count("y_col")==3 and "K_w" in loader and "K_g" in loader and
         "loader_w.fetch(0);" in head and "loader_w.store(Ws"+off+");" in head, "loader")
    peer = once(loader,"loader_w(","loader_peer(").replace("y_col","(y_col + "+step+")")
    head = once(head,loader,loader+"\n"+peer)
    head = once(head,DECL,DECL+"\n"+DECL.replace("Dtile","Dpeer"))
    head = once(head,"  Dtile.clear();","  Dtile.clear();\n  Dpeer.clear();")
    p = body.index("      const int kn = more ?")
    q = body.index("      const threadgroup T* ws =",p)
    r = body.rindex("      STEEL_PRAGMA_UNROLL\n      for (short s =")
    z = body.index("\n    }\n    if (more)",r)
    fetch,apply,advance = body[p:q],body[q:r],body[r:z]
    need(p<q<r<z and fetch.count("a_next[")==advance.count("= a_next[s]")==2 and
         "Dtile" in apply and "a_next" not in apply and "a_cur[s][m][1][c]" in apply and
         apply.count("BaseNAXFrag::mma(")==1 and "metal::bool_constant<true>{}" in apply and
         "for (short j = 0; j < BN / 16; j += 2)" in apply and
         "loader_w.fetch(k + BK);" in body and
         "loader_w.store(Ws + ((it + 1) & 1) * tile_size"+off+");" in body,
         "original K step")
    first = once(apply,"(it & 1) * tile_size","0")
    second = once(apply,"(it & 1) * tile_size","tile_size").replace("Dtile","Dpeer")
    need("it" not in first.split() and "it" not in second.split(),"stale phase")
    # Bank 0 holds the first RHS. Prior barrier guarantees bank 1 is free.
    loop = """  for (int k = 0; k < k_end; k += BK) {
    const bool more = k + BK < k_end;
    loader_peer.fetch(k);
    if (rows > 0) {
"""+fetch+first+"""    }
    loader_peer.store(Ws + tile_size"""+off+""");
    """+BARRIER+"""
    if (more) loader_w.fetch(k + BK);
    if (rows > 0) {
"""+second+advance+"""
    }
    if (more) loader_w.store(Ws"""+off+""");
    """+BARRIER+"""
  }

"""
    # Pointers advance only for valid rows. Both owners use the original
    # clipping rule and, when fused, the complete original cast sequence.
    tail = once(tail,YS,YS)
    valid,store = tail[:-2].split(YS)
    need("return;" in valid and "Dtile" in store and "y_col" not in store and
         (("metal::precise::exp" in store and "active.store_rows(y," in store)
          if fused else STORE in store), "epilogue")
    if observer:
        args = "device float* gateCheck, device float* upCheck," if fused else "device float* fpRows,"
        head = once(head,"    device U* y,","    device U* y,\n    "+args)
        if fused:
            need("gateAudit.store_rows" in observer and "upAudit.store_rows" in observer,"audit")
            store = once(store,ACTIVE,observer+ACTIVE)
        else:
            fp = "\n  device float* fp = fpRows + (y_row + sm) * N + y_col;\n"
            store = fp+STORE.replace("(y, N","(fp, N")+store
    other = store.replace("Dtile","Dpeer").replace("y_col","(y_col + "+step+")")
    # Scope duplicate local declarations, increment the real output only once.
    result = (head+loop+valid+YS+"\n  {"+store+"\n  }\n  y += "+step+";\n  {"+other+"\n  }\n}")
    need(result.count(BARRIER)==3 and result.count("BaseNAXFrag::mma(")==2 and
         result.rindex(BARRIER)<result.index("return;") and result.count("a_next[s]")==4
         and result.count("loader_peer.fetch(")==1 and result.count("loader_peer.store(")==1
         and result.count("metal::precise::exp")==2*int(fused), "twin invariant")
    return result


def _body(data,key,fn):
    text = data.decode()
    sep = '    static let '+key+' = ###"""\n'
    need(text.count(sep)==1,"source literal")
    segment = text.split(sep)[1].split('\n"""###')[0]
    i = segment.index("METAL_FUNC void "+fn+"(")
    return segment[segment.rindex("template <",0,i):segment.index("\n}",i)+2]


def compose(inputs):
    """For independent, authorized source review later. No path or output I/O."""
    need(type(inputs) is dict and inputs.keys()==INPUTS.keys() and all(
        type(b) is bytes and digest(b)==INPUTS[k] for k,b in inputs.items()), "helper bytes")
    h,v = [_body(inputs["M5PackedSource.swift"],key,"qmm_t_nax_staged_impl")
           for key in ("header","vector")]
    need(h==v,"plain/vector reductions")
    f = _body(inputs["M5UnifiedFusionSource.swift"],"helper","m5_gate_up_swiglu")
    panel = assigned(read(S+"m5_unified_fusion_source.py", PINS[S+"m5_unified_fusion_source.py"]),"PANEL")
    need(panel in f,"fused staging")
    out = wrappers()
    code = "enum TwinSource {\n"
    for name,txt in [("single",helper(h,False)), ("tap",helper(h,False,"tap")),
                     ("pair",helper(f,True)), ("capture",helper(f,True,controls()[2]))]:
        need('"""###' not in txt and "\\###" not in txt and "\0" not in txt,"source literal")
        code += '    static let '+name+' = ###"""\n\n'+txt+'\n"""###\n'
    out["TwinSource.swift"] = (code+"}\n").encode()
    return out


if __name__=="__main__":
    print(json.dumps(dict(required=INPUTS,public_wrappers={k:digest(b) for k,b in wrappers().items()},
                          composed=False,admitted=False),sort_keys=True))
