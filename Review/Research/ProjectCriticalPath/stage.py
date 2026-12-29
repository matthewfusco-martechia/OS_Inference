"""Stage the existing GQA rows template at G=5, MT=1. No builds or launches."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"ProjectStandardDecode"
DOCS=HERE.parents[1]/"docs/prefill/project-cycle2"
SOURCE="a21dc7fac2ce96e5e376af82a3367e11bbeb2167"
PINS={"stage.py":"e19178087bab203ca4a680ecaf25e1553e433e75d7ce47cf042a75844e47d69f",
      "probe.mm":"c1c7a77b6b7dc4dbf705144c8c01bd3cad8cd258773c9521382c464abbf7cd01",
      "screen.py":"9b2ef1427596434e1e624ee8fcd34c24f180791c0be6400c2ff99360804813dd"}
ALIGNED="c11fd47f7902ccbe268bb1a7b5041faadba916939846615881f9e96aea51fd3f"
WITNESS="7bd0815dedfd9292889de89ffdc9fdd8cd0dd937c4ed532b4c707046a133d032"
STOCK="a6f3528ee8fade472498bc45d42fb3ea5ece9544a654e58a0a14bbcd2947bbcc"
KERNEL="osc_rows_d128_bf16_g5_mt1"


def read(p,pin=None):
    if p.resolve()!=p or not p.is_file() or not 0<p.stat().st_size<4<<20:
        raise ValueError("source inventory")
    b=p.read_bytes()
    if pin and sha256(b).hexdigest()!=pin:
        raise ValueError("source hash")
    return b


for k,h in PINS.items():
    read(PRIOR/k,h)
G=runpy.run_path(str(PRIOR/"stage.py"))
one,check,digest,encode,ORDER=[G[k] for k in ("one","check","digest","encode","ORDER")]
old=json.loads(read(DOCS/"evidence/merge-01/data/records/samples.json",WITNESS))
check(old["sources"][0]==STOCK and [x["n"] for x in old["rows"]]==list(range(16385,16448)),"control")
WITNESSES=[[*x["input"],x["oracle"]] for x in old["rows"]]


def logical(n):
    check(type(n) is int and 16385<=n<=16447,"decode position")
    unit=40*8*128*2*2  # layers, KV heads, channels, bytes, K+V
    whole=n//1024*1024
    return (unit*5*n,unit*(whole+5*(n-whole)))


def budget():
    aligned=json.loads(read(DOCS/"aligned/verified.json",ALIGNED))
    row=aligned["comparison"]["workloads"]["context_16k"]
    check(aligned["source"]==SOURCE and row["generated_per_arm"]==64 and row["prompt_tokens"]==16384
          and row["claimed_identical_ids"]==320,"aligned control")
    old,mlx=row["oscilla"]["decode_tps"],row["mlx"]["decode_tps"]
    refs=[logical(n) for n in range(16385,16448)]
    return dict(positions=len(refs),control_sha256=ALIGNED,anchor_sha256=WITNESS,
                old_tps=old,mlx_tps=mlx,ratio=old/mlx,
                needed_us_if_mlx_fixed=1e6*(1/old-1/(.97*mlx)),
                stock_and_g5_logical_kv_bytes_first=refs[0],stock_and_g5_logical_kv_bytes_last=refs[-1],
                saved_source_references_bytes_per_40=min(a-b for a,b in refs),
                physical_bytes_known=False,timed_model=False,changes_prompt_processing=False)


def specialize(stock):
    start=stock.index('template [[host_name("sdpa_rows_two_pass_1_d128_g2_mt1_bf16")')
    snippet=stock[start:stock.index(");",start)+2]
    check(stock.count("sdpa_rows_two_pass_1")==3 and KERNEL not in stock,"unexpected template")
    entry=one(snippet,"sdpa_rows_two_pass_1_d128_g2_mt1_bf16",KERNEL)
    entry=one(entry,"<bfloat16_t, 128, 2, 1>","<bfloat16_t, 128, 5, 1>")
    return "\n"+entry+"\n"


def optional_patch(native,extra):
    # Export only a future source diff. Never apply it during this operator screen.
    text=one(native,"#include <array>","#include <array>\n#include <cstdlib>\n#include <cstring>")
    text=one(text,"    Pipeline yarn,","    Pipeline groupedBF16 = nil;\n    Pipeline yarn,")
    original='        pass1 = pipeline(relaxed, @"sdpa_two_pass_1_d128_bf16");'
    text=one(text,original,original+'''
        if (@available(macOS 15.0, iOS 18.0, *)) {
            const char* flag=std::getenv("OS_CRITICAL_PASS1");
            if (flag && !std::strcmp(flag,"1") && gpu=='s' &&
                [device.name isEqualToString:@"Apple M5 Pro"] &&
                c.yarn_factor==1.0f && c.layers==40 && c.heads==40 && c.kv_heads==8 &&
                c.hidden==5120 && c.intermediate==17408) {
                auto opts=[MTLCompileOptions new];
                opts.languageVersion=MTLLanguageVersion3_1;
                opts.mathMode=MTLMathModeRelaxed;
                opts.preprocessorMacros=@{@"OSCILLA_SDPA_TK4": @1};
                NSString* src=[code stringByAppendingString:[NSString stringWithUTF8String:longContext]];
                src=[src stringByAppendingString:[NSString stringWithUTF8String:R"osc('''+extra+''')osc"]];
                NSError* err=nil;
                auto lib=[device newLibraryWithSource:src options:opts error:&err];
                auto fn=[lib newFunctionWithName:@"osc_rows_d128_bf16_g5_mt1"];
                if (fn) {
                    auto pipe=[device newComputePipelineStateWithFunction:fn error:&err];
                    if (pipe && pipe.threadExecutionWidth==32 && pipe.maxTotalThreadsPerThreadgroup>=32 &&
                        pipe.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength)
                        groupedBF16=pipe;
                }
            }
        }''')
    orig='''                dispatch(pass1, {qr,keys,values,partials,sums,maxima,PARAM(count),PARAM(headStride),
                    PARAM(stride),PARAM(scale),PARAM(zero)}, size(c.kv_heads,1,p->blocks),size(32,p->gqa));'''
    text=one(text,orig,'''                if (groupedBF16 && !packedCache && !p->prefix && !frequencies &&
                    step<63 && p->position==16384+step && p->count==16385+step &&
                    p->gqa==5 && p->blocks==256 && p->capacity==17664 &&
                    p->stride==128 && p->headStride==17664*128 && p->one==1) {
                    dispatch(groupedBF16, {qr,keys,values,partials,sums,maxima,PARAM(count),PARAM(headStride),
                        PARAM(stride),PARAM(scale),PARAM(zero),PARAM(one)},size(c.kv_heads,1,p->blocks),size(32));
                } else {
    '''+orig+'''
                }''')
    key=G["BACKEND"]
    return "".join(unified_diff(native.splitlines(True),text.splitlines(True),"a/"+key,"b/"+key)).encode()


def files(engine):
    inputs=G["read"](engine.resolve(strict=True))
    stock=G["extract"](inputs)[0]
    check(digest(stock.encode())==STOCK,"stock Metal")
    extra=specialize(stock)
    native=inputs[G["BACKEND"]]
    start=native.index("unsigned attentionBlocks(")
    header=native[start:native.index("\n}",start)+2]
    header+="\nconstexpr unsigned order[]={"+",".join(map(str,ORDER))+"};\n"
    header+="constexpr const char* expected[63][4]={\n"+",\n".join(
        "{"+",".join(json.dumps(v) for v in row)+"}" for row in WITNESSES)+"\n};\n"
    preamble=read(PRIOR/"probe.mm",PINS["probe.mm"]).split(b"static void finite16(")[0]
    preamble=preamble[preamble.index(b"#import "):]
    return {"stock.metal":stock.encode(),"g5.metal":(stock+extra).encode(),
            "opt-in.diff":optional_patch(native,extra),"config.h":header.encode(),
            "probe.mm":preamble+read(HERE/"body.mm"),"build.sh":G["BUILD"].encode()}


def manifest(staged):
    return encode(dict(schema=1,stock=SOURCE,sources=G["SOURCES"],anchor=WITNESS,
        parent=PINS,stage=digest(read(HERE/"stage.py")),body=digest(read(HERE/"body.mm")),
        files={k:digest(v) for k,v in staged.items()}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--engine",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if not a.engine:
        check(not a.out,"provide the pinned native checkout")
        print(encode(budget()).decode(),end="")
    else:
        data=files(a.engine)
        raw=manifest(data)
        if a.out:
            slot=a.out.absolute()
            check(slot.resolve()==slot and ".build" in slot.parent.parts,"private unused stage required")
            os.umask(0o077)
            slot.mkdir(mode=0o700)
            for name,payload in {**data,"manifest.json":raw}.items():
                with (slot/name).open("xb") as f:
                    f.write(payload)
        print(digest(raw))
