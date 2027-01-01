"""In-memory host overlay and independent arithmetic reviewer. No actions or CLI."""
from hashlib import sha256
from pathlib import Path
import json, runpy, struct

ROOT=Path(__file__).resolve().parents[2]
REF='Research/ReferenceControl/'
REC='Review/docs/prefill/project-cycle2/evidence/parity-01/data/records/'
CASES='Review/Research/ProjectK16Cases/cases.py'
PIN={
    REF+'reference.py':'225956bea24c0544ff32e178238b2b3b837027f05f0bb1602c4ce693c6839d01',
    REF+'host.mm.in':'db442c40031481d51bec4186e533e279ec6767fb0e6f1952ddea7d32c017d136',
    CASES:'f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc',
    REC+'plan.json':'0b6f9c3faff040dac693dd671e004303c5e01d89e75deec099078a968904484d',
    REC+'03.json':'3879543bc75d71d727315ce1f27d0df55d77bebb7cea38bb8dc6b027d050b7da'}
ORIGINAL='2cade012aff62a84fa83c8b9b0e5c91bc61a20ed3494957fb5861b562b69db4f'
CONTROL='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca'
LIB='e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
INPUT='2b8e2a783c1b4de7ac66066c5fb7cdb3a82efaa07b9c4d82d2ae7dbc8c5d2156'
X='5349632b1466f8d5a772beb000adcd253baba9c8bddb10ad9cb76ff33030a1e0'
W='e88ec7962bbf2bfedd1c34d5abc850e8733b18e047fb4367aeb4bb39fca17123'
GOLD=('0837867203af3342f540d73942a50a17b68d9e2b622c078a71077f59c60988b1',
      '04f8c51aa7cb01225b67339a0daf0e7193d2459b4af4317798fa9e05e497f597')
HOST='80c22572372ff6bdb7ad2ffcb23c98a8135d225ff164e575fe601fb005c02800'
SIZE=7168

def need(condition,why):
    if not condition: raise ValueError(why)

def sha(data): return sha256(data).hexdigest()

def checked(root,name):
    p=root/name
    need(p.resolve()==p and p.is_file(),name)
    b=p.read_bytes()
    need(sha(b)==PIN[name],name)
    return b

def fixture(root=ROOT):
    checked(root,CASES)
    data=runpy.run_path(str(root/CASES))['_input']('cancel_a',2)
    job=json.loads(checked(root,REC+'plan.json'))['jobs'][3]
    record=json.loads(checked(root,REC+'03.json'))
    first=bytes.fromhex(record['sample']['metal'])
    need(job['name']==record['name']=='cancel_a' and job['input_sha256']==sha(data)==INPUT and
         record['sample']['index']==0 and tuple(record['metal'])==GOLD and
         len(first)==2048 and sha(first)==GOLD[0] and first[:4]==bytes(4),'registration')
    operands(data)
    return data,first

def operands(data):
    need(type(data) is bytes and len(data)==3072 and sha(data)==INPUT,'fixture')
    planes=list(struct.iter_unpack('<768H',data))
    a,b=(struct.pack(f'<{rows*32}H',*(planes[j//16][base+r*16+j%16]
        for r in range(rows) for j in range(32))) for base,rows in ((0,16),(256,32)))
    need(sha(a)==X and sha(b)==W,'staging')
    return a,b

def scalar(data):
    """Two explicit scalar orders, neither assumed to describe the cooperative instruction."""
    def units(block):
        out=[]
        for h, in struct.iter_unpack('<H',block):
            # Exact signed BF16 in eighths. All operands on this grid.
            v=struct.unpack('<f',struct.pack('<I',h<<16))[0]*8
            need(v.is_integer(),'grid')
            out.append(int(v))
        return out
    a,b=map(units,operands(data))
    def round24(n):
        step=1<<max(0,abs(n).bit_length()-24)
        q,r=divmod(n,step)
        return step*(q+int(2*r>step or (2*r==step and q%2)))
    exact=[bytearray(),bytearray()]
    left=[bytearray(),bytearray()]
    for i in range(16):
        for j in range(32):
            e=l=0
            for t in range(32):
                p=a[i*32+t]*b[j*32+t]
                need(round24(p)==p,'inexact product')
                e+=p
                l=round24(l+p)
                if t in (15,31):
                    exact[t//16]+=struct.pack('<f',round24(e)/64)
                    left[t//16]+=struct.pack('<f',l/64)
    need(exact[0][:4]==struct.pack('<f',2) and left[0][:4]==struct.pack('<f',1),'witness')
    need(all(sha(z)!=GOLD[i] for blocks in (exact,left) for i,z in enumerate(blocks)),'order ambiguity')
    return tuple(map(bytes,exact)),tuple(map(bytes,left))

def cast(word):
    need(type(word) is int and 0<=word<2**32 and word&0x7f800000!=0x7f800000,'nonfinite')
    hi,lo=divmod(word,65536)
    hi+=int(lo>32768 or (lo==32768 and hi%2))
    need(hi&0x7f80!=0x7f80,'overflow')
    return hi

def _compare(raw,gold,first):
    need(type(raw) is bytes and len(raw)==SIZE,'stream')
    p,q,fp,y=raw[:2048],raw[2048:4096],raw[4096:6144],raw[6144:]
    need(len(first)==2048 and sha(first)==gold[0] and first[:4]==bytes(4),'first oracle')
    digests=(sha(p),sha(q))
    mismatches=sum(u!=v for u,v in zip(struct.iter_unpack('<I',p),struct.iter_unpack('<I',first)))
    nonfinite=sum((u&0x7f800000)==0x7f800000 for u, in struct.iter_unpack('<I',raw[:6144]))
    bad=0
    for (u,),(v,) in zip(struct.iter_unpack('<I',fp),struct.iter_unpack('<H',y)):
        try: bad+=int(cast(u)!=v)
        except ValueError: bad+=1
    return dict(exact=digests==gold and not mismatches and fp==q and not nonfinite and not bad,
                sha256=sha(raw),prefix_sha256=list(digests),k16_different=mismatches,
                k32_digest_equal=digests[1]==gold[1],last_carry_equal=fp==q,
                bad_casts=bad,nonfinite_fp32=nonfinite)

def arithmetic(raw,root=ROOT):
    data,first=fixture(root)
    scalar(data)
    return _compare(raw,GOLD,first)

def require_exact(raw,root=ROOT):
    result=arithmetic(raw,root)
    need(result['exact'] is True,'control-order mismatch')
    return result

def _overlay(template):
    def replace(a,b):
        nonlocal template
        need(template.count(a)==1,'anchor')
        template=template.replace(a,b)
    def section(a,b,text):
        need(template.count(a)==template.count(b)==1,'boundaries')
        replace(template[template.index(a):template.index(b)],text)
    replace('static int capture(U k) {','static int capture() {\n    constexpr U k=32;')
    replace('std::array<H,768> tile','std::array<H,1536> tile')
    replace('sizeof(tile)==1536','sizeof(tile)==3072')
    section('    // Always generate','    const int fd=channel();','')
    section('    auto stage=', '    dispatch(queue,ref,', '''    constexpr std::array<uint8_t,CC_SHA256_DIGEST_LENGTH> xSHA={@X_SHA@}, wSHA={@W_SHA@};
    auto verify=[&](bool write) {
        need(CC_SHA256(tile.data(),CC_LONG(sizeof(tile)),hash.data()) && hash==expected,"tile changed");
        auto stage=[&](Buf& buf,U base,U count) {
            for (U r=0;r<count;++r) for (U j=0;j<panels;++j) {
                H* dst=buf.data()+r*k+j*16;
                const H* src=tile.data()+j*768+base+r*16;
                if (write) memcpy(dst,src,16*sizeof(H));
                same(dst,src,16*sizeof(H),"input changed");
            }
        };
        stage(x,0,rows);
        stage(w,256,S);
        need(x.digest()==xSHA && w.digest()==wSHA,"operand identity");
        for (auto z:{&x,&w,&fp,&y,&prefix}) z->verify();
        need(live==12800 && peak==live,"buffer accounting");
    };
    verify(true);
''')
    section('    // Preserve every panel', "    barrier(fd,'D','E');", '''    // Complete the observed transport even on numeric disagreement.
    // Parent independently checks the immutable raw stream against both registered hashes.
    for (auto z:{&prefix,&fp,&y})
        need(fwrite(z->data(),1,z->n,stdout)==z->n,"output");
    need(!fflush(stdout),"flush");
''')
    section('        if (strcmp(argv[1]', '        catch (', '''        if (strcmp(argv[1],"32")) return 1;
        try { return capture(); }
''')
    for key,digest in [('TILE',INPUT),('X',X),('W',W)]:
        replace('@'+key+'_SHA@',','.join(str(v) for v in bytes.fromhex(digest)))
    return template.encode()

def _generate(root):
    checked(root,REF+'reference.py')
    template=checked(root,REF+'host.mm.in')
    ref=runpy.run_path(str(root/(REF+'reference.py')))
    original,metal=ref['sources'](root)
    need(sha(original)==ORIGINAL and sha(metal)==CONTROL,'source identity')
    bindings=original[:original.index(b'\n#include <charconv>')]
    host=_overlay(template.replace(b'// @ROLE_BINDINGS',bindings).decode())
    return host

def source(root=ROOT):
    data,_=fixture(root)
    scalar(data)
    host=_generate(root)
    need(sha(host)==HOST,'host drift')
    return host

def coverage():
    """Independent fixture sensitivity. The original second plane is digest-only."""
    data,first=fixture()
    exact,left=scalar(data)
    def diff(raw):
        return sum(u!=v for u,v in zip(struct.iter_unpack('<I',raw),struct.iter_unpack('<I',first),strict=True))
    return dict(elements=16*32,once=diff(exact[0]),left=diff(left[0]),
                first_words=[struct.unpack('<f',block[:4])[0] for block in (first,exact[0],left[0])],
                later_differ=[sha(block[1])!=GOLD[1] for block in (exact,left)])

STREAM_SHA='e530acd372d42e55f016ba63a539461a62fd5ae23091f524f41060f6998579d8'
def compare_record(report,raw):
    """Require a matching retained stream. This does not authenticate process exits."""
    result=require_exact(raw)
    need(type(report) is dict and report.get('timing_eligible') is False
         and report.get('scope')=='synthetic_control_only' and result['sha256']==STREAM_SHA,'stream identity')
    expected=dict(order=result,input_sha256=INPUT,shape_mnk=[16,32,32],output_bytes=SIZE,
                  build=dict(metal='4.0',minimum_macos='26.2',fast_math=False,shader_sha256=CONTROL,
                             library_sha256=LIB,host_source_sha256=HOST))
    def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    need(enc(expected)==enc({k:report.get(k) for k in expected}),'reported arithmetic or inputs')
    return result
