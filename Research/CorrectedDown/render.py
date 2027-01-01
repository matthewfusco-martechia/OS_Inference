"""Recreate the isolated 2,048-row arithmetic observer in memory. No build or launch."""
from hashlib import sha256
from pathlib import Path

P=Path(__file__).resolve().parent.parent/'RelayRoles'
HOST='f3c4b56e4f0f0e105623aa681d4da6eb376da807e9144cdd315878b472aee950'
ROLES='7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211'
FIXTURE='56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84'

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(b): return sha256(b).hexdigest()

def checked(p,digest):
    need(p.resolve()==p and p.is_file(),'source')
    raw=p.read_bytes()
    need(sha(raw)==digest,p.name)
    return raw

PREP='''    using Id=std::array<uint8_t,CC_SHA256_DIGEST_LENGTH>;
    std::array<Id,5> ids{};
    static_assert(sizeof(ids)==160 && M==2048 && D==5120 && HIDDEN==17408 &&
                  jobs[4].seed==5 && jobs[5].seed==6 && jobs[6].k==HIDDEN);
    need(std::strlen(hex)==320,"activation identity length");
    auto digit=[](char c)->unsigned {
        if (c>='0' && c<='9') return unsigned(c-'0');
        need(c>='a' && c<='f',"activation identity hex");
        return unsigned(c-'a')+10;
    };
    for (size_t i=0;i<160;++i)
        ids[i/32][i%32]=uint8_t(16*digit(hex[2*i])+digit(hex[2*i+1]));
    need(ids[0]!=ids[1] && ids[3]==ids[4],"paired controls");
    Id commitment{};
    need(CC_SHA256(ids.data(),CC_LONG(sizeof(ids)),commitment.data())!=nullptr,"activation commitment");
    char hashText[65]={};
    for (size_t i=0;i<32;++i)
        need(std::snprintf(hashText+2*i,3,"%02x",unsigned(commitment[i]))==2,"digest format");
    bool verified=false;
'''

CHECK='''            auto operands=[&]() {
                for (auto z:{&gateRef,&gateTest,&y,&yTest}) z->verify();
                need(gateRef.digest()==ids[0] && gateTest.digest()==ids[0],"registered gate");
                need(y.digest()==ids[1] && yTest.digest()==ids[1],"registered up");
            };
            operands();
'''
PEER='''            operands();
            need(s.digest()==ids[2] && sTest.digest()==ids[2],"registered SiLU");
            need(active.digest()==ids[3] && input.digest()==ids[3],"registered product");
            // Both original corrected activations have already been compared byte for byte.
            // Reuse the temporary reference output only. Keep the compact product for down.
            active.poison();
            dispatch(queue,frozen,out/1024,1,128,{{gateRef},{y},{active}});
            operands();
            same(active.data(),input.data(),plane,"frozen vs down input");
            need(active.digest()==ids[4] && input.digest()==ids[3],"registered frozen product");
            verified=true;
'''
def _generate():
    text=checked(P/'roles.mm',ROLES).decode()
    def once(old,new):
        nonlocal text
        need(text.count(old)==1,'overlay anchor')
        text=text.replace(old,new)
    once('#include "fixture.hpp"',checked(P/'fixture.hpp',FIXTURE).decode().removeprefix('#pragma once\n'))
    once('static size_t live=0,peak=0;','static size_t live=0,peak=0;\nstatic U dispatches=0;')
    once('for (auto& arg:binds) arg.buf.verify();','for (auto& arg:binds) arg.buf.verify();\n        ++dispatches;')
    once('const char* candidate,const char* control) {',
         'const char* candidate,const char* control,const char* peerPath,const char* castPath,const char* hex) {\n'+PREP)
    once('auto ref=load(d,left,@"reference",32), act=load(d,left,@"activate",128);',
         '''auto peer=library(peerPath),corrected=library(castPath);
    auto ref=load(d,left,@"reference",32), act=load(d,corrected,@"activate",128);
    auto frozen=load(d,peer,@"frozen",128);''')
    once('        const auto before=input.digest();','''        const auto before=input.digest();
        if (role.seed==7) need(verified && before==ids[4],"down prerequisite");''')
    once('            input.poison();',CHECK+'            input.poison();')
    anchor='        }\n    }\n    need(prefixes=='
    once(anchor,PEER+'        }\n    }\n    need(verified && dispatches==66,"command accounting");\n    need(prefixes==')
    once(r'peak_buffer_bytes\":%zu}',r'peak_buffer_bytes\":%zu,\"dispatches\":%u,\"frozen_words\":%u,\"activation_ids_sha256\":\"%s\"}')
    once('outputs,2*M*HIDDEN,peak)>0','outputs,2*M*HIDDEN,peak,dispatches,M*HIDDEN,hashText)>0')
    once('argc!=4 || strcmp(argv[3]','argc!=7 || strcmp(argv[6]')
    once('run(argv[1],argv[2]);','run(argv[1],argv[2],argv[3],argv[4],argv[5]);')
    return text.encode()

def source():
    b=_generate()
    need(sha(b)==HOST,'generated source pin')
    return b
