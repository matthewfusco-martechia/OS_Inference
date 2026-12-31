"""Generate only an alternate host for the already registered witness library."""
from hashlib import sha256
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
REC = "Review/docs/prefill/project-cycle2/evidence/parity-01/data/records/"


def pinned(name, digest):
    data = (ROOT/name).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError(name)
    return data.decode()


def fixture():
    plan = json.loads(pinned(REC+"plan.json","0b6f9c3faff040dac693dd671e004303c5e01d89e75deec099078a968904484d"))
    result = json.loads(pinned(REC+"03.json","3879543bc75d71d727315ce1f27d0df55d77bebb7cea38bb8dc6b027d050b7da"))
    cases = pinned("Review/Research/ProjectK16Cases/cases.py","f88559e84cef1ba8790e9472f51541b33539d154ebfb5f07f06dadace44a58cc")
    suite = {}
    exec(compile(cases,"cases.py","exec"),suite)
    job = plan["jobs"][3]
    data = suite["_input"]("cancel_a",2)
    if not (job["name"]==result["name"]=="cancel_a" and job["input_sha256"]==sha256(data).hexdigest()
            and result["sample"]["index"]==0 and len(result["metal"])==2
            and sha256(bytes.fromhex(result["sample"]["metal"])).hexdigest()==result["metal"][0]):
        raise ValueError("registration")
    blocks = list(struct.iter_unpack("<768H",data))
    x = [blocks[k//16][16*r+k%16] for r in range(16) for k in range(32)]
    b = [blocks[0][256+16*j] for j in range(32)]
    if any(list(block[256:]) != [v for v in b for _ in range(16)] for block in blocks):
        raise ValueError("nonconstant RHS")
    return x,b,result


def generate():
    x,b,result = fixture()
    host = pinned("Research/RelayWitness/check.mm","db10051686da8854e83b0364c104b8bf28faf61065bcc77661b5b5f0b96bc837")
    header = pinned("Research/RelayWitness/oracle.hpp","8f5835c9410a8eaa4f396eba3637529d1efc49d32f2de2c61efa397ec16b98f5")
    pre = header.split("struct Oracle")[0].replace("#pragma once","").replace("M=123","M=128")
    def values(seq):
        return ",".join(map(str,seq))
    oracle = pre + """
struct Oracle {
    std::vector<H> x, scales, biases, coeff, y;
    std::vector<U> codes, prefixes, finalWords;
    Oracle(): x(M*K), scales(N*K/64,0x3f80), biases(scales.size()), coeff(N*K), y(M*N),
              codes(N*K/8), prefixes(K/16*M*N), finalWords(M*N) {
        const H lhs[]={@X}, rhs[]={@B};
        for (U m=0;m<M;++m)
            for (U k=0;k<32;++k) x[m*K+k]=lhs[(m%16)*32+k];
        for (U n=0;n<N;++n)
            for (U k=0;k<K;++k) biases[(n*K+k)/64]=coeff[n*K+k]=rhs[n%32];
    }

    bool accept(const uint8_t *src) {
        const uint8_t hashes[][32]={{@H0},{@H1}};
        U block[512];
        for (U p=0;p<K/16;++p) {
            for (U r=0;r<M;r+=16) for (U c=0;c<N;c+=32) {
                for (U i=0;i<16;++i)
                    memcpy(block+i*32,src+4*((p*M+r+i)*N+c),128);
                uint8_t digest[32];
                if (!CC_SHA256(block,sizeof(block),digest) || memcmp(digest,hashes[p!=0],32)) {
                    fprintf(stderr,"control mismatch prefix=%u row=%u col=%u\\n",p,r,c);
                    return false;
                }
            }
        }
        memcpy(finalWords.data(),src+4*(K/16-1)*M*N,4*M*N);
        for (U i=0;i<M*N;++i) y[i]=bf(std::bit_cast<float>(finalWords[i]));
        return true;
    }
};
}
"""
    oracle = oracle.replace("@X",values(x)).replace("@B",values(b))
    for i,h in enumerate(result["metal"]):
        oracle = oracle.replace("@H"+str(i),values(bytes.fromhex(h)))
    anchor = "            for (size_t j=0;j<expected[i].bytes;++j) {"
    if host.count(anchor)!=1 or host.count('#include "oracle.hpp"')!=1:
        raise ValueError("host")
    return host.replace('#include "oracle.hpp"', '#include <CommonCrypto/CommonDigest.h>\n#include <cstring>\n#include <cstdio>\n'+oracle).replace(anchor,
        "            if (i==8) { if (!ref.accept(bytes+pad)) return 14; continue; }\n"+anchor)


if __name__=="__main__":
    print(generate(),end="")
