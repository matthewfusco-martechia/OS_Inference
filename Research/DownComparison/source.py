"""Disabled in-memory host assembly. No command launcher or trial IO."""
from hashlib import sha256
from pathlib import Path
import json,runpy
D=Path(__file__).resolve().parent
P=D.parent
STAGED='858414d4243ba9a12f09f5e1d076f8431899ee6570231fb4da208ba8b9349cff'
CAST='865964e2f087864650da7836c0db3012b79a9358b168ea7c86b4d8ad1d64ec08'
CONTROL='e23e801e6519dc62baed1a73bb9682b14d0ce6dd33832b99de445104fbe66fe4'
DOWN_SOURCE='369a7ae55dccc17b343dd7fce91fea45edd1a59a6b9793df076b0e4e57c6a27c'
FROZEN='179ff6884d0a38614b8fed26d2f2a28c3143533824deb17667a00dd95aac63fe'
CORRECTED='7b5c2426fee8e5b72095426e17c1d6e96b3c18e31b7fb27dae247cf15487b7ca'
HOST='8e3a01522dc18500f6698812f2cbf58f6b02f2583a8954aa4702b5d8bbe2a0d5'
SIZE=2304
def sha(x):return sha256(x).hexdigest()
def need(x,label):
    if not x:raise ValueError(label)
def read(path,pin):
    text=path.read_bytes()
    need(path.resolve(strict=True)==path and sha(text)==pin,path.name)
    return text
def libraries(candidate_sha):
    need(type(candidate_sha) is str and len(candidate_sha)==64 and all(x in '0123456789abcdef' for x in candidate_sha)
         and candidate_sha not in (STAGED,CAST,CONTROL,FROZEN,DOWN_SOURCE,'0'*64,sha(b'')),'253 product pin')
    return (STAGED,CAST,CONTROL,candidate_sha,FROZEN)
def _render():
    old=json.loads(read(P/'CorrectedDown/observed.json','40cafe3892e67eda3837244454494bdb84caade9a0f1a293017c185d3e16b408'))
    stage=json.loads(read(P/'StagedProjections/observed.json','7f25d55777e5689adabcd7309b1481dd94460d6d1dc3d9fd4d35d2f2873ef558'))
    need(stage['device_build']==STAGED and old['summary']['activation_ids_sha256']==CORRECTED and
         tuple(old['build'][k+'_sha256'] for k in ('cast','reference','frozen'))==(CAST,CONTROL,FROZEN),'published controls')
    read(P/'ActivationCast/cast37.metal','aee6c3f04cc5d9d4df17ded605793c53ed4e3ea9c2144665be2aef0d2a814de9')
    path=P/'CooperativeDown/source.py'
    read(path,'067a2abc9aa37e5437eb40b91c1a66ab1a9f244a6588370d75b63be75a229217')
    original=runpy.run_path(str(path))['material']()
    need(sha(original['down.metal'])==DOWN_SOURCE,'candidate identity')
    host=original['capture.mm']
    pre=host[:host.index(b'#include <unistd.h>')]
    main=host[host.index(b'int main('):].replace(b'argc!=5 || strcmp(argv[4]',b'argc!=8 || strcmp(argv[7]')
    main=main.replace(b'capture251(argv);',b'capture257(argv);')
    main=main.replace(b'    int fd=-1;',b'    if (strcmp(argv[6],"'+CORRECTED.encode()+b'")) return 1;\n    int fd=-1;')
    body=read(D/'body.inc','877ebbf1ae0ad1dbe9dd9f1ff9e3f016e3bf9b9788db7a20335e3f2c0d9c5a39')
    return pre+body+main
def material():
    host=_render()
    need(sha(host)==HOST,'host')
    return host
