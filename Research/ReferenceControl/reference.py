"""Offline, in-memory sources and arithmetic checks. No CLI, queue or launch authority."""
from hashlib import sha256
from pathlib import Path
import runpy,struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CONTROL='cc1e2062cdc18272974f6470f3ce9cb6decb481cd655f248d65b2638ccbc8dca'
QUERY='883bc144caad5b6a015f5b230925a175f46de32bb66a32f18525a2b738c927f9'
INPUT='a601ba8d687c187779b9f603b0caaacd67e1a2cce864ad8093e2bdf4fe673089'
IDEAL='98908b422262da831a62e32a526d83c6fb2bbde9a6f7e598d1851029f4112fa3'
HOST='2cade012aff62a84fa83c8b9b0e5c91bc61a20ed3494957fb5861b562b69db4f'
PINS={'RelayRoles/fixture.hpp':'56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84',
      'RelayRoles/roles.mm':'7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211',
      'RelayRoles/control.py':'f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c',
      'QueryTile/tile.py':QUERY}

def need(ok,why):
    if not ok:raise ValueError(why)

def sha(data):return sha256(data).hexdigest()

ORACLE_SOURCE='6b1258e6fdd86f7bd2f6cc80346603d7fa10e2eb2b127f4b18e3167e05b25982'
WIDE='5829e10dbb0c78101040e8794154bf93e3bd27f30e4d46b027369078ebdfe368'
X='c0131966d5af580bb988b8beeba143a7e390e8f83e442eb9652c76bc016f7bd6'
W='3bda0a2db2c2f15b93a1ea912ed0a1530e6f98a3358d6458910be9c22cd5d1f5'

def nbytes(k):
    need(type(k) is int and k in (16,5120),'shape')
    return (k//16)*2048

def checked(root,name):
    path=root/'Research'/name
    raw=path.read_bytes()
    need(path.resolve()==path and sha(raw)==PINS[name],'source drift '+name)
    return raw

def fixture(k,root=ROOT):
    """Identical 1536-byte stdin for both shapes. The oracle stays outside the child."""
    size=nbytes(k)
    checked(root,'RelayRoles/fixture.hpp')
    checked(root,'QueryTile/tile.py')
    q=runpy.run_path(str(root/'Research/QueryTile/tile.py'))
    raw=q['original_tile']()
    first,_=q['scalar'](raw)
    need(sha(raw)==INPUT and sha(first)==IDEAL,'fixture drift')
    if k==16:return raw,first
    path=HERE/'oracle.py'
    need(path.resolve()==path and sha(path.read_bytes())==ORACLE_SOURCE,'oracle drift')
    o=runpy.run_path(str(path))
    x,w=o['operands']()
    a,b=o['wire'](x,w)
    need(sha(a)==X and sha(b)==W,'wide input')
    planes,_,_=o['exact_planes'](x,w)
    need(len(planes)==size and planes[:2048]==first and sha(planes)==WIDE,'wide oracle')
    return raw,planes

def assemble(template,root=ROOT):
    role=checked(root,'RelayRoles/roles.mm').split(b'static int run(',1)[0]
    fixture_h=checked(root,'RelayRoles/fixture.hpp').removeprefix(b'#pragma once\n')
    bindings=role.replace(b'#include "fixture.hpp"',fixture_h)
    host=template.replace(b'// @ROLE_BINDINGS',bindings)
    for token,pin in ((b'@TILE_SHA@',INPUT),(b'@X_SHA@',X),(b'@W_SHA@',W)):
        need(host.count(token)==1,'digest placeholder')
        host=host.replace(token,','.join(str(b) for b in bytes.fromhex(pin)).encode())
    return host

def sources(root=ROOT):
    """Return immutable capture.mm and control.metal bytes. Never write or build."""
    checked(root,'RelayRoles/control.py')
    metal=runpy.run_path(str(root/'Research/RelayRoles/control.py'))['source']().encode()
    host=assemble((HERE/'host.mm.in').read_bytes(),root)
    need(sha(metal)==CONTROL and sha(host)==HOST,'source identity')
    return host,metal

def arithmetic(k,raw,ideal):
    """Independent arithmetic only. The owner retains the complete raw prefix stream."""
    size=nbytes(k)
    need(type(raw) is type(ideal) is bytes and len(raw)==len(ideal)==size and
         sha(ideal)==(IDEAL if k==16 else WIDE),'block')
    first=None
    bad=invalid=0
    for i,((got,),(gold,)) in enumerate(zip(struct.iter_unpack('<I',raw),
                                           struct.iter_unpack('<I',ideal),strict=True)):
        if got&0x7f800000==0x7f800000:invalid+=1
        if got!=gold:
            bad+=1
            if first is None:
                panel,offset=divmod(i,512)
                first=dict(panel=panel,k_start=16*panel,row=offset//32,column=offset%32,
                           captured=f'{got:08x}',expected=f'{gold:08x}')
    return dict(k=k,sha256=sha(raw),words=size//4,finite=invalid==0,exact=bad==invalid==0,
                different_words=bad,nonfinite_words=invalid,first=first)

def require_previous(k,previous,verified_sha):
    """Only a sequence check. verified_sha must come from an independent K16 custody review."""
    nbytes(k)
    if k==16:
        need(previous is None and verified_sha is None,'unexpected predecessor')
        return
    need(type(previous) is bytes and type(verified_sha) is str and verified_sha==sha(previous),'K16 custody')
    need(len(previous)==2048 and verified_sha==IDEAL,'K16 arithmetic')
