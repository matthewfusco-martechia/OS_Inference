"""Stage two isolated audit-only copies. Never write to the input pbench."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENTS = {8192:'m5extendeddiag',32704:'m5attnldiag'}
NAMES = {8192:'m5count8diag',32704:'m5count32diag'}
AC = HERE.parents[1]/'docs/prefill/project-cycle2/evidence/ac-02/data/records'
AUDITS = {8192:'a2e51b1b5f8ae6aeb2b13defb4a82ed816d28272d7b654e4f6822d6db2d8aafe',
          32704:'de343a6a55c0356687364c6323e2ff78600988b68c5871870c7a53bf162916b2'}
INPUTS = '03b9634e0c5f1e4e06e60f8a819c91e92d3769123d612bae73f14b7459c5d746'
TEMPLATE = 'dcc2bddf708829c3624748010b2cb64f3c968deef96faaca2fae61ec38a659aa'
MANIFEST = '6e857dc010e6647c9502d54ec9e440bc60a930d43bf1fbdcfb77e6efd157fdb4'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def enc(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read(p, pin=None):
    require(p.is_file() and not p.is_symlink(), 'missing regular file '+p.name)
    raw = p.read_bytes()
    require(pin is None or digest(raw)==pin, 'changed '+p.name)
    return raw


def tree(p):
    require(p.is_dir() and not p.is_symlink(), 'missing directory '+p.name)
    for file in sorted(p.rglob('*')):
        require(not file.is_symlink(), 'unexpected symlink')
        if not file.is_dir():
            yield file


def parents(root):
    resources=root.parent/'qwen/Apps/BaselineBench/.build/xcode/Build/Products/Release'
    files = {'oscilla/Command.swift':root/'oscilla/Command.swift'}
    for src in PARENTS.values():
        files['build'+src+'.sh']=root/('build'+src+'.sh')
        for p in tree(root/('source'+src)):
            files[str(p.relative_to(root))]=p
    for p in tree(root/'lib'):
        if p.suffix in ('.o','.swiftmodule'):
            files[str(p.relative_to(root))]=p
    for p in tree(root/'headers'):
        files[str(p.relative_to(root))]=p
    for bundle in resources.glob('*.bundle'):
        for p in tree(bundle):
            files['resources/'+str(p.relative_to(resources))]=p
    pins={name:digest(read(path)) for name,path in files.items()}
    require(len(pins)==105 and digest(enc(pins))==INPUTS, 'parent or dependency inventory')
    return files,pins


def once(text,old,new):
    require(text.count(old)==1, 'unexpected parent structure')
    return text.replace(old,new)


def transform(n,name,text):
    if name=='PromptReader.swift':
        anchor='        reserve(prompt.count + limit, keep: reused)'
        text=once(text,anchor,'        try ActivationCounts.only.begin(prompt, limit, kvBits, reused)\n'+anchor)
        anchor='        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths)'
        text=once(text,anchor,'        try ActivationCounts.only.completed()\n'+anchor)
        anchor='        success = true'
        text=once(text,anchor,'        try ActivationCounts.only.emit(digest, totalBytes)\n'+anchor)
        if n==8192:
            anchor='        schedule.counts[slot] += 1'
            text=once(text,anchor,'''        let censusStage = [7, 0, 9, 1, 5, 0, 0][slot % 7]
        if censusStage != 0 {
            ActivationCounts.only.sample(x, schedule.counts[slot], slot / 7, censusStage)
        }
'''+anchor)
    if n==32704 and name=='M5Unified.swift':
        anchor='                counts.projections[slot] += 1'
        text=once(text,anchor,'''                let censusStage = [0, 0, 9, 1, 5, 0, 0][i]
                if censusStage != 0 {
                    ActivationCounts.only.sample(input, start / 2044, index, censusStage)
                }
'''+anchor)
        anchor='            let post = block.post(residual)'
        text=once(text,anchor,anchor+'\n            ActivationCounts.only.sample(post, start / 2044, index, 7)')
    return text


def helper(n):
    row=json.loads(read(AC/f'audit-current-{n}-0.json',AUDITS[n]))['row']
    mode=', '.join('env["'+key+'"] == "'+value+'"' for key,value in sorted(row['settings'].items()))
    text=read(HERE/'ActivationCounts.swift.in',TEMPLATE).decode()
    for key,value in (('@N@',n),('@WIDTH@',2048 if n==8192 else 2044),
                      ('@PROMPT@',row['prompt_sha256']),('@CACHE@',row['cache_sha256']),('@MODE@',mode)):
        text=once(text,key,str(value))
    return text.encode()


def build(n,original,pins):
    parent,alias=PARENTS[n],NAMES[n]
    # Reuse compiler options and link order. All inputs and outputs live in the new slot.
    instructions=original.splitlines()
    require(len(instructions)==9 and instructions[5].startswith('opts=(')
            and instructions[6].startswith('swiftc ') and instructions[7].startswith('swiftc '),
            'build recipe')
    lines='\n'.join(instructions[5:8])
    lines=once(lines,'source'+parent+'/*.swift','source'+alias+'/*.swift')
    lines=once(lines,'opts=(-O','opts=(-module-cache-path "$bin/modules" -O')
    checks='\n'.join(v+'  '+k for k,v in sorted(pins.items()))
    return ('''#!/bin/bash
set -euo pipefail
test "$#" = 1
test "$OS_CORE_QUEUE" = 1
test "$OS_LOCAL_M5_QUEUE" = 1
parent="$(cd "$1" && pwd)"
cd "$(dirname "$0")"
cmp oscilla/Command.swift "$parent/oscilla/Command.swift"
shasum -a 256 -c - >/dev/null <<'CHECKS'
'''+checks+'''
CHECKS
bin='''+alias+'''
mkdir "$bin"
mkdir "$bin/modules"
cp -R resources/*.bundle "$bin/"
'''+lines+'\n').encode()


def prepare(root):
    files,pins=parents(root)
    copy={k:v for k,v in files.items() if k.startswith(('oscilla/','lib/','headers/','resources/'))}
    create={}
    for n,src in PARENTS.items():
        target='source'+NAMES[n]+'/'
        create[target+'ActivationCounts.swift']=helper(n)
        for k,p in files.items():
            if k.startswith('source'+src+'/'):
                create[target+p.name]=transform(n,p.name,read(p,pins[k]).decode()).encode()
    staged={k:pins[k] for k in copy}
    staged.update({k:digest(v) for k,v in create.items()})
    for n,src in PARENTS.items():
        k='build'+src+'.sh'
        create['build'+NAMES[n]+'.sh']=build(n,read(files[k],pins[k]).decode(),staged)
    staged.update({k:digest(v) for k,v in create.items()})
    manifest=enc(dict(schema=1,inputs=INPUTS,source=TEMPLATE,audits=AUDITS,files=staged))
    return copy,create,manifest


def material(root):
    copy,create,manifest=prepare(root)
    require(digest(manifest)==MANIFEST,'unexpected stage')
    return copy,create,manifest


def stage(root,out):
    root=root.resolve(strict=True)
    require(not out.exists() and not out.is_symlink() and root not in out.resolve().parents,
            'use a new destination outside pbench')
    copy,create,manifest=material(root)
    pins=json.loads(manifest)['files']
    out.mkdir(mode=0o700)
    for k,pin in pins.items():
        target=out/k
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with target.open('xb') as f:
            f.write(read(copy[k],pin) if k in copy else create[k])
    with (out/'manifest.json').open('xb') as f:
        f.write(manifest)
    return MANIFEST


def validate(receipt):
    require(type(receipt) is dict and set(receipt)=={'schema','inputs','manifest','binaries'}
            and type(receipt['schema']) is int and receipt['schema']==1
            and receipt['manifest']==MANIFEST and receipt['inputs']==INPUTS, 'receipt')
    binaries=receipt['binaries']
    require(type(binaries) is dict and set(binaries)=={'8192','32704'}
            and all(type(x) is str and len(x)==64 and x!='0'*64
                    and set(x)<=set('0123456789abcdef') for x in binaries.values())
            and len(set(binaries.values()))==2,'binary identity')
    for n in NAMES:
        reference=json.loads(read(AC/f'audit-current-{n}-0.json',AUDITS[n]))['row']['binary_sha256']
        require(reference not in binaries.values(),'unmodified binary')
    return receipt


def check(root,out):
    _,_,manifest=material(root.resolve(strict=True))
    require(read(out/'manifest.json',MANIFEST)==manifest,'manifest')
    pins=json.loads(manifest)['files']
    bins={}
    inventory={}
    require(out.is_dir() and not out.is_symlink(),'stage root')
    for entry in out.iterdir():
        if entry.name not in NAMES.values() and entry.name!='manifest.json':
            for p in tree(entry) if entry.is_dir() else [entry]:
                inventory[str(p.relative_to(out))]=digest(read(p))
    require(inventory==pins,'changed stage files')
    bundles={k[10:]:d for k,d in pins.items() if k.startswith('resources/')}
    for n,name in NAMES.items():
        folder=out/name
        require(folder.is_dir() and not folder.is_symlink(),'build directory')
        actual={str(p.relative_to(folder)):digest(read(p))
                for b in folder.glob('*.bundle') for p in tree(b)}
        require(actual==bundles,'bundle drift')
        bins[str(n)]=digest(read(folder/'oscilla'))
    return validate(dict(schema=1,manifest=MANIFEST,inputs=INPUTS,binaries=bins))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pbench',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    print(enc(check(args.pbench,args.out)).decode().strip() if args.check else stage(args.pbench,args.out))
