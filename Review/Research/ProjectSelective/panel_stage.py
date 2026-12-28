"""Build source-only, disjoint, synthetic prompt allowlists from the frozen panel."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BINS = ("g64","k32","v32","native")
PANEL = "3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc"
SOURCES = ("43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883",
           "def915e8c48d7986ff323f83a219f578dd5d6e2ad09d96a32c78090a8b1f1e3e")
PARENTS = dict(g64="bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b",
               k32="82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637",
               v32="4d064f9b502329bedd1ddeb7804ba97f88177b327a5a9ec07b5240ab7d6e57c5",
               native="2a0a6d8671a8e833bce1a754642e88aac8de0756c5876db0dcc6d9f1acea10c5")


def digest(raw):
    return sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def manifest(confirmation):
    raw = (HERE/"panel.json").read_bytes()
    check(digest(raw)==PANEL,"reserved panel drift")
    jobs = json.loads(raw)["jobs"]
    return jobs[16:] if confirmation else jobs[:16]


def render(profile,confirmation=False):
    check(profile in BINS and type(confirmation) is bool,"unknown panel")
    paths = (HERE/"stage.py",HERE.parent/"ProjectNativeRange/stage.py")
    check(all(p.resolve()==p and digest(p.read_bytes())==pin for p,pin in zip(paths,SOURCES)),"changed stage source")
    select,native = (runpy.run_path(str(path)) for path in paths)
    host,_ = select["source"]()
    if profile=="native":
        files,raw = native["render"]()
    elif profile=="g64":
        files,raw = host["render"](64)
    else:
        files,raw = select["render"](profile)
    parent = PARENTS[profile]
    check(digest(raw)==parent,"unregistered parent stage")
    receipt = json.loads(raw)
    prompts = {f'{j["n"]}/{j["name"]}':j["prompt_sha256"] for j in manifest(confirmation)}
    check(len(prompts)==(4 if confirmation else 16) and not set(prompts.values())&set(receipt["prompts"].values()),
          "ambiguous registration")
    def lines(items):
        return "\n".join(f'        "{v}": {k.split("/")[0]},' for k,v in sorted(items.items()))
    command = host["COMMAND"]
    files[command] = select["once"](files[command].decode(),lines(receipt["prompts"]),lines(prompts)).encode()
    phase = "confirmation" if confirmation else "diagnostic"
    if profile=="native":
        domain = dict(receipt["cache_profile"],panel=PANEL,phase=phase,prompts_sha256=digest(encode(prompts)))
        scope = digest(encode(domain))
        # Bind the scope to this distinct allowlist at CLI, prefill and native decode.
        for k in (command,host["PROMPT"],host["CORE"]+"Engine.cpp"):
            files[k] = select["once"](files[k].decode(),native["SCOPE"],scope).encode()
        receipt.update(cache_profile=domain,position_scope=scope)
    receipt["generator"]["ProjectSelective/panel_stage.py"] = digest(Path(__file__).read_bytes())
    receipt.update(screen_stage=parent,panel=PANEL,phase=phase,profile=profile,prompts=prompts,
                   output=host["hashes"](files))
    return files,encode(receipt)


def stage(profile,confirmation,out):
    files,receipt = render(profile,confirmation)
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve()==out,
              "choose a fresh stage under .build")
        out.mkdir(parents=True,mode=0o700)
        for name,raw in {**files,"stage.json":receipt}.items():
            path = out/name
            path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                f.write(raw)
    return digest(receipt)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("profile",choices=BINS)
    p.add_argument("--confirmation",action="store_true")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    print(stage(args.profile,args.confirmation,args.out))
