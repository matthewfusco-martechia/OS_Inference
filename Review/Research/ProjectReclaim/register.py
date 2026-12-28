"""Freeze one pre-tail cache-pool comparison before any command is launched."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPERS = "be78b9e11e564db53ad6c78e78b11119b989bf65c4778d0d69567ca9ed273fd2"
DEPS = ("ceiling","support","workload","verify","report","chat","registration")
REVISION = "efa1dcd4d00c8af2f9ccfa1b50b32c076615f8b4"
LEGACY = "6a139168ccec838f8b80764e91d7fc831c51ee1b"
OLD_BINARY = "46ce0b8f8d9dfcd2ac282e17e395c39c0f41263675e5ceb371dbd103ddc98d13"
OLD = {
    8192: {"plan.json":"08ac56cdb1add7a17f028f18c2106498eefe2ae38944b6c247c6c168f467b1db",
           "results.jsonl":"8df6e048eebd50732eadacca0113efb7618574bcf50eec568e5f568030f3d20f",
           "8192-ceiling-00.trace.json":"9839182e94329fc0396eb938e42b88275c63842fa978b1e796cd225ec4918ba2"},
    32704: {"plan.json":"6a6d2ea9a859c00bf9c4378e3c43c1845708abea68af74653c86acc94267ada6",
            "results.jsonl":"75165d465d4376af6981ff7dda82ab0ccc1bfb693410c07eb4ee3231f36f935d",
            "32704-ceiling-00.trace.json":"5ecf355d1563db8c2e068229c5f247e9531cd5247d3de435a27ad1c91a0f0dba"},
}
MATCHES = {8192:[2048,4096,2048],32704:[16352,14308]}
EDIT_MATCHES = {8192:[2048,4096,4096],32704:[14308,16352,16352]}
LIMIT = 12 << 30
OLD_PEAK = 13472418912


class Invalid(ValueError):
    pass


def check(ok,reason):
    if not ok:
        raise Invalid(reason)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def pretty(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def helpers(repo):
    root = repo.resolve(strict=True)/"scripts"
    hashes = {}
    for name in DEPS:
        rel = f"project/{name}.py"
        path = root/rel
        check(path.resolve(strict=True)==path and path.is_file(),"unsafe script path")
        hashes[rel] = digest(path.read_bytes())
    check(digest(encode(hashes)[:-1])==HELPERS,"unregistered ceiling dependencies")
    return runpy.run_path(str(root/"project/ceiling.py"))


def plan(lib,n,binary):
    check(type(n) is int and n in OLD and type(binary) is str and re.fullmatch("[a-f0-9]{64}",binary)
          and binary not in (OLD_BINARY,"0"*64),"length or executable digest")
    reg = lib["reg"]
    sidecar = reg["encode"](reg["registration"](binary))
    classic = lib["classic"]
    phases = {}
    for name in ("controls","edits","ceiling"):
        obj = dict(platform=classic["HOST"],binary_sha256=binary,driver_sha256=classic["DRIVER"],size=n,
                   phase=name,manifest_sha256=classic["verify"]["MANIFEST_PIN"],model=reg["PROFILE"],
                   schedule=classic["PHASES"][name],cache_policy="warm files, new process for each command")
        phases[name] = digest(pretty(obj))
    check(phases["ceiling"]==lib["trial_pin"](binary,n) and
          OLD[n]["plan.json"]==lib["trial_pin"](OLD_BINARY,n),"ceiling plan mismatch")
    modes = ["baseline","clear"] if n==8192 else ["baseline","clear","clear","baseline"]
    runs = [dict(name=k,mode="baseline") for k in ("controls","edits")]
    runs.extend(dict(name=f"{i:02}",mode=m) for i,m in enumerate(modes))
    spec = dict(schema=1,n=n,source=REVISION,registrar=digest(Path(__file__).read_bytes()),
                helpers=HELPERS,binary_sha256=binary,sidecar_sha256=digest(sidecar),phases=phases,runs=runs,
                reference=dict(source=LEGACY,binary_sha256=OLD_BINARY,files=OLD[n]),
                ceiling_matches=MATCHES[n],shared_edit_matches=EDIT_MATCHES[n],slot_release_request=8,
                old_long_peak_bytes=OLD_PEAK,strict_limit_bytes=LIMIT,needed_bytes=OLD_PEAK-LIMIT+1,
                pair_indices=[[0,1]] if n==8192 else [[0,1],[3,2]],
                qualification="Require exact outputs, active states, decisions, reference and trigger coverage. "
                "Require lower sampled whole-process and dropchat/edit_before peaks in both paired directions, "
                "every clear peak below 12 GiB, AC, zero swaps and complete sampling. The 8K pair is diagnostic.",
                mechanism="Separate capacity check only. Require the old excess plus one byte available in both "
                "arms at the pre-tail point and released by clear in both pairs. Verify stable active counts, "
                "baseline pool unchanged, and empty pools after clears. No causal or release claim.")
    return spec,sidecar


def register(root,n,binary,sidecar=None,repo=ROOT):
    spec,raw = plan(helpers(repo),n,binary)
    if sidecar is not None:
        check(sidecar.read_bytes()==raw,"wrong sidecar")
    root.mkdir(parents=True,mode=0o700,exist_ok=True)
    check(not root.is_symlink() and not any(root.iterdir()),"expected empty experiment folder")
    for name,data in (("registration.json",raw),("plan.json",encode(spec))):
        with (root/name).open("xb") as f:
            f.write(data)
    return dict(pin=digest(encode(spec)),ceiling_pin=spec["phases"]["ceiling"],
                sidecar_sha256=digest(raw),runs=spec["runs"])


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["init"])
    p.add_argument("root",type=Path)
    p.add_argument("--n",type=int,choices=tuple(OLD),required=True)
    p.add_argument("--binary-sha256",required=True)
    p.add_argument("--sidecar",type=Path)
    p.add_argument("--repo",type=Path,default=ROOT)
    a = p.parse_args()
    os.umask(0o077)
    try:
        print(json.dumps(register(a.root,a.n,a.binary_sha256,a.sidecar,a.repo)))
    except Exception as exc:
        raise SystemExit(str(exc) if isinstance(exc,Invalid) else "Registration failed") from None
