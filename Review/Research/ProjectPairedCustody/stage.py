"""In-memory successor to the frozen paired probe. No build or launch here."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = "713e4404e68f688e91c557c9d83c8e02d39b5ae7eefaeb0e0a6c2e2cac213398"
PRIOR_STAGE = "9b6c8f1fcf08752cead6ba46c8b6af9e66669562cd7307e654f106f55d3a8f0c"
PRIOR_SOURCE = "2c0b3f5887c7d299d81ca91a7d003da88f255ffa10340b349eb9284d612d0e59"
OWNERS = "689b663a509d18009af2c28a8e093c753f65cbd595aa4a7ac67d8980e30ea8ee"
FIT = "docs/prefill/project-cycle2/evidence/fit-8192-01/data/plan.json"
FIT_PIN = "44c618b627e7d9c1dfda161a2c3c0a5664e24c44d5123be9792031c674730bbe"
RELEASE = "322c7186e8e97793b08a15c0334066ad659a7c46b63793a18cc44d05f6fbe6d0"
# Canonical manifest excluding only the generator's self hash, checked separately.
PAYLOAD = "d3e7ef866450fcf95a4491b10bc6b2947fad13571d4a983117258e82b9f1002d"

host_path = HERE.parent/"ProjectPairedHost/stage.py"
if host_path.resolve(strict=True) != host_path or sha256(host_path.read_bytes()).hexdigest() != HOST:
    raise ValueError("wrong paired host")
H = runpy.run_path(str(host_path))
C, R, P, BIN, OBJECTS = (H[k] for k in ("C", "R", "P", "BIN", "OBJECTS"))
commands, mock, need, read, digest, encode, once = (
    H[k] for k in ("commands", "mock", "need", "read", "digest", "encode", "once"))
CPP, READER, RECEIPT = H["CORE"]+"Host.cpp", H["KIT"]+"ProjectReader.swift", H["RECEIPT"]


def release_reference(root=ROOT):
    """Only the published object digests. No Xcode checkout required."""
    release = json.loads(read(Path(root).resolve(strict=True)/FIT,FIT_PIN))["build"]["release"]
    need(set(release)==set(R["RELEASE"]) and digest(encode(release))==RELEASE, "Release reference")
    return release


def native(text):
    text = once(text, "constexpr unsigned before = 2069, pitch = 2560;", """constexpr unsigned before = 2069, pitch = 2560;
constexpr uint8_t poison(unsigned slot, bool reverse) {
    return static_cast<uint8_t>((0x6au + slot) ^ (reverse ? 0xffu : 0u));
}
static_assert((poison(0,false) ^ poison(0,true)) == 255 &&
              (poison(1,false) ^ poison(1,true)) == 255, "orders must differ in every bit");""")
    text = once(text, "0x6a+s,size-active", "poison(s,c.request.reverse),size-active")
    text = once(text, "    const size_t pad=active+", """    const auto marker=poison(s,c.request.reverse);
    const size_t pad=active+""")
    return once(text, "[s](uint8_t v){ return v==0x6a+s; }", "[marker](uint8_t v){ return v==marker; }")


def reader(text):
    owners = read(HERE/"Owners.swift.in",OWNERS).decode()
    text = once(text,"private final class PairedActor {", owners+"""
private final class PairedActor {
    var custody: (() throws -> Void)?""")
    text = once(text,"do { try lease.requireActive(owner: lease.scope); return true }",
                """do {
            try lease.requireActive(owner: lease.scope)
            try custody?()
            return true
        }""")
    # Latch A before B can replace anything. Scope each check to the actual
    # reader lock, then keep the original lock across the complete native step.
    text = once(text, "        var hashes = [String]()", """        var hashes = [String]()
        var prior = [PairOwnerSnapshot]()
        var originalMapping: ProjectMapping?""")
    text = once(text, "            hashes.append(sha)", """            hashes.append(sha)
            do {
                try enter(owner)
                defer { lane.unlock() }
                guard let map = project, map.owner === handle, map.scope.utf8.elementsEqual(owner.utf8),
                      branches.count == s + 1, let old = branches[s] else {
                    throw ProjectAccessError.mismatched
                }
                if s == 0 { originalMapping = map }
                try phCheck(map === originalMapping)
                prior.append(try PairOwnerSnapshot(old))
                for j in prior.indices { try prior[j].verify(branches[j]) }
            }""")
    text = once(text, "        var prepared = [ProjectBranch]()", """        var prepared = [ProjectBranch]()
        var candidates = [PairOwnerSnapshot]()
        func verifyCustody() throws {
            guard let currentGrant = self.authorization, currentGrant === lease else {
                throw ProjectAccessError.mismatched
            }
            try phCheck(self.project === p && p === originalMapping && p.owner === self.handle &&
                        p.scope.utf8.elementsEqual(self.owner.utf8) && !self.revoked &&
                        self.branches.count == 2 && prior.count == 2 && candidates.count == prepared.count)
            for j in prior.indices { try prior[j].verify(self.branches[j]) }
            for j in candidates.indices { try candidates[j].verify(prepared[j]) }
        }
        try verifyCustody()""")
    text = once(text, "            prepared.append(b)", """            prepared.append(b)
            candidates.append(try PairOwnerSnapshot(b))
            try verifyCustody()""")
    text = once(text, "        let context = Unmanaged.passUnretained(actor).toOpaque()", """        try PairOwnerSnapshot.checkPrivate(prior + candidates)
        actor.custody = verifyCustody
        defer { actor.custody = nil }
        let context = Unmanaged.passUnretained(actor).toOpaque()""")
    text = once(text,"        var r = OscHostReceipt()", """        try verifyCustody()
        var r = OscHostReceipt()""")
    # The existing actor validity checks include submit, delivery and the
    # check after draining. Keep one explicit final check after all unmaps.
    return once(text, "        try phCheck(unmapped == 480 && actor.valid())", """        try phCheck(unmapped == 480 && actor.valid())
        try verifyCustody()""")


def compose(root=ROOT):
    files, parent = H["compose"](root)
    need(digest(encode(parent))==PRIOR_STAGE and P["inventory"](files)==PRIOR_SOURCE,
         "wrong rendered paired host")
    release_reference(root)
    files[CPP] = native(files[CPP].decode()).encode()
    files[READER] = reader(files[READER].decode()).encode()
    files[RECEIPT] = once(files[RECEIPT].decode(),'    if when=="before":',
        f'''    require(stage["release_sha256"] == "{RELEASE}" and
            digest(encode(inputs["release"])) == stage["release_sha256"], "unreviewed Release objects")
    if when=="before":''').encode()
    metadata = dict(parent,
        stage=digest(read(HERE/"stage.py")),prior_host=HOST,prior_stage=PRIOR_STAGE,prior_source=PRIOR_SOURCE,
        release_sha256=RELEASE,release_plan=FIT_PIN,owners=OWNERS,
        generated=P["inventory"](files),files={name:digest(raw) for name,raw in files.items()})
    validate_stage(metadata)
    return files, metadata


def validate_stage(stage):
    need(type(stage) is dict and stage.get("stage")==digest(read(HERE/"stage.py"))
         and digest(encode({k:v for k,v in stage.items() if k!="stage"}))==PAYLOAD,
         "wrong custody stage")


def validate_build(doc,stage):
    validate_stage(stage)
    need(type(doc) is dict,"build receipt")
    H["validate_build"](doc,stage)
    need(digest(encode(doc["release"]))==RELEASE,"unreviewed Release objects")
    return doc


def _bind(fn,**bindings):
    # Reuse the pinned host functions without changing their globals, source
    # files, or behavior for the original experiment.
    return FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__,fn.__defaults__)


check = _bind(H["check"], compose=compose)
stage = _bind(H["stage"], compose=compose, check=check)
build_receipt = _bind(H["build_receipt"], check=check, validate_build=validate_build)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--xcode", type=Path)
    args = parser.parse_args()
    if args.xcode:
        need(args.out and args.check, "--xcode requires --check --out")
        result = build_receipt(args.root,args.out,args.xcode)
    elif args.check:
        need(args.out, "--check requires --out")
        result = check(args.root,args.out)
    else:
        result = stage(args.root,args.out) if args.out else compose(args.root)[1]
    print(encode(result).decode(),end="")
