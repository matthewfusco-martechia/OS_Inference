"""Path-free before/after build checks for the isolated serial research binary."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

RELEASE = tuple(name+".o" for name in (
    "Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities Jinja "
    "MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
    "RealModule Tokenizers _NumericsShims yyjson").split())
OBJECTS = ("ArchiveIO.cpp.o","Checkpoint.mm.o","Engine.cpp.o","MetalBackend.mm.o",
           "ProjectBudget.cpp.o","ProjectPrefix.cpp.o")
BIN = Path(".build/project/fit")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def valid(v):
    return type(v) is str and v!="0"*64 and re.fullmatch("[a-f0-9]{64}",v)


def validate(obj,stage):
    require(type(obj) is dict and set(obj)=={"schema","stage_sha256","binary","objects","release",
                                           "release_rechecked"},"wrong receipt fields")
    require(type(obj["schema"]) is int and obj["schema"]==1 and obj["release_rechecked"] is True
            and obj["stage_sha256"]==digest(encode(stage)) and valid(obj["binary"]),"wrong build binding")
    for key,names in (("objects",OBJECTS),("release",RELEASE)):
        items = obj[key]
        require(type(items) is dict and set(items)==set(names) and all(valid(v) for v in items.values()),
                "incomplete object inventory")
    return obj


def file_hash(path):
    def stamp(info):
        require(stat.S_ISREG(info.st_mode) and info.st_size>0,"missing build object")
        return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns
    h = sha256()
    with path.open("rb") as f:
        before = stamp(os.fstat(f.fileno()))
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
        require(before==stamp(os.fstat(f.fileno()))==stamp(path.stat()),"changed build object")
    return h.hexdigest()


def outputs(root):
    directory = root/BIN
    require(directory.resolve()==directory and
            {p.name for p in directory.glob("*.o")}==set(OBJECTS),"wrong native objects")
    files = [directory/name for name in (*OBJECTS,"project-probe")]
    require(all(not path.is_symlink() for path in files),"linked binary")
    return dict(binary=file_hash(files[-1]),objects={p.name:file_hash(p) for p in files[:-1]})


def release(xcode):
    directory = Path(xcode)/"Build/Products/Release"
    return {name:file_hash(directory/name) for name in RELEASE}


def snapshot(root,xcode,when):
    raw_stage = (root/"stage.json").read_bytes()
    stage = json.loads(raw_stage)
    require(encode(stage)==raw_stage,"bad source receipt")
    before = root/BIN/"release-before.json"
    dest = root/"build-inputs.json"
    require(not dest.exists(),"build receipt already exists")
    inputs = dict(stage_sha256=digest(raw_stage),release=release(xcode))
    if when=="before":
        with before.open("xb") as out:
            out.write(encode(inputs))
        return
    require(when=="after" and before.read_bytes()==encode(inputs),"Release inputs or stage changed")
    report = dict(schema=1,**inputs,**outputs(root),release_rechecked=True)
    validate(report,stage)
    with dest.open("xb") as out:
        out.write(encode(report))


if __name__=="__main__":
    snapshot(Path.cwd(),sys.argv[1],sys.argv[2])
