"""Compare compiled source inputs with the reviewed project-only pilot when research flags are off."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import difflib
import json
import os
import re
import subprocess
import tempfile

BASE = "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b"
COMBINED = "17f588fd5390862e688b91859d83eeaf2ef7096e"
READER = "Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift"
SOURCES = {READER, *("Sources/OscillaEngine/"+p for p in ("Backend.hpp","Engine.cpp","ProjectPrefix.cpp"))}
FLAGS = ("OS_PROJECT_COMBINED","OS_PROJECT_LIVE","OS_PROJECT_DYNAMIC","OS_PROJECT_WARM","OS_PROJECT_BOUNDARIES",
         "OS_PROJECT_SERVICE","OS_PROJECT_VETO")
DYNAMIC_HEADER = "Sources/OscillaEngine/DynamicDecode.hpp"
VETO_HEADER = "Sources/OscillaEngine/BeforeCommit.hpp"
METAL_BACKEND = "Sources/OscillaEngine/Metal/MetalBackend.mm"


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def git(repo,*args,env=None):
    return subprocess.check_output(["git","-C",str(repo),*args],env=env)


def without_experiment(text):
    """Drop only the explicit guards. An unknown nested condition is rejected."""
    output,stack = [],[]
    for line in text.splitlines(keepends=True):
        token = line.strip()
        match = re.fullmatch(r"#(if|ifdef|ifndef)\s+(OS_PROJECT_\w+)",token)
        if match and match[2] in FLAGS:
            stack.append((match[1]=="ifndef",False))
        elif stack and token=="#else":
            check(not stack[-1][1],"repeated else")
            stack[-1] = (not stack[-1][0],True)
        elif stack and token=="#endif":
            stack.pop()
        elif stack and token.startswith(("#if","#elif","#else","#endif")):
            raise ValueError("ambiguous conditional")
        elif all(visible for visible,_ in stack):
            output.append(line)
    check(not stack,"unterminated research guard")
    return "".join(output)


def normalize(relative,raw):
    if relative==VETO_HEADER:
        # This single nested check is an error directive inside an inactive outer guard.
        outer = b"#pragma once\n\n#ifdef OS_PROJECT_VETO\n"
        guard = (b"#if !defined(OS_PROJECT_WARM) || !defined(OS_PROJECT_DYNAMIC)\n"
                 b"#error OS_PROJECT_VETO requires the private warmed dynamic decoder\n#endif\n")
        check(raw.startswith(outer+guard),"unexpected prerequisite block")
        raw = outer + raw[len(outer+guard):]
    stripped = without_experiment(raw.decode("utf-8"))
    check(not any(flag in stripped for flag in FLAGS),"unguarded experiment symbol")
    substitutions = []
    if relative==READER:
        for name,src,dst in (
            ("private typealias","private typealias ProjectService = (Int) -> ProjectChat?\n",""),
            ("private signature","serviceChat: ProjectService?, paused: UInt64 = 0,",
             "serviceChat: ((Int) -> ProjectChat?)?, paused: UInt64 = 0,"),
            ("constant binding","        let nativeLimit = limit\n",""),
            ("unchanged native limit","UInt32(tail.capacity), first, UInt32(nativeLimit),",
             "UInt32(tail.capacity), first, UInt32(limit),")):
            if src in stripped:
                check(stripped.count(src)==1,"unexpected "+name)
                substitutions.append(name)
                stripped = stripped.replace(src,dst)
        check(not substitutions or len(substitutions)==4,"incomplete experiment removal")
        guard = "        let accepted = osc_project_budget(&input, &budget)\n        guard accepted else {"
        if guard in stripped:
            check(stripped.count(guard)==1 and len(substitutions)==4,"unreviewed admission check")
            stripped = stripped.replace(guard,"        guard osc_project_budget(&input, &budget) else {")
            substitutions.append("local Boolean binding immediately before guard")
    # Compare every nonblank source line. Whitespace within source lines remains significant.
    cleaned = "".join(line for line in stripped.splitlines(keepends=True) if line.strip())
    return cleaned,substitutions


def analyze(repo,target):
    check(re.fullmatch("[a-f0-9]{40}",target),"full revision required")
    git(repo,"merge-base","--is-ancestor",BASE,target)
    git(repo,"diff","--check",BASE,target)
    delta = git(repo,"diff","--no-renames","--name-only","-z",BASE,target).decode().strip("\0").split("\0")
    changed = {p for p in delta if not p.startswith(("Research/ProjectSession/","Research/ProjectPacked/","Research/ProjectPrefixAttention/","tests/project/")) and
               p!="scripts/project/build.sh"}
    check(changed in (SOURCES,SOURCES|{DYNAMIC_HEADER},SOURCES|{DYNAMIC_HEADER,VETO_HEADER,METAL_BACKEND}),
          "unreviewed normal build files "+str(changed^SOURCES))
    records = {}
    for name in sorted(changed):
        new = git(repo,"show",target+":"+name)
        if name in (DYNAMIC_HEADER,VETO_HEADER):
            check(not git(repo,"ls-tree",BASE,"--",name),"header already present")
            body,substitutions = normalize(name,new)
            check(body=="#pragma once\n" and not substitutions,"unguarded resume header")
            records[name] = dict(before=None,after=digest(new),ordinary_source=digest(body.encode()),
                                 reads_as_same_after=["added guarded header, only pragma once outside guard"])
            continue
        raw = git(repo,"show",BASE+":"+name)
        old,_ = normalize(name,raw)
        now,substitutions = normalize(name,new)
        check(old==now,name+"\n"+"".join(difflib.unified_diff(old.splitlines(True),now.splitlines(True)))[:900])
        records[name] = dict(before=digest(raw),after=digest(new),ordinary_source=digest(now.encode()),
                             reads_as_same_after=substitutions)
    return dict(base=BASE,target=target,changed=delta,compared=records,
                scope="Source comparison after removing research guards, blank lines and the recorded equivalent "
                      "Swift declarations or uses. Does not establish compiler or device parity.")


def verify_patch(repo,base,target,path):
    check(re.fullmatch("[a-f0-9]{40}",base) and re.fullmatch("[a-f0-9]{40}",target),"full IDs")
    data = path.read_bytes()
    check(data == git(repo,"diff","--no-ext-diff","--full-index","--binary",base,target),
          "wrong delta")
    # Construct a temporary staging area. Never touch the checkout or its index.
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
        git(repo,"read-tree",base,env=env)
        for check_only in (True,False):
            git(repo,"apply","--cached",*(["--check"] if check_only else []),
                "--whitespace=error",str(path.resolve()),env=env)
        git(repo,"diff","--cached","--exit-code",target,env=env)
    return dict(base=base,target=target,sha256=digest(data),bytes=len(data),recreates_target=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("--revision",default=COMBINED)
    p.add_argument("--verify-patch",type=Path)
    args = p.parse_args()
    report = analyze(args.repo,args.revision)
    if args.verify_patch:
        report["patch"] = verify_patch(args.repo,BASE,args.revision,args.verify_patch)
    print(json.dumps(report,indent=2,sort_keys=True))
