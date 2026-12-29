"""Compile just the staged archive, exact restore routine and inert CPU fixture."""
from argparse import ArgumentParser
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE/"stage.py"))


def isolated_reader(files):
    text = files[G["READER"]].decode()
    start = text.index("    private func restoreVerified(")
    end = text.index("\n    /// A token callback",start)
    body = text[start:end]
    template = (HERE/"Fixture.swift.in").read_text()
    assert template.count("// RESTORE_BODY")==1 and "fit?.confirmFit" in body
    return template.replace("// RESTORE_BODY",body)


def test(parent):
    files = G["compose"](G["inventory"](parent))
    G["receipt"](files)
    with tempfile.TemporaryDirectory(dir=HERE,prefix=".cpu-") as tmp:
        root = Path(tmp)
        source = (G["ARCHIVE"],G["HEADER"],G["IO"],G["KIT"]+"ProjectStorage.swift",
                  G["KIT"]+"ProjectPlan.swift")
        for name in source:
            (root/Path(name).name).write_bytes(files[name])
        (root/"Fixture.swift").write_text(isolated_reader(files))
        env = dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=str(root/"Modules"))
        def run(*cmd):
            subprocess.run(cmd,cwd=root,check=True,env=env)
        run("clang++","-std=c++17","-Wall","-Wextra","-Werror","-c","ArchiveIO.cpp","-o","ArchiveIO.o")
        run("swiftc","-swift-version","5","-package-name","BaselineBench","-parse-as-library",
            "-module-cache-path","Modules","-import-objc-header","ArchiveIO.h","AppleArchive.swift",
            "ProjectStorage.swift","ProjectPlan.swift","Fixture.swift","ArchiveIO.o","-lc++","-o","cpu-checks")
        run("./cpu-checks",tmp)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    test(p.parse_args().parent)
