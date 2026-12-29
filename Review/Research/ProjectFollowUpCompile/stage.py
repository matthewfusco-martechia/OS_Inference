"""Offline-checked Release Cmlx overlay. No injection or dependency changes in place."""
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import runpy
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "ProjectFollowUpReview"
PINS = {"probe.py": "7a0a2fc7271729ff7c56cfb27760fb7694577e75e704904ec6109142c104aa3b",
        "stage.py": "de95e4a892a7806b62c144ca9e8360a0ec5f797d0295a2f5c5c2cf69f9fbb36c"}
SOURCE = "ad906f823b3c86e26f5c1f3fa79fe5a97a9af775bf2b0f552796fd1335544a1a"
DEVICE = "Source/Cmlx/mlx/mlx/backend/metal/device.cpp"
PATCHED = "42be66cd997e7d00b5c356685c31a9444773ffa3ed477cba1be137144a8d0211"
PROBE = "follow-probe"


def sha(data):
    return sha256(data).hexdigest()


for path, value in PINS.items():
    if (PARENT/path).is_symlink() or sha((PARENT/path).read_bytes()) != value:
        raise ValueError("parent drift")
F = SimpleNamespace(**runpy.run_path(str(PARENT / "probe.py")))
S = F.S
compact, digest, check, once = S.compact, S.digest, S.require, S.once


def tree(files):
    return sha(compact({k: sha(v) for k, v in files.items()}))


def public_sources():
    base = S.DEP / "mlx-swift"
    package = base / "Package.swift"
    sources = base / "Source/Cmlx"
    check(not any(p.is_symlink() for p in (base, package, base/"Source", sources)), "dependency link")
    files = {"Package.swift": package.read_bytes()}
    for p in sources.rglob("*"):
        rel = p.relative_to(base)
        if any(part.startswith(".") for part in rel.parts):
            continue
        check(not p.is_symlink(), "vendor symlink")
        if p.is_file():
            files[rel.as_posix()] = p.read_bytes()
    check(tree(files) == SOURCE, "Cmlx public file set drift")
    return files


def package(text):
    # Preserve the pinned target, exclusions, defines and language mode. No dependencies.
    head = text[:text.index("#if os(Linux)")]
    cuda = text[text.index("let noCudaCmlxExcludes"):].split("#if os(Linux)", 1)[0]
    settings = text.split("// Apple's platforms with Metal", 1)[1].split("#endif", 1)[0]
    targets = text[text.index("let cmlx = Target.target"):text.index("let package = Package")]
    local = (head + "let cudaBuildPlugins: [Target.PluginUsage] = []\n" + cuda + settings +
             targets + '''let package = Package(
    name: "mlx-swift", platforms: [.macOS(.v14)],
    products: [.library(name: "Cmlx", targets: ["Cmlx"])],
    targets: [cmlx], cxxLanguageStandard: .gnucxx20)
''')
    check(".package(" not in local and "https://" not in local and local.count("Target.target(") == 1,
          "expected a local-only library target")
    return local.encode()


def overlay(text):
    text = once(text, "namespace mlx::core::metal {",
                (HERE/"Trace.h").read_text() + "\nnamespace mlx::core::metal {")
    # Record the cache-miss paths, after the second check under the lock.
    for op, key, expr in [
        (0, "name", "load_library(device_.get(), name, path.c_str())"),
        (1, "name", "build_library_(builder(), compile_options)"),
        (2, "hash_name", "get_function_(base_name, hash_name, func_consts, mtl_lib)"),
        (3, "hash_name", "get_kernel_(hash_name, mtl_function.get(), mtl_linked_funcs.get())"),
        (5, '""', "device_->newLibrary(ns_code, options, &error)"),
    ]:
        text = once(text, expr, f"osc_follow::timed({op}, {key}, [&]{{ return {expr}; }})")
    clear = "library_kernels_.erase(it->second.get());\n    library_map_.erase(it);"
    text = once(text, clear, "osc_follow::timed(4, name, [&]{ " + clear + " return 0; });")
    kname = "const auto& kname = hash_name.empty() ? base_name : hash_name;"
    text = once(text, kname, kname + "\n  osc_follow::request(kname);")
    # Reuse the existing completion. Never keep the buffer alive beyond that callback.
    handler = "buffer_->addCompletedHandler(\n      [&error_ = error_,"
    text = once(text, handler, """auto* osc_row = osc_follow::reserve(buffer_ops_);
  buffer_->addCompletedHandler(
      [osc_row, &error_ = error_,""")
    callback = "completion = std::move(completion)](MTL::CommandBuffer* cbuf) mutable {"
    text = once(text, callback, callback + "\n        osc_follow::completed(osc_row, cbuf);")
    text = once(text, "buffer_->commit();",
                "if (osc_row) osc_row->submitted = osc_follow::tick();\n  buffer_->commit();")
    return text.encode()


def bridge(files):
    command = once(files["Command.swift"].decode(), "import OscillaCore", "import OscillaCore\nimport FollowTiming")
    start = "let start = DispatchTime.now().uptimeNanoseconds"
    command = once(command, start, start + "\n                osc_follow_turn(start)")
    end = "let json = try JSONSerialization.data(withJSONObject: output"
    command = once(command, end, '''guard let trace = osc_follow_report(),
                  var next = output["follow_up"] as? [String: Any],
                  var fields = next["phase"] as? [String: Any] else {
                throw Usage("Incomplete Metal diagnostic")
            }
            fields["metal"] = try JSONSerialization.jsonObject(with: Data(String(cString: trace).utf8))
            next["phase"] = fields
            output["follow_up"] = next
            ''' + end)
    files = dict(files, **{"Command.swift": command.encode()})
    files["headers/TraceAPI.h"] = b"""#include <stdint.h>
void osc_follow_turn(uint64_t start);
const char* osc_follow_report(void);
"""
    if "headers/module.modulemap" in files:
        files["headers/module.modulemap"] += b'module FollowTiming { header "TraceAPI.h" export * }\n'
    return files


def rendered(native, require_pin=True):
    swift = bridge(native)
    c = public_sources()
    c["Package.swift"] = package(c["Package.swift"].decode())
    c[DEVICE] = overlay(c[DEVICE].decode())
    pin = tree({**c, **{k: v for k, v in swift.items() if k != "headers/module.modulemap"}})
    if require_pin:
        check(pin == PATCHED, "rendered source drift")
    return swift, c, pin


def dry():
    files = S.render({k: (S.BENCH / "Sources" / k).read_bytes() for k in S.SOURCE})
    swift, c, pin = rendered(files, False)
    return dict(parent=SOURCE, rendered=pin, cmlx_files=len(c), swift_files=len(swift),
                source_match=pin == PATCHED, device_sha256=sha(c[DEVICE]))


def put(folder, files):
    for name, raw in files.items():
        path = folder / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        F.exclusive(path, raw)


SWIFTBUILD = Path("out/Intermediates.noindex/mlx-swift.build/Release/Cmlx-t.build/Objects-normal/arm64")


def regular(p):
    return p.is_file() and not p.is_symlink() and p.resolve() == p and p.stat().st_size > 0


def swift_objects(slot, root):
    # Check the compiler's complete arm64 link list. Never follow a path read from it.
    manifest = root / "Cmlx.LinkFileList"
    files = sorted(root.glob("*.o"))
    check(regular(manifest) and 100 <= len(files) < 1000 and
          all(regular(p) and re.fullmatch(r"[-A-Za-z0-9_+.]+\.o",p.name) for p in files)
          and set(root.rglob("*.o")) == set(files), "Swift Build object inventory")
    lines = manifest.read_text().splitlines()
    check(len(lines) == len(files) and set(lines) == set(map(str,files)), "Swift Build link inventory")
    dependencies = [p.with_suffix(".d") for p in files]
    check(all(map(regular, dependencies)), "missing object dependencies")
    # Cmlx includes three independent device.cpp units with hashed object names.
    # Require the exact instrumented translation unit in a single dependency list.
    metal = str(slot / "package" / DEVICE).replace(" ", "\\ ")
    sources = [p for p in dependencies
               if any(line.strip().removesuffix(" \\") == metal for line in p.read_text().splitlines())]
    check(len(sources)==1 and re.fullmatch(r"device-[0-9a-f]{32}\.d",sources[0].name),
          "missing or duplicated Metal device object")
    return files


def objects(slot):
    build = slot / "build"
    roots = [p for p in [*build.glob("*/release/Cmlx.build"), build / SWIFTBUILD]
             if p.exists() or p.is_symlink()]
    check(len(roots) == 1 and roots[0].is_dir() and roots[0].resolve()==roots[0],
          "expected one Release Cmlx target")
    root = roots[0]
    if root == build / SWIFTBUILD:
        files = swift_objects(slot, root)
    else:
        files = sorted(root.rglob("*.o"))
        check(100 <= len(files) < 1000 and all(map(regular,files)) and
              sum(p.as_posix().endswith("/metal/device.cpp.o") for p in files) == 1,
              "Release object set")
    return files, sha(compact({p.relative_to(root).as_posix(): digest(p) for p in files}))


def build(slot, host):
    swift, c, _ = rendered(S.staged())
    slot.mkdir(mode=0o700)
    (slot/"data").mkdir(mode=0o700)
    put(slot, swift)
    put(slot/"package", c)
    for name in S.BUNDLES:
        (slot/name).symlink_to(S.LIB/name)
    # This is a local package with no dependency graph beyond Cmlx.
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "PATH", "LANG", "DEVELOPER_DIR") if k in os.environ}
    env.update(CLANG_MODULE_CACHE_PATH=str(slot/"modules"), SWIFTPM_MODULECACHE_OVERRIDE=str(slot/"modules"))
    def guarded(argv):
        F.locked(host)
        child = subprocess.Popen(argv, cwd=slot, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            F.P.collect(child, label="disposable Release build")
        finally:
            F.P.finish(child)
        F.locked(host)
    guarded(["/usr/bin/swift", "build", "--package-path", slot/"package", "--scratch-path", slot/"build",
             "--cache-path", slot/"cache", "--config-path", slot/"config", "--security-path", slot/"security",
             "--configuration", "release", "--target", "Cmlx", "--jobs", "4", "-Xcxx", "-DNDEBUG"])
    obj, pin = objects(slot)
    listing = slot/"objects.txt"
    check(all("\n" not in str(p) and "," not in str(p) for p in [listing, *obj]), "filelist path")
    F.exclusive(listing, "".join(str(p)+"\n" for p in obj).encode())
    guarded(["/usr/bin/swiftc", "-target", "arm64-apple-macos14.0", "-parse-as-library",
             "-swift-version", "5", "-O", "-whole-module-optimization",
             "-package-name", "BaselineBench", "-module-name", "FollowProbe",
             "-module-cache-path", slot/"modules", "-I", S.LIB, "-I", slot/"headers",
             "-Xcc", "-I"+str(S.CMLX), *(slot/n for n in swift if n.endswith(".swift")),
             *(S.LIB/(n+".o") for n in S.OBJECTS if n != "Cmlx"),
             "-Xlinker", "-filelist", "-Xlinker", listing,
             "-Xlinker", "-dead_strip", "-Xlinker", "-rpath", "-Xlinker", "/usr/lib/swift", "-lc++",
             "-framework", "Foundation", "-framework", "Metal", "-framework", "Accelerate",
             "-o", slot/PROBE])
    check(objects(slot)[1] == pin, "build changed")
    return identity(slot)


def identity(slot):
    # Verify the original Release inventory and all generated sources and products.
    swift, c, _ = rendered(S.staged())
    for root, files in [(slot, swift), (slot/"package", c)]:
        for name, raw in files.items():
            path = root/name
            check(not path.is_symlink() and path.read_bytes() == raw, "source changed")
    for name in S.BUNDLES:
        check((slot/name).is_symlink() and (slot/name).resolve() == S.LIB/name, "bundle changed")
    exe = slot/PROBE
    check(exe.is_file() and not exe.is_symlink(), "missing diagnostic")
    obj, pin = objects(slot)
    return dict(exe=digest(exe), objects=pin, count=len(obj))
