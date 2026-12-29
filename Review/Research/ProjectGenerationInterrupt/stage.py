"""32K G64 research overlay. With no --out, only hash in-memory source."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent / "ProjectChatHandoff/stage.py"
if HELPER.resolve() != HELPER or sha256(HELPER.read_bytes()).hexdigest() != "b961dc776edf72f195841d134873c7e40dd7619f33797101a3bdb4fda5777796":
    raise ValueError("source inventory helper changed")
H = runpy.run_path(str(HELPER))
BASE, REVISION, CORE, HOST, BUILD, tree, inventory, check, V = (
    H[k] for k in ("BASE","REVISION","CORE","HOST","BUILD","tree","inventory","check","V"))
SOURCE = "897c7273006a5a5c6f55db9f599d7b0b3c2e16d9bb8db608e97608c86eb7ac8f"


def transform(parent):
    check(tree(parent) == BASE, "expected corrected sender 56630cc")
    files = parent.copy()

    def patch(name, old, new):
        s = files[name].decode()
        check(s.count(old) == 1, "unexpected source in " + name)
        files[name] = s.replace(old, new).encode()

    patch(BUILD, "umask 077", '''umask 077
[[ "$#" == 3 && "$2" == interrupt && "$3" == veto ]] || exit 64''')
    patch(HOST+"WarmControl.swift", 'Data("PROJECT_VETO ".utf8)',
          'Data("PROJECT_GENERATION_INTERRUPT ".utf8)')
    v = HOST+"VetoControl.swift"
    patch(v, '["8192","32704"].contains(args[2])', 'args[2] == "32704"')
    patch(v, 'let choice = env["OS_PROJECT_VETO"]',
          'env["OS_PROJECT_VETO"] == nil, let choice = env["OS_PROJECT_GENERATION_INTERRUPT"]')
    patch(v, 'case old, recheck', 'case old, cut')
    patch(v, 'arm == .recheck', 'arm == .cut')
    patch(v, '            entry[s.discarded == 0', '''            guard s.published <= 1, s.published + s.discarded == 1,
                  s.layers == 40 || (s.layers == 8 && s.discarded == 1 && s.layer8_ns == s.encoded_ns)
            else { throw LiveError.boundary }
            entry["layers"] = s.layers
            entry["published"] = s.published == 1
            if s.layer8_ns != 0 { entry["layer8_ns"] = s.layer8_ns }
            entry[s.discarded == 0''')
    patch(HOST+"WarmRing.h", "    uint32_t ordinal, step,", """    uint64_t layer8_ns;
    uint32_t layers, published;
    uint32_t ordinal, step,""")

    # The probe compiler defines all three research flags. Bound selection
    # before opening a dynamic generation segment on this disposable target.
    patch(CORE+"Engine.cpp", "        auto begin = [&](uint32_t anchor) { gpu.begin(kv, capacity, anchor, true, &prefix); };",
          '''        require(count == 32704 && limit == 64 && prefix.length == 30660 &&
                prefix.capacity == 30720 && capacity == 2560 && kvCount == 240 &&
                c.hidden == 5120 && c.intermediate == 17408 && c.heads == 40 &&
                c.kv_heads == 8 && c.layers == 40 && c.yarn_factor == 4.0f,
                "Unsupported interrupt profile");
        auto begin = [&](uint32_t anchor) { gpu.begin(kv, capacity, anchor, true, &prefix); };''')
    guard = CORE+"BeforeCommit.hpp"
    patch(guard, "// The backend invokes this exactly once after encoding and before submission.",
          "// An eligible encoding has one early hint, then a final gate only if still needed.")
    patch(guard, "    bool discard(bool unqueued, bool idle) {", '''    bool interrupt(bool unqueued, bool idle) {
        if (!unqueued || !idle || !hint || !record.step || record.step >= 63 ||
            record.step + 1 != record.ordinal || record.resumed || record.layer8_ns ||
            record.encoded_ns || record.rechecked || record.discarded || record.published)
            throw std::logic_error("Invalid in-encoder interrupt");
        record.layer8_ns = clock();
        if (!hint(context, record.ordinal)) return false;
        record.encoded_ns = record.layer8_ns; // last dispatch encoded, prior to hint
        record.rechecked = record.discarded = 1;
        return true;
    }

    bool discard(bool unqueued, bool idle) {''')
    patch(guard, "        committed == bool(attempt.discarded))", """        bool(attempt.layer8_ns) != bool(recheck && step) ||
        (attempt.layers != 40 && (attempt.layers != 8 || !attempt.layer8_ns ||
             attempt.layer8_ns != attempt.encoded_ns || committed)) ||
        committed != bool(attempt.published) || committed == bool(attempt.discarded))""")
    metal = CORE+"Metal/MetalBackend.mm"
    # setBuffer records a resource and offset. No setBytes or eager read of the
    # ring. Both research arms publish parameters only on the committing path.
    patch(metal, """        auto *p = reinterpret_cast<Params *>((char *)parameters.contents + 256*s);
        *p = defaults;""", """        auto *slot = reinterpret_cast<Params *>((char *)parameters.contents + 256*s);
#ifdef OS_PROJECT_VETO
        if (check && check->hint) {
            require([device.name isEqualToString:@"Apple M5 Pro"] && packedCache &&
                    defaults.prefix == 30660 && defaults.pitch == 30720 &&
                    defaults.capacity == 2560 && cache.size() == 240 && projectCache.size() == 240 &&
                    position == 32704 + step && step < 63 && c.layers == 40,
                    "Unsupported generation window");
            for (auto& active : commands) require(!active, "Occupied interrupt ring");
        }
        Params draft;
        auto *p = check ? &draft : slot;
#else
        auto *p = slot;
#endif
        *p = defaults;""")
    after = "            residual(h,r2,last ? finalNorm : layers[i+1].input,x,last ? xf : xn);"
    patch(metal, after, after+'''
#ifdef OS_PROJECT_VETO
            // No hint on ordinary private generation, first seed, depth two or resume.
            if (i == 7 && check && check->hint && step) {
                bool idle = true;
                for (auto& active : commands) if (active) idle = false;
                if (check->interrupt(cb.status == MTLCommandBufferStatusNotEnqueued, idle)) {
                    [enc endEncoding];
                    require(cb.status == MTLCommandBufferStatusNotEnqueued,
                            "Unexpected enqueue during interrupt");
                    for (auto& active : commands) require(!active, "Interrupt ring changed");
                    check->record.layers = i + 1;
                    return false;
                }
            }
#endif''')
    patch(metal, """            if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))
                return false;""", """            check->record.layers = c.layers;
            if (check->discard(cb.status == MTLCommandBufferStatusNotEnqueued, idle))
                return false;
            *slot = draft;
            check->record.published = 1;""")
    return files


def stage(base, out=None, verify=False):
    files = transform(inventory(base))
    check(tree(files) == SOURCE, "staged source drift")
    if out is None:
        check(not verify, "specify --out for --check")
        return SOURCE
    slot = Path(out).absolute()
    check(slot.resolve() == slot, "redirected destination")
    if not verify:
        slot.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, data in files.items():
            path = slot/name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
            path.chmod(0o700 if name == BUILD else 0o600)
    check(inventory(slot) == files, "different generated source")
    return SOURCE


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    print(stage(args.base, args.out, args.check))
