"""Create an isolated, fingerprinted split-command variant of the native precommit probe."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE.parent/"ProjectPathCheck/veto.py"))
BASE = V["Veto"].source
ENC, CHECK, READ = [V[k] for k in ("encode","check","read")]
SRC = "Research/ProjectSession/"
CORE = "Sources/OscillaEngine/"
DIRS = (SRC, CORE, "Apps/BaselineBench/Sources/OscillaSessionKit")
BUILD = "scripts/project/build.sh"
TYPES = {".h",".hpp",".swift",".mm",".cpp",".metal"}


def inventory(root):
    root = Path(root)
    paths = [BUILD]
    for directory in DIRS:
        for p in (root/directory).rglob("*"):
            CHECK(not p.is_symlink(),"unsafe native source")
            if p.is_file() and p.suffix in TYPES:
                paths.append(str(p.relative_to(root)))
    return {path:READ(root,path) for path in sorted(paths)}


def digest(files):
    return sha256(ENC({k:sha256(v).hexdigest() for k,v in files.items()})).hexdigest()


# The ticket carries no authority. Only the original post-drain authorization
# and private admission paths can accept it. Once a partial command commits,
# its completion must be observed successfully before polling or unwinding.
PARTIAL = """
    bool split = false;

    template<class SubmitAndDrain>
    bool boundary(bool fresh, bool idle, uint32_t layer, SubmitAndDrain execute) {
        if (!split || !hint || !fresh || !idle || record.encoded_ns || record.discarded ||
            record.blocks >= 3 || layer != (record.blocks + 1) * 10)
            throw std::logic_error("Unexpected partial decode");
        const uint64_t at = clock();
        if (hint(context, record.ordinal)) {
            record.encoded_ns = at;
            record.rechecked = record.discarded = 1;
            return true;
        }
        // execute must wait for completion even on a device failure.
        OscYieldBlock& block = record.trace[record.blocks];
        block.ready_ns = at;
        execute(block);
        if (block.commit_ns < at || block.completed_ns < block.commit_ns)
            throw std::logic_error("Undrained partial decode");
        ++record.blocks;
        if (hint(context, record.ordinal)) {
            record.encoded_ns = block.completed_ns;
            record.rechecked = record.discarded = 1;
            return true;
        }
        return false;
    }
"""

# Only packed private rows at the current, unpublished position may be
# modified here. No argmax, emission, token feedback or cursor update occurs.
# When interrupted, discard the step. Re-enter from layer zero with its
# last emitted seed after the private turn and recompute every such write.
METAL = """
#ifdef OS_PROJECT_VETO
            if (check && check->split && !last && (i+1)%10 == 0) {
                [enc endEncoding];
                bool idle = true;
                for (auto& active : commands) if (active) idle = false;
                if (check->boundary(cb.status == MTLCommandBufferStatusNotEnqueued, idle, i+1,
                    [&](OscYieldBlock& part) {
                        [cb commit];
                        part.commit_ns = check->clock();
                        [cb waitUntilCompleted];
                        require(cb.status == MTLCommandBufferStatusCompleted && !cb.error,
                                "Incomplete partial decode");
                        part.completed_ns = check->clock();
                    })) return false;
                cb = [queue commandBuffer];
                enc = [cb computeCommandEncoder];
                require(enc != nil, "Missing continuation encoder");
            }
#endif
"""

def generate(root):
    files = inventory(root)
    CHECK(digest(files)==BASE, "unrecognized native precommit source")

    def change(name, before, after):
        data = files[name].decode()
        CHECK(data.count(before)==1, "changed source anchor in "+name)
        files[name] = data.replace(before,after).encode()

    c = SRC+"WarmRing.h"
    change(c,"    uint64_t attempted_ns, encoded_ns, resolved_ns;", """    uint64_t ready_ns, commit_ns, completed_ns;
} OscYieldBlock;
typedef struct {
    OscYieldBlock trace[3];
    uint32_t blocks;
    uint64_t attempted_ns, encoded_ns, resolved_ns;""")
    change(c,"    uint32_t capacity, recheck,", "    uint32_t split, capacity, recheck,")

    h = CORE+"BeforeCommit.hpp"
    change(h,"    bool discard(",PARTIAL+"\n    bool discard(")
    change(h,"if (!unqueued || record.encoded_ns || (hint && !idle))",
           "if (!unqueued || record.encoded_ns || (hint && !idle) || (split && record.blocks != 3))")
    change(h,"if (!trace.uptime_ns", "if (trace.split > trace.recheck || !trace.uptime_ns")
    change(h,"    bool committed = gpu.submitGuarded",
           "    gate.split = recheck && trace.split;\n    bool committed = gpu.submitGuarded")

    m = CORE+"Metal/MetalBackend.mm"
    check = """
#ifdef OS_PROJECT_VETO
        if (check && check->split) {
            require(packedCache && c.layers == 40 && c.hidden == 5120 && c.kv_heads == 8 &&
                    position >= p->prefix && p->privatePosition < p->capacity,
                    "Out-of-scope split command");
        }
#endif"""
    key = "        p->privatePosition = position - p->prefix;"
    change(m,key,key+check)
    key = "            residual(h,r2,last ? finalNorm : layers[i+1].input,x,last ? xf : xn);"
    change(m,key,key+METAL.rstrip())

    v = SRC+"VetoControl.swift"
    change(v,"case old, recheck","case full, quarters")
    change(v,"ptr.pointee.recheck = arm == .recheck && ptr.pointee.depth == 1 ? 1 : 0",
           """ptr.pointee.recheck = ptr.pointee.depth == 1 ? 1 : 0
        ptr.pointee.split = arm == .quarters && ptr.pointee.depth == 1 ? 1 : 0""")
    change(v,"            return entry", """            guard s.blocks <= 3 else { throw LiveError.boundary }
            let blocks = [s.trace.0, s.trace.1, s.trace.2]
            entry["completed_blocks"] = blocks.prefix(Int(s.blocks)).map { block in
                ["ready_ns": block.ready_ns, "commit_ns": block.commit_ns,
                 "completed_ns": block.completed_ns]
            }
            return entry""")
    # Only the *producer* waits. The reader signals its original token time.
    # Keep the wake-up delay in the log for both arms, including late sends.
    change(SRC+"InteractiveProducer.swift","        if let due {", """        if trigger == "token" {
            guard let signal, value == 8 || value == 16 else { return false }
            let offset: UInt64 = value == 8 ? 8_000_000 : 22_000_000
            let deadline = DispatchTime(uptimeNanoseconds: signal + offset)
            if interrupted.wait(timeout: deadline) == .success { return false }
        }
        if let due {""")
    change(SRC+"WarmControl.swift",'Data("PROJECT_VETO ".utf8)','Data("PROJECT_YIELD ".utf8)')
    return files


def stage(root, out=None, verify=False):
    data = generate(root)
    if out is not None:
        out = Path(out)
        CHECK(not out.is_symlink(), "unsafe destination")
        if not verify:
            out.mkdir(mode=0o700,parents=True,exist_ok=False)
            for key,raw in data.items():
                dst = out/key
                dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with dst.open("xb") as f:
                    f.write(raw)
        CHECK(inventory(out)==data, "different staged files")
    elif verify:
        raise ValueError("missing stage")
    return digest(data)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    print(stage(args.base,args.out,args.check))
