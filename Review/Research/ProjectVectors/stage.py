"""Stage a private copy of the frozen project probe. No build or inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REV = "625f87118665f65e4315b0594b01ecfc8264515f"
CORE = "Sources/OscillaEngine/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
SESSION = "Research/ProjectSession/"
METAL = CORE + "Metal/MetalBackend.mm"
HEADER = "ProjectVectors.hpp"
PROBE = SESSION + "Probe.swift"
BRIDGE = SESSION + "ArchiveIO.h"
BUILD = "scripts/project/build.sh"
PINS = {
    BUILD: "169c49004636e1327b30a22e977a7927dce641f42a69b6e370a1e7a34603df92",
    "docs/prefill/project-verification/manifest.json": "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7",
    SESSION + "ActiveAudit.swift": "6bf6e36cebbe8fe325fae7386452c1fa80cd444e307bca5b508907791f189830",
    SESSION + "AppleArchive.swift": "5686283f89aecf5d484c731b7c82386de571d72a2112dc072e040d3ff00026a1",
    SESSION + "ArchiveIO.cpp": "c80b0d45c058b63fbd9b7b7d378ddb698d7356cfe621ac94deacc643715baed5",
    BRIDGE: "422a66116699fc6a5aec7747a3ee12bbe4dfdeca72557d2819dcf5752b78c6a9",
    SESSION + "CheckpointLease.swift": "be2b8d52aabf4c773d4efa946efa304f885d2398820beb77f7e87fd9b58b2a19",
    PROBE: "ce083734aeed52b13eac7ac3c7582beb3a0e0ce0760aa622e951d368a541a2a9",
    KIT + "Oscilla.swift": "7cd92dbcb36321e94ee601713de61762792d91adde0c90a13f7effae6947203b",
    KIT + "ProjectPlan.swift": "237462e1cae84b92a0f41379d0d1ffa1411ceecbdcccf3318df9c4d858c3ef16",
    KIT + "ProjectReader.swift": "7773ef9e1681e773028590d23216efae46d96822fe7edf99a4b6ce70c6477ff6",
    KIT + "ProjectStorage.swift": "929b785cb45294d63e066016cd7259128324aeed77bc0cf034800a7d972c2d06",
    KIT + "PromptReader.swift": "d33e6621949dd6aee07252e07752e0fd6b4970142b568dda704a9df1ad0dffba",
    CORE + "Engine.cpp": "855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    CORE + "ProjectBudget.cpp": "42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
    CORE + "ProjectPrefix.cpp": "df2f6ac0c55969d00c2c281f29db6140c87fac309aa163cfbeb8136a72ea923d",
    CORE + "Checkpoint.mm": "3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    CORE + "Backend.hpp": "e1ad7e0247922c9e592038438853f274e261edb30d210a697981c7dc5b95536c",
    CORE + "include/OscillaEngine.h": "87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17",
    CORE + "include/OscillaProjectBudget.h": "d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
    CORE + "Metal/LongContext.hpp": "7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    METAL: "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    CORE + "Metal/ProjectAttention.hpp": "851df1facb2bb055c9e5e81a77a36446a63e67850c100e2e9288cb600378395f",
    CORE + "Metal/WideNorm.hpp": "c68543bba023b3fe4868ce2acd2e1b65cbc02c5f1b294c3b439b20c8cf05b4c6",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def patch(data, edits):
    text = data.decode("utf-8")
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError("Capture hook did not match exactly once")
        text = text.replace(old, new)
    return text.encode("utf-8")


def render(source):
    source = Path(source).resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != REV:
        raise ValueError("Unexpected project source revision")
    files = {}
    for name, digest in PINS.items():
        path = source / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Unexpected source path " + name)
        files[name] = path.read_bytes()
        if sha(files[name]) != digest:
            raise ValueError("Source digest mismatch " + name)
    helper = (HERE / HEADER).read_bytes()
    files[CORE + "Metal/" + HEADER] = helper
    files[BRIDGE] = patch(files[BRIDGE], [
        ("typedef struct OSProjectFile OSProjectFile;", """bool os_vectors_begin(const char *, uint32_t);
bool os_vectors_finish(void);
void os_vectors_abort(void);
typedef struct OSProjectFile OSProjectFile;""")])
    files[PROBE] = patch(files[PROBE], [
        ("import Foundation", "import Foundation\nimport Darwin"),
        ("        do { try await launch() }\n        catch {", """        umask(0o077)
        do {
            try await launch()
            try check(os_vectors_finish(), "Incomplete vector capture")
        } catch {
            os_vectors_abort()"""),
        ('        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))',
         """        let vectorCases = ["baseline", "agent_a", "agent_b", "chat"]
        let publicRows = n == 8192 ? 6144 : 30660
        guard [8192, 32704].contains(n), argv[2] == String(n), mode == "shared", run == "vectors",
              Array(argv.dropFirst(5)) == vectorCases, env["OS_PROJECT_VECTORS"] == "layer20",
              env["OS_RESEARCH_ARCHIVE"] == nil, env["OS_PROBE_TIMING_ONLY"] != "1",
              let scratch = env["VECTOR_DIR"],
              scratch.withCString({ os_vectors_begin($0, UInt32(n)) }) else {
            throw EngineError("Expected an opted-in synthetic layer 20 capture and empty private directory")
        }
        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))"""),
        ('            let prep = request.seconds',
         """            try check(c.name == vectorCases[seq] && c.slot == [0,0,1,2][seq] &&
                      c.project == "orchard" && c.length == n && c.project_tokens == publicRows,
                      "Unexpected capture fixture")
            let prep = request.seconds"""),
        ('                    try check(used.generated == 64, "Short generation")',
         """                    try check(used.generated == 64 && used.activeTokens == n + 63 &&
                              used.prefixUsed == publicRows && used.sharedTokens == publicRows &&
                              used.reused == (seq == 0 ? 0 : publicRows) && used.cacheSHA256 != nil,
                              "Incomplete audited project capture")""")])
    files[METAL] = patch(files[METAL], [
        ('#include <unordered_map>', '#include <unordered_map>\n#include "ProjectVectors.hpp"'),
        ('    bool packedCache = false;', """    bool packedCache = false;
    Buffer vectorSample = nil;
    unsigned vectorWaited = 0;"""),
        ('            return ((uint32_t *)results.contents)[s];',
         """            require(vectorSample != nil && step == vectorWaited, "Unexpected capture order");
            ++vectorWaited;
            return ((uint32_t *)results.contents)[s];"""),
        ('        cache.clear();\n        projectCache.clear();',
         """        // The append-only rows from step zero are now immutable and
        // all later commands have drained. Do not copy pitch padding or lookahead.
        Buffer saved = vectorSample;
        vectorSample = nil;
        const unsigned waited = vectorWaited;
        vectorWaited = 0;
        if (failure.empty() && saved && waited == 63)
            layer20.capture(saved, projectCache, cache);
        cache.clear();
        projectCache.clear();"""),
        ('            proj(l.out,att,r1,PARAM(qWidth),d);',
         """            if (i == 20 && step == 0) {
                require(packedCache && frequencies && c.layers == 40 && c.heads == 40 &&
                        c.kv_heads == 8 && p->gqa == 5 && p->blocks == 256 && gpu == 's' &&
                        [device.name isEqualToString:@"Apple M5 Pro"] && !vectorSample && !vectorWaited,
                        "Expected native project GQA5 on M5 Pro");
                layer20.validate(position, p->count, p->prefix, p->pitch, p->capacity, p->privatePosition);
                constexpr unsigned bytes = ProjectVectors::vectorBytes;
                require(qr.length == bytes && att.length == bytes, "Unexpected attention extent");
                [enc endEncoding];
                vectorSample = allocate(2 * bytes);
                auto blit = [cb blitCommandEncoder];
                require(blit != nil, "Cannot create capture encoder");
                [blit copyFromBuffer:qr sourceOffset:0 toBuffer:vectorSample destinationOffset:0 size:bytes];
                [blit copyFromBuffer:att sourceOffset:0 toBuffer:vectorSample destinationOffset:bytes size:bytes];
                [blit endEncoding];
                enc = [cb computeCommandEncoder];
                require(enc != nil, "Cannot resume command encoding");
            }
            proj(l.out,att,r1,PARAM(qWidth),d);""")])
    receipt = dict(schema=1, source=REV, input=PINS,
                   output={name: sha(data) for name, data in files.items()},
                   generator={"stage.py": sha(Path(__file__).read_bytes()), HEADER: sha(helper)})
    return files, json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()


def stage(source, output=None):
    files, receipt = render(source)
    if output is not None:
        root = Path(output).absolute()
        root.mkdir(mode=0o700)  # exclusively new, below a trusted private parent
        files["stage.json"] = receipt
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as out:
                os.fchmod(out.fileno(), 0o700 if name == BUILD else 0o600)
                out.write(data)
    return sha(receipt)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", nargs="?", type=Path, help="New private folder. Omit for a memory-only check.")
    args = parser.parse_args()
    print(stage(args.source, args.output))
