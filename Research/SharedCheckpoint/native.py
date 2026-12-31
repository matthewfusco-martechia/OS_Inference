"""Build the isolated serial peer sources in memory. Never write to the engine checkout."""
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = "Sources/OscillaEngine"
PINS = {
    "Engine.cpp": "7fc895344fa73ede29fbc12bd0570adbbff376c45f1448c5b47bf3ef3425a2fe",
    "Backend.hpp": "252293ec1832bc0b05cd0bd1bd10b8147754555311cdfbc1519fcdb49e654360",
    "Metal/MetalBackend.mm": "3bf0380565cc7fbc3533cfbe2a94907ac35d127f25fad51cb91ace23c1dd5794",
    "include/OscillaEngine.h": "87152c71ef1f1d44cc7b6f0bbc7234f68f9ef07d094f0d5de5cc9ba07ef27c17",
    "Session.cpp.in": "327f12d8e136a1b49ddc93b3d87bda978db083e69434daeb45d9060ad1d2540e",
    "Peer.cpp.in": "db02ae40c0063b5fd9f48ea9e412867f5d66e046ce552d73031e235490ab18d8",
    "Peer.mm.in": "0d8f6f6d687ff345615cdec34e807d717b0b088f53e1e0287aa5c8f43cad93b3",
}
GUARD = """#if !defined(OS_SHARED_CHECKPOINT) || defined(OS_PROJECT_DYNAMIC) || defined(OS_PROJECT_COMBINED) || defined(OS_PROJECT_LIVE)
#error "Use only in the isolated serial peer study"
#endif
"""


def inputs(root):
    data = {}
    for name in PINS:
        path = ((HERE if name.endswith(".in") else root / CORE) / name).absolute()
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("source path")
        data[name] = path.read_bytes()
    return data


def once(source, before, after):
    if not before or source.count(before) != 1:
        raise ValueError("ambiguous anchor")
    return source.replace(before, after)


def stage(raw):
    if set(raw) != set(PINS):
        raise ValueError("source inventory")
    for k, h in PINS.items():
        if sha256(raw[k]).hexdigest() != h:
            raise ValueError("unrecognized " + k)
    src = {k: v.decode() for k, v in raw.items()}
    header = src["include/OscillaEngine.h"]
    anchor = "bool osc_prepare_project(OscModel *model);"
    header = once(header, anchor, anchor + """
// Only for the trusted serial worker. Validate both leases before and after the call.
OscModel *osc_project_peer(const OscModel *parent, const char *kernels);
bool osc_project_peer_verified(const OscModel *parent, const OscModel *child);""")
    backend = src["Backend.hpp"]
    anchor = "    virtual ~Backend() = default;"
    backend = once(backend, anchor, anchor + """
    virtual std::unique_ptr<Backend> newSession(const Checkpoint&, const char *) const = 0;
    virtual bool independentOf(const Backend&, const Checkpoint&) const = 0;""")
    engine = src["Engine.cpp"]
    start = engine.index("struct OscModel {")
    end = engine.index("static thread_local std::string error;")
    engine = once(engine, engine[start:end], src["Session.cpp.in"])
    anchor = "bool osc_prepare_project(OscModel *m) {"
    engine = once(engine, anchor, src["Peer.cpp.in"] + "\n" + anchor)
    engine = once(engine, """        auto m = std::make_unique<OscModel>();
        m->weights = readCheckpoint(directory);""",
                  """        auto m = std::make_unique<OscModel>(
            std::make_shared<const Checkpoint>(readCheckpoint(directory)),
            std::make_shared<const std::string>(kernels), false);""")
    engine = "#include <atomic>\n#include <utility>\n" + engine
    metal = src["Metal/MetalBackend.mm"]
    anchor = "    MetalBackend(const Checkpoint& w, const char *source) : c(w.config) {"
    metal = once(metal, anchor, src["Peer.mm.in"] +
                 "    MetalBackend(const Checkpoint& w, const char *source, "
                 "const MetalBackend *parent = nullptr) : c(w.config) {")
    anchor = """#if TARGET_OS_OSX
            device = MTLCopyAllDevices().firstObject;
#endif
            if (!device) device = MTLCreateSystemDefaultDevice();"""
    metal = once(metal, anchor, """            if (parent) {
                device = parent->device;
                files = parent->files;
                require(device != nil && files.size() == 2, "Missing immutable buffers");
            } else {
#if TARGET_OS_OSX
                device = MTLCopyAllDevices().firstObject;
#endif
                if (!device) device = MTLCreateSystemDefaultDevice();
            }""")
    anchor = "        for (const auto& file : weights.files) files.push_back(wrap(file->address, file->length));"
    metal = once(metal, anchor, """        if (files.empty()) {
            for (const auto& file : weights.files) files.push_back(wrap(file->address, file->length));
        }
        require(files.size() == weights.files.size(), "Weight view count");""")
    return {k: (GUARD + v).encode() for k, v in {
        "Engine.cpp": engine, "Backend.hpp": backend, "Metal/MetalBackend.mm": metal,
        "include/OscillaEngine.h": header}.items()}


if __name__ == "__main__":
    for name, data in stage(inputs(HERE.parents[1])).items():
        print(sha256(data).hexdigest(), name)
