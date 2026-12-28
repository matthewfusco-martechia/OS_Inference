"""Pure, one-way group-32 cache transform on stock f00d709 native sources."""
from hashlib import sha256


REVISION = "f00d709deaa8706401529fdce26e18aec89fdb4e"
ENGINE = "Sources/OscillaEngine/Engine.cpp"
BACKEND = "Sources/OscillaEngine/Metal/MetalBackend.mm"
KERNEL = "Sources/OscillaEngine/Metal/LongContext.hpp"
PINS = {
    ENGINE: "380b5b2895d877c521c6c335ef6245de695629e5dcce06ab991a3d6680af118f",
    BACKEND: "f01760d05814618182d94db10cbb72b725dd13a86e97310e5eaca67f54838c6e",
    KERNEL: "7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
}
OUTPUTS = {
    ENGINE: "452ee73daf90fc8475948f22f2df1c7ae5d0f72b4012d56deb1c5097dd214dfc",
    BACKEND: "bb2380a910066b0cefb7d230edeb2362d251399753f1a70bdfdc7ac091bf9930",
    KERNEL: "2af1add6f8fc55897fd7e5bf2fdebbedcc480d514a6bb925e44320095f4fad16",
}


def _change(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Unexpected G32 anchor "+before[:50])
    return text.replace(before, after)


def _metal(text):
    text = _change(text, """// One SIMD group per 64-value affine group. Each lane emits the two
// adjacent nibbles consumed by MLX's packed uint32 cache layout.""",
                   """// One SIMD group per 32-value affine group. An even lane writes each
// adjacent nibble pair, in increasing channel order within uint32 words.""")
    text = _change(text, """    device const bfloat *row = (isValue ? value : key) + 64 * group.x + lane * 2;
    float x = row[0], y = row[1];
    float low = simd_min(min(x, y)), high = simd_max(max(0.0f, max(x, y)));""",
                   """    float x = (isValue ? value : key)[32 * group.x + lane];
    float low = simd_min(x), high = simd_max(max(0.0f, x));""")
    text = _change(text, "((group.x / 2) * capacity + position) * 2 + group.x % 2",
                   "((group.x / 4) * capacity + position) * 4 + group.x % 4")
    text = _change(text, """    uint b = uint(clamp(round((y-origin)/delta), 0.0f, 15.0f));
    (isValue ? vc : kc)[dest * 32 + lane] = uchar(a | (b << 4));""",
                   """    uint b = simd_shuffle_xor(a, ushort(1));
    if ((lane & 1u) == 0)
        (isValue ? vc : kc)[dest * 16 + lane / 2] = uchar(a | (b << 4));""")
    text = _change(text, "Pack scales and bias per half head.", "One scale and bias per quarter head.")
    text = _change(text, "uint halfHead = 2 * index + lane / 16;",
                   "uint quarterHead = 4 * index + lane / 8;")
    return _change(text, "float(scales[halfHead]) + float(offsets[halfHead])",
                   "float(scales[quarterHead]) + float(offsets[quarterHead])")


def transform(files: dict[str, bytes]) -> dict[str, bytes]:
    """Return a new mapping. All other repo-relative byte entries pass through."""
    if not isinstance(files, dict) or any(type(k) is not str or type(v) is not bytes
                                          for k,v in files.items()):
        raise TypeError("Expected repo-relative source names and byte contents")
    for name,pin in PINS.items():
        if name not in files or sha256(files[name]).hexdigest()!=pin:
            raise ValueError("Changed G32 input "+name)
    out = files.copy()
    out[ENGINE] = _change(files[ENGINE].decode(), "packed ? (i % 3 == 0 ? 64 : 4) : 256",
                          "packed ? (i % 3 == 0 ? 64 : 8) : 256").encode()
    out[BACKEND] = _change(files[BACKEND].decode(), "size(c.kv_heads*2,2),size(32)",
                           "size(c.kv_heads*4,2),size(32)").encode()
    out[KERNEL] = _metal(files[KERNEL].decode()).encode()
    if any(sha256(out[k]).hexdigest()!=v for k,v in OUTPUTS.items()):
        raise ValueError("Changed G32 transformation")
    return out
