"""Stage NAX lane-ordered affine4 weight tiles in the private M5 pbench.

    python3 -I -B -S "$SRC/m5_low_stage.py" .
    for b in m5lows m5lowsdiag m5lowl m5lowldiag; do bash "build$b.sh" "$b"; done

Reuse the m5extended CSV for 8192 and strict resident-fused for 32704.
The projected weights, accumulation order, dispatch geometry and attention
path are those of each parent. Only the threadgroup RHS layout changes.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys


PARENTS = {
    "m5extended": "516568451410fdfe41fcfcb6dd23ce911c8f3bc8ef1c7d62c417b6122fae85de",
    "m5attnl": "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82",
}
BUILD = {
    "m5extended": "6263cdae3d346321ca5d275e92360a64ea71cbc5026e0bae63fa5f9e8cb35cee",
    "m5extendeddiag": "5c754f937bb1c209150209ef9d64caffc73fbd0b23121ddc4efc06eb17a10890",
    "m5attnl": "d562f1edcdfe348829e236f151195f0eb952a800faabee7bb1a332cc5d787b2e",
    "m5attnldiag": "c6ed1cbe91659afc3cb1b4afce93ea0d3b6c70c71350ebc4a972c9cd9cb7ab3a",
}
SHORT_READER = {
    "": "9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142",
    "diag": "89088e82ede43f38edb96858980fd5ecc0b2411f7006eaf64649d9a4a2522d58",
}


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Changed M5 parent " + str(path))
    return raw.decode()


def change(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError("Unexpected source near " + old[:72])
    return text.replace(old, new)


def check_layout():
    """Compare every cooperative writer to the pinned NAX lane coordinates."""
    expected = {}
    for j in range(4):
        for s in range(4):
            for lane in range(32):
                q = lane >> 2
                y = (q & 4) | ((lane >> 1) & 3)
                x = ((q & 2) | (lane & 1)) * 4
                base = j * 16 * 72 + s * 256 + lane * 8
                for i in range(8):
                    expected[base + i] = (j * 16 + y + 8 * (i // 4), s * 16 + x + i % 4)
    if len(set(expected.values())) != 4096 or max(expected) >= 64 * 72:
        raise ValueError("Invalid consumer map")
    for fused in (False, True):
        written = {}
        for thread in range(128):
            panel = 32 if fused and thread >= 64 else 0
            row = thread // 2 - panel
            for word in range(4):
                col = 32 * (thread % 2) + word * 8
                lane = ((row & 4) << 2) | ((row & 3) << 1) | (col & 8)
                base = (panel + (row // 16) * 16) * 72 + (col // 16) * 256 + lane * 8 + ((row & 8) >> 1)
                for i in range(8):
                    written[base + (i // 4) * 8 + i % 4] = (panel + row, col + i)
        if len(written) != 4096 or written != expected:
            raise ValueError("Invalid gate/up layout" if fused else "Invalid projection layout")


# Each 16-row strip keeps its existing pitch and panel boundary. Within
# it, four 16x16 tiles are organized as [K step, lane, fragment element].
# One packed word supplies two adjacent lanes. The writers eight rows apart
# supply disjoint halves of each fragment before the original barrier.
ADDRESS = """  threadgroup T* nax_word(threadgroup T* dst, short word) const thread {
    static_assert(bits == 4 && group_size == 64 && BCOLS == 64, "Expected affine4");
    const uint r = uint(bi);
    const uint c = uint(bj) * uint(pack_factor) + uint(word) * 8u;
    const uint lane = ((r & 4u) << 2) | ((r & 3u) << 1) | (c & 8u);
    return dst + (r >> 4) * (16u * uint(dst_ld)) + (c >> 4) * 256u
               + lane * 8u + ((r & 8u) >> 1);
  }

"""


def stores(text):
    # Keep the original unpack and FP32 affine expressions in both headers.
    text = change(text, "  // Dequantize into registers, then write 8 values per store\n", ADDRESS, 2)
    text = change(text, """    dst += bi * dst_ld + bj * pack_factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
    }""", """    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      auto out4 = (threadgroup vec<T, 4>*)nax_word(dst, i / 8);
      out4[0] = *(thread vec<T, 4>*)(v + i);
      out4[2] = *(thread vec<T, 4>*)(v + i + 4);
    }""")
    text = change(text, """    threadgroup vec<T,4>* out4 =
        (threadgroup vec<T,4>*)(dst + bi * dst_ld + bj * pack_factor);
""", "")
    text = change(text, "        out4[2*u] =", """        auto out4 = (threadgroup vec<T, 4>*)nax_word(dst, u);
        out4[0] =""")
    return change(text, "        out4[2*u+1] =", "        out4[2] =")


def loads(text, count):
    # The pinned frag_t contains eight BF16 elements. Every lane reads
    # its complete RHS fragment directly in the order expected by mma.
    text = change(text, "Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;",
                  "Ws + (it & 1) * tile_size + simd_lid * 8u;", count)
    start = "          const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;"
    end = "          STEEL_PRAGMA_UNROLL\n          for (short m = 0; m < TM; m++) {\n            frag_t a;"
    lo = text.index(start)
    block = text[lo:text.index(end, lo)]
    if block.count("h * 4 + c") != 2 or block.count("h * 8 * BK_padded") != 2:
        raise ValueError("Unexpected NAX fragment")
    return change(text, block, """          static_assert(sizeof(frag_t) == 16, "Expected BF16 NAX fragment");
          const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 256;
          const threadgroup T* p1 = p0 + 16 * BK_padded;
          const frag_t b0 = *(const threadgroup frag_t*)p0;
          const frag_t b1 = *(const threadgroup frag_t*)p1;
""", count)


def stage(root):
    root = Path(root).resolve()
    results = root.parent / "results"
    short = json.loads(checked(results / "m5extended/plan.json", PARENTS["m5extended"]))
    long = json.loads(checked(results / "core/holdout/plan.json", PARENTS["m5attnl"]))
    if (short["host"] != long["host"] or long["settings"] != {"32704": "resident-fused"}
            or short["settings"]["8192"] != "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64"):
        raise ValueError("Different parent routes")
    check_layout()
    outputs = {}
    folders = []
    for suffix in ("", "diag"):
        old = "sourcem5attnl" + suffix
        large = {Path(k).name: v for k, v in long["hashes"].items() if Path(k).parent == Path(old)}
        small = {k: short["hashes"][k] for k in ("M5Packed.swift", "M5PackedSource.swift")}
        if len(large) != 15 or any(large[k] != v for k, v in small.items()):
            raise ValueError("Different packed sources")
        small.update({"Oscilla.swift": large["Oscilla.swift"], "PromptReader.swift": SHORT_READER[suffix]})
        for parent, new, pins in (("m5extended", "m5lows", small), ("m5attnl", "m5lowl", large)):
            parent, new = parent + suffix, new + suffix
            src, dest = root / ("source" + parent), "source" + new
            if any((root / key).exists() for key in (dest, new, "build" + new + ".sh")):
                raise FileExistsError("Expected unused build " + new)
            if {p.name for p in src.glob("*.swift")} != set(pins):
                raise ValueError("Source set changed " + str(src))
            files = {k: checked(src / k, v) for k, v in pins.items()}
            files["M5PackedSource.swift"] = loads(stores(files["M5PackedSource.swift"]), 2)
            if pins is large:
                files["M5UnifiedFusionSource.swift"] = loads(files["M5UnifiedFusionSource.swift"], 1)
            folders.append(dest)
            outputs.update({dest + "/" + key: value for key, value in files.items()})
            script = checked(root / ("build" + parent + ".sh"), BUILD[parent])
            script = change(script, 'test "$bin" = "' + parent + '"', 'test "$bin" = "' + new + '"')
            outputs["build" + new + ".sh"] = change(script, "source" + parent + "/*.swift", dest + "/*.swift")
    for folder in folders:
        (root / folder).mkdir()
    for name, text in outputs.items():
        with (root / name).open("xb") as f:
            f.write(text.encode())
    return dict(parents=PARENTS, staged={name: sha256(data.encode()).hexdigest() for name, data in outputs.items()})


if __name__ == "__main__":
    print(json.dumps(stage(sys.argv[1]), indent=2))
