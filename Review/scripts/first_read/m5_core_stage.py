"""Stage the two isolated packed NAX and causal attention experiments.

    python3 -I -B -S "$SRC/m5_core_stage.py" . > ../results/m5core-stage.json
    for b in m5cores m5coresdiag m5corel m5coreldiag; do bash "build$b.sh" "$b"; done

Use the original M5 extended CSV at 8192. At 32704 use resident-fused
with OS_M5_UNIFIED_STRICT=1. Both builds keep the original marker formats.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys


PARENTS = {
    "m5extended": "516568451410fdfe41fcfcb6dd23ce911c8f3bc8ef1c7d62c417b6122fae85de",
    "m5next": "98d7eb1f76389ea5abdbf0b6affa1394ef7d406dcaeba4b69c7af58a1e06ff42",
}
BUILD = {
    "m5extended": "6263cdae3d346321ca5d275e92360a64ea71cbc5026e0bae63fa5f9e8cb35cee",
    "m5extendeddiag": "5c754f937bb1c209150209ef9d64caffc73fbd0b23121ddc4efc06eb17a10890",
    "m5next": "d549b0a0dc3326c00b7976ac38ff68ebe082d279f3cb58643c5f8f3b917933f6",
    "m5nextdiag": "cc1266d26ca67ee9098c3b92f6133a43c3cfcb24dc620384cab477a051f93982",
}
SHORT_READER = {
    "": "9163acb2bc7e8436d65c73c7c74300dd36fe7a626c32bc92a6f53fb799efb142",
    "diag": "89088e82ede43f38edb96858980fd5ecc0b2411f7006eaf64649d9a4a2522d58",
}


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("Unrecognized M5 core input " + str(path))
    return data.decode()


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected Metal or Swift source near " + old[:72])
    return text.replace(old, new)


def projection(text, fused=False):
    """Alternate two fixed K banks and two register sets every 128 columns.

    Both supported K lengths are multiples of 128. The first 64 columns
    were prefetched by the unchanged prologue. Every following tile is
    published behind a whole-threadgroup barrier before any consumer.
    """
    if not fused:
        # xxyy and zzww duplicate the same low/high byte pairs produced by
        # the original uint4 shifts. Retain its 15/240 masks and FP32 scales.
        text = change(text, """    const uint4 mask = uint4(15, 240, 15, 240);
    const uint4 lane = uint4(0, 0, 8, 8);""",
                      "    const uchar4 mask = uchar4(15, 240, 15, 240);")
        text = change(text, """        const uint4 lo = uint4(raw[u]) >> lane;
        out4[2*u] = vec<T,4>(s * float4(lo & mask) + b);
        out4[2*u+1] = vec<T,4>(s * float4((lo >> 16) & mask) + b);""",
                      """        const uchar4 bytes = as_type<uchar4>(raw[u]);
        out4[2*u] = vec<T,4>(s * float4(bytes.xxyy & mask) + b);
        out4[2*u+1] = vec<T,4>(s * float4(bytes.zzww & mask) + b);""")
    head = "  for (int k = 0, it = 0; k < k_end; k += BK, it++) {"
    if text.count(head) != (1 if fused else 2):
        raise ValueError("Missing packed NAX K loops")
    while head in text:
        lo = text.index(head)
        hi = text.index("  if (rows <= 0) {", lo)
        body = text[lo:hi]
        load = body.index("      STEEL_PRAGMA_UNROLL", body.index("const int kn ="))
        mma = body.index("      const threadgroup T* ws =", load)
        move = body.rindex("      STEEL_PRAGMA_UNROLL\n      for (short s =")
        fetch = body[load:mma]
        compute = body[mma:move]
        if fetch.count("a_next[") != 2 or compute.count("BaseNAXFrag::mma(") != 1:
            raise ValueError("Unexpected K-step layout")
        offset = " + panel_offset" if fused else ""
        if "loader_w.store(Ws + ((it + 1) & 1) * tile_size" + offset + ");" not in body:
            raise ValueError("Unexpected weight panel")
        first = change(compute, "(it & 1) * tile_size + ", "")
        second = change(compute, "(it & 1) * tile_size", "tile_size").replace("a_cur[", "a_next[")
        loop = """  // K is 5120 or 17408. Keep the original s, j and m order.
  for (int k = 0; k < k_end; k += 2 * BK) {
    loader_w.fetch(k + BK);
    if (rows > 0) {
      const int kn = k + BK;
""" + fetch + first + """    }
    loader_w.store(Ws + tile_size@OFFSET@);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool more = k + 2 * BK < k_end;
    if (more) {
      const int kn = k + 2 * BK;
      loader_w.fetch(kn);
      if (rows > 0) {
""" + fetch.replace("a_next[", "a_cur[") + """      }
    }
    if (rows > 0) {
""" + second + """    }
    if (more) {
      loader_w.store(Ws@OFFSET@);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

"""
        text = text[:lo] + loop.replace("@OFFSET@", offset) + text[hi:]
    return text


def attention(text):
    """Split before the first tile requiring any length or causal mask."""
    anchor = "  for (int kb = kb_start; kb < kb_lim; ++kb) {"
    start = text.index(anchor, text.index("METAL_FUNC void oscilla_q_resident("))
    end = text.index("  // Normalize output", start)
    suffix = text[start:end]
    fast = suffix[:suffix.index("    // Mask out length sequence")] + suffix[suffix.index("    // Do softmax"):]
    fast = change(fast, "    const int is_last_k = (kb == (NK_aligned));", "")
    for letter in ("K", "V"):
        begin = fast.index("          if (!align_K && is_last_k) {")
        stop = fast.index("\n          }", fast.index("          } else {", begin)) + len("\n          }")
        direct = f"{letter}tile.load({letter} + {letter}_load_off, 1024);"
        if direct not in fast[begin:stop]:
            raise ValueError("Unexpected K/V tile load")
        fast = fast[:begin] + "          " + direct + fast[stop:]
    if ("is_last_k" in fast or "neg_inf" in fast or fast.count("::mma(") != 2
            or fast.count("threadgroup_barrier(") != 1 or fast.count("row_reduce<") != 2):
        raise ValueError("Unexpected full-tile reduction")
    # All four SIMD groups share this bound. Carry sum_score, max_score
    # and Otile directly into the unchanged suffix including the straddle.
    return (text[:start] + "  const int visible = min(kb_lim, min(kb_min_causal, NK_aligned));\n"
            + change(fast, "kb < kb_lim", "kb < visible")
            + change(suffix, "kb = kb_start", "kb = visible") + text[end:])


def short_reader(text, long_reader, csv):
    # Keep the original wrapper for the final layer and for disabled
    # requests. Only 39 fresh, supported caches opt into MLX's SDPA hook.
    start = long_reader.index("final class ChunkKVCache: BaseKVCache {")
    end = long_reader.index("/// The Apple adapter uses", start)
    cache = change(long_reader[start:end], "final class ChunkKVCache: BaseKVCache {",
                   "private final class M5CoreCache: BaseKVCache, KVCacheAttentionProtocol {")
    cache = change(cache, "M5Unified.historyAttention(", "M5AttentionNext.run(")
    text = change(text, "/// The Apple adapter uses", cache + "/// The Apple adapter uses")
    text = change(text, "        let promptCache: [BaseKVCache]", """        var core = [M5CoreCache]()
        let promptCache: [BaseKVCache]""")
    text = change(text, "            promptCache = packed.map { ChunkKVCache($0) }",
                  """            if !handle.extended.csv.isEmpty, reused == 0, limit == 64, suffix.size == 8192 {
                guard handle.extended.csv == "@CSV@", packed.count == 40,
                      M5AttentionNext.modes.contains("resident"), MLX.Device.defaultDevice().deviceType == .gpu
                else { throw EngineError("Unsupported M5 core profile") }
                core = packed.prefix(39).map { M5CoreCache($0) }
                guard core.allSatisfy({ $0.acceptsUnified(8192) })
                else { throw EngineError("Unexpected core cache layout") }
                for layer in core { layer.armAttention("resident", 8192) }
                promptCache = core.map { $0 as BaseKVCache } + [ChunkKVCache(packed[39])]
            } else {
                promptCache = packed.map { ChunkKVCache($0) }
            }""".replace("@CSV@", csv))
    text = change(text, "        if active { schedule.begin(suffix.size) }",
                  """        if active {
            guard core.count == 39 else { throw EngineError("Expected an 8192-token core request") }
            schedule.begin(suffix.size)
        }""")
    return change(text, "        if active { try schedule.finish(rem.tokens.size) }",
                  """        if active {
            guard core.allSatisfy({ $0.completeAttention }),
                  promptCache.allSatisfy({ $0.offset == 8191 }),
                  core.reduce(0, { $0 + $1.historyCalls }) == 117,
                  core.reduce(0, { $0 + $1.historyTails }) == 39
            else { throw EngineError("Incomplete M5 core attention") }
            for layer in core { layer.disableAttention() }
            try schedule.finish(rem.tokens.size)
        }""")


def stage(root):
    root = Path(root).resolve()
    plans = {name: json.loads(checked(root.parent / "results" / name / "plan.json", pin))
             for name, pin in PARENTS.items()}
    short = plans["m5extended"]
    long = plans["m5next"]
    if long["settings"]["32704"] != "resident-fused":
        raise ValueError("Unexpected long parent route")
    outputs = {}
    folders = []
    for suffix in ("", "diag"):
        src = "sourcem5next" + suffix
        large = {Path(k).name: checked(root / k, v) for k, v in long["hashes"].items()
                 if Path(k).parent == Path(src)}
        if len(large) != 15:
            raise ValueError("Expected 15 M5 next inputs")
        pins = {k: short["hashes"][k] for k in ("M5Packed.swift", "M5PackedSource.swift")}
        pins.update({"Oscilla.swift": long["hashes"][src+"/Oscilla.swift"], "PromptReader.swift": SHORT_READER[suffix]})
        small = {k: checked(root / ("sourcem5extended"+suffix) / k, v) for k, v in pins.items()}
        small["PromptReader.swift"] = short_reader(small["PromptReader.swift"], large["PromptReader.swift"],
                                                  short["settings"]["8192"])
        for name in ("M5AttentionNext.swift", "M5AttentionNextSource.swift"):
            small[name] = large[name]
        large["M5UnifiedFusionSource.swift"] = projection(large["M5UnifiedFusionSource.swift"], True)
        for old, new, files in (("m5extended"+suffix, "m5cores"+suffix, small),
                                ("m5next"+suffix, "m5corel"+suffix, large)):
            dest = "source"+new
            if any((root / f).exists() for f in (dest, new, "build"+new+".sh")):
                raise FileExistsError("Expected an unused destination for " + new)
            files["M5PackedSource.swift"] = projection(files["M5PackedSource.swift"])
            files["M5AttentionNextSource.swift"] = attention(files["M5AttentionNextSource.swift"])
            folders.append(dest)
            outputs.update({dest+"/"+name: data for name, data in files.items()})
            script = checked(root / ("build"+old+".sh"), BUILD[old])
            script = change(script, 'test "$bin" = "'+old+'"', 'test "$bin" = "'+new+'"')
            outputs["build"+new+".sh"] = change(script, "source"+old+"/*.swift", dest+"/*.swift")
    for folder in folders:
        (root / folder).mkdir()
    for name, data in outputs.items():
        with (root / name).open("xb") as out:
            out.write(data.encode())
    return dict(parents=PARENTS, staged={name: sha256(data.encode()).hexdigest() for name, data in outputs.items()})


if __name__ == "__main__":
    print(json.dumps(stage(sys.argv[1]), indent=2))
