"""Opt a fresh M4 build into page-aligned, tensor-sized MLX weight views.

Run after ff_speed.py and ff_memory.py if combining those experiments.
From pbench, use python3 -I -B -S ff_views.py sourcedayviews, then run
bash sourcedayviews/build.sh dayviews. Only the scratch stage.py changes.
Both normal and diagnostic binaries get the same views. No runtime flags.

The native decoder keeps its original whole-shard Metal buffers. This tests
whether smaller MLX buffers reduce transient GPU wiring during prefill.
Clean pages can remain resident. No mapping is discarded or reloaded.
"""
from pathlib import Path
import re
import sys


READER_SHA256 = "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c"

ORIGINAL = '''        let files = (0 ..< osc_shard_count(value)).map { index in
            let s = osc_shard(value, index)
            return MLXArray(rawPointer: s.data!, [s.bytes / 4], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
        }
        var views: [String: MLXArray] = [:]
        for i in 0 ..< osc_tensor_count(value) {
            let t = osc_tensor(value, i)
            let shape = t.columns == 0 ? [Int(t.rows)] : [Int(t.rows), Int(t.columns)]
            let start = t.byte_offset / 4, count = shape.reduce(1, *) / (t.packed ? 1 : 2)
            let raw = files[t.shard][start ..< start + count]
            let array = t.packed ? raw : raw.view(dtype: .bfloat16)
            views[String(cString: t.name)] = array.reshaped(shape)
        }
'''

WINDOWS = '''        // NativeHandle owns the original read-only mappings. Adjacent
        // tensor windows may share a page, so neither may write or free it.
        let page = Int(getpagesize())
        let files = (0 ..< osc_shard_count(value)).map { osc_shard(value, $0) }
        var views: [String: MLXArray] = [:]
        for i in 0 ..< osc_tensor_count(value) {
            let t = osc_tensor(value, i)
            guard files.indices.contains(t.shard) else { throw EngineError("Invalid weight shard") }
            let file = files[t.shard], offset = t.byte_offset
            guard let base = file.data, page > 0, page % 4 == 0,
                  UInt(bitPattern: base) % UInt(page) == 0, file.bytes % page == 0,
                  offset >= 0, offset % 4 == 0, offset < file.bytes else {
                throw EngineError("Invalid mapped weight extent")
            }
            let shape = t.columns == 0 ? [Int(t.rows)] : [Int(t.rows), Int(t.columns)]
            let (elements, overflow) = Int(t.rows).multipliedReportingOverflow(by: max(1, Int(t.columns)))
            let perWord = t.packed ? 1 : 2
            guard !overflow, elements > 0, elements % perWord == 0,
                  elements / perWord <= (file.bytes - offset) / 4 else {
                throw EngineError("Weight tensor exceeds mapping")
            }
            // osc_shard returns the page-rounded mapping length. Bound the
            // tensor first so rounding its end up cannot exceed that length.
            let count = elements / perWord
            let lo = offset / page * page
            let hi = ((offset + 4 * count - 1) / page + 1) * page
            let words = (hi - lo) / 4, first = (offset - lo) / 4
            guard hi <= file.bytes, words <= Int(Int32.max), first + count <= words else {
                throw EngineError("Invalid MLX weight window")
            }
            let window = MLXArray(rawPointer: base.advanced(by: lo), [words], dtype: .uint32) { [self] in
                withExtendedLifetime(self) {}
            }
            let raw = window[first ..< first + count]
            let array = t.packed ? raw : raw.view(dtype: .bfloat16)
            let tensor = array.reshaped(shape)
            // Validate storage identity without reading or copying the weights.
            let expected = UnsafeRawPointer(base.advanced(by: offset))
            let aliases = tensor.asData(access: .noCopy).data.withUnsafeBytes { bytes in
                bytes.baseAddress == expected && bytes.count == 4 * count
            }
            guard aliases else { throw EngineError("MLX did not alias the exact weight range") }
            views[String(cString: t.name)] = tensor
        }
'''


def stage(src):
    script = src["stage.py"]
    anchor = 'replace("    let layers: [AttentionWork]",'
    if script.count(anchor) != 1 or READER_SHA256 in script:
        raise ValueError("Expected the original or FFN-staged first_read/stage.py")
    # build.sh copies fastfreshg2 before invoking stage.py. Pin the reader in
    # that copy before any of the normal substitutions have taken place.
    insertion = f'''from hashlib import sha256
if sha256(path.read_bytes()).hexdigest() != "{READER_SHA256}":
    raise ValueError("Weight windows require the archived freshg2 PromptReader.swift")
replace("""{ORIGINAL}""", """{WINDOWS}""")

'''
    src["stage.py"] = script.replace(anchor, insertion + anchor, 1)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    path = root / "stage.py"
    if not re.fullmatch(r"sourceday[a-z0-9]+", root.name) or path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError("Expected a disposable sourceday<build> copy")
    src = {"stage.py": path.read_text()}
    stage(src)
    path.write_text(src["stage.py"])
