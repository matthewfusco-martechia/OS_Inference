"""Release idle MLX buffers before native decoding in the isolated M4 build.

Run after ff_views.py. The last prompt token still uses the original model,
cache and argmax. Releasing unused buffers remains inside the timed region.
This uses MLX's global cache limit only on the single-process research path.
"""
from pathlib import Path
import re
import sys


OLD = '''        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {
            model.nextTokenLogits(rem[text: .newAxis], cache: promptCache, state: nil)
        }
        let prediction = argMax(output.logits[0, -1], axis: -1)
        eval(prediction)
        let first = prediction.item(UInt32.self)
        let tensors = cache.flatMap { $0.innerState() }
        eval(tensors)
'''

NEW = '''        // End temporary allocations from the final MLX forward before
        // the native decoder pins the complete set of mapped weight files.
        @inline(never)
        func lastPrediction() -> UInt32 {
            let originalLimit = Memory.cacheLimit
            Memory.cacheLimit = min(originalLimit, 64 * 1024 * 1024)
            defer { Memory.cacheLimit = originalLimit }
            return autoreleasepool {
                let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {
                    model.nextTokenLogits(rem[text: .newAxis], cache: promptCache, state: nil)
                }
                let prediction = argMax(output.logits[0, -1], axis: -1)
                eval(prediction)
                return prediction.item(UInt32.self)
            }
        }
        let first = lastPrediction()
        let tensors = cache.flatMap { $0.innerState() }
        eval(tensors)
        Memory.clearCache()
'''


def stage(src):
    script = src["stage.py"]
    anchor = "path.write_text(source)"
    if (script.count(anchor) != 1 or "Weight windows require" not in script
            or "func lastPrediction" in script):
        raise ValueError("Expected the isolated weight-window build")
    src["stage.py"] = script.replace(anchor, f"replace({OLD!r}, {NEW!r})\n" + anchor, 1)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    path = root / "stage.py"
    if not re.fullmatch(r"sourceday[a-z0-9]+", root.name) or path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError("Expected a fresh disposable build")
    src = {"stage.py": path.read_text()}
    stage(src)
    path.write_text(src["stage.py"])
