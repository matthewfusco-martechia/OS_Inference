"""Shorten Swift ownership of evaluated arrays in an isolated 32K build.

From pbench, after copying first_read to a fresh sourcedaymem directory:
    python3 -I -B -S sourcedaymem/attention_memory.py sourcedaymem
    bash sourcedaymem/build.sh daymem
Use daymem:attnclip:768:6 in layer_profile.py. The cache cap and phase
markers stay unchanged. Only a full paired run measures process memory.
"""
from pathlib import Path
import re
import sys
from textwrap import indent


def offset(text, anchor):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected LayerSchedule revision at " + anchor.strip())
    return text.index(anchor)


def helper(name, body, outputs):
    # Pass only live values to the next stage. MLX still owns any arrays
    # needed by lazy expressions, command buffers or no-copy consumers.
    fields = outputs.split()
    types = ["[MLXArray]" if field == "views" else "MLXArray" for field in fields]
    result = "(" + ",".join(fields) + ")"
    return (
        f"        @inline(never)\n        func {name}() -> ({','.join(types)}) {{\n"
        + indent(body, "    ")
        + f"            return {result}\n        }}\n",
        f"        let {result} = {name}()\n",
    )


def stage(source):
    # Keep all original operations and counters in order. Each helper calls
    # the preceding helper first, so its consumed inputs have no outer owner.
    start = offset(source, "        let w=AttentionWork.dense(o), wf=w.asType(.float32)\n")
    end = offset(source, '        mark("cpuMid")\n')
    first = offset(source, "        let front=stripe(0).asType(.float32)\n")
    middle = source[start:first]
    pending = ""
    for marker, name, outputs in (
        ("wait1", "projectFront", "first mid1 a gf"),
        ("cpuGate", "projectGate", "first mid1 mid2 a uf g"),
        ("cpuUp", "projectUp", "first mid1 mid2 mid3 g u df"),
        ("wait3", "makeActivation", "first mid1 mid2 mid3 active df"),
        ("cpuDown", "projectDown", "firstResult mid1 mid2 mid3 mid4"),
        ("wait4", "preparePanels", "firstResult views"),
    ):
        stop = offset(source, f'        mark("{marker}")\n')
        if not start < first < stop < end:
            raise ValueError("Unexpected order at " + marker)
        definition, pending = helper(name, pending + source[first:stop], outputs)
        middle += definition
        first = stop
    definition, call = helper("projectMiddle", middle + pending + source[first:end],
                              "firstResult rest")
    source = source[:start] + definition + call + source[end:]

    # Retire Q, K, V and the two rounded history views before finishPacked.
    # The final layer still commits its packed K/V and skips unused logits.
    start = offset(source, "                let state=createState(pre(h),cache[index],")
    end = offset(source, "                let parts = overlap(h,state,post,o,gate,up,down)\n")
    state = source[start:end]
    offset(state, "                    return h\n")
    return (
        source[:start]
        + "                @inline(never)\n                func attentionParts() -> Parts? {\n"
        + indent(state.replace("return h\n", "return nil\n"), "    ")
        + "                    return overlap(h,state,post,o,gate,up,down)\n"
        + "                }\n"
        + "                guard let parts = attentionParts() else { return h }\n"
        + source[source.index("\n", end) + 1:]
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    path = folder / "LayerSchedule.swift"
    if not re.fullmatch(r"sourceday[a-z0-9]+", folder.name) or path.is_symlink():
        raise ValueError("Expected a disposable sourceday<build> directory")
    staged = stage(path.read_text())
    temporary = path.with_suffix(".swift.staging")
    with temporary.open("x") as output:
        output.write(staged)
    temporary.replace(path)
