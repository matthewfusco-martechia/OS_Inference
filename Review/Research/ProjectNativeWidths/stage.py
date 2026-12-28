"""Separate, matched, one-shot resident-fused readers for the eight seen K32-02 prompts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
FAST = "ef211da71b490b0f26e3e89410e8a28bcd00e2baa56d670b05d479ceaf718976"
DRIVER = "1f3b4972209259c6c8d4e4dbffa7c5404817746f59261299ba6ec974e21f60df"
G64 = "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b"
K32 = "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"
SEEN = "da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10"
CASES = ("baseline", "agent_b", "held_out_dictionary", "held_out_logbook",
         "archive_dictionary", "archive_logbook", "agent_a", "chat")
DECODERS = {"g64": G64, "k32": K32}


def digest(raw):
    return sha256(raw).hexdigest()


def check(value, reason):
    if not value:
        raise ValueError(reason)


def load(path, pin):
    check(path.is_file() and path.resolve() == path and digest(path.read_bytes()) == pin,
          "Unexpected generator " + path.name)
    return runpy.run_path(str(path))


fast = load(HERE.parent / "ProjectFastK32/stage.py", DRIVER)
replace, section = fast["replace"], fast["section"]


def inputs(pbench):
    # Neither compiled parent is required. Reconstruct both in memory and
    # verify their complete registered manifests before deriving any source.
    files, receipt = fast["render"](pbench)
    check(digest(receipt) == FAST, "Fast K32 stage changed")
    select = load(HERE.parent / "ProjectSelective/stage.py", fast["SELECT"])
    host, metal = select["source"]()
    stock, control = host["render"](64)
    check(digest(control) == G64, "Original G64 stage changed")
    info, other = json.loads(receipt), json.loads(control)
    check(info["parent_stage"] == K32 and info["model"] == other["model"]
          and info["input"] == other["input"] and info["m5_parent"] == fast["M5"],
          "Incompatible controls")
    native = {name for name in stock if name.startswith(host["CORE"])}
    check({name for name in native if files[name] != stock[name]} ==
          {metal[k] for k in ("ENGINE", "KERNEL", "BACKEND")}, "Unexpected decoder differences")
    return host, files, info, stock, other


def reader(text, profile):
    text = replace(text, "if FastK32.native { promptYarn = rope }", "promptYarn = rope")
    text = replace(text, "let fastK32 = FastK32()", "let nativeWidth = NativeWidth()")
    text = replace(text, "private let unified: M5Unified?", "private let unified: M5Unified")
    text = replace(text, "Only fresh K32 YaRN 4x", "Only fresh affine4 YaRN 4x")
    text = replace(text, """        unified = FastK32.native ? M5Unified(loaded, native, directory) : nil
        guard (unified != nil) == FastK32.native else { throw EngineError("M5 K32 profile rejected") }""",
                   """        guard let path = M5Unified(loaded, native, directory)
        else { throw EngineError("M5 profile rejected") }
        unified = path""")
    text = replace(text, "        let matching = osc_reusable(native, prompt, prompt.count)",
                   """        guard cache.isEmpty, capacity == 0, priorChunks == nil, !independent,
              prompt.count == 32704, limit == 64, osc_reusable(native, prompt, prompt.count) == 0
        else { throw EngineError("Only a single fresh prompt is allowed") }""")
    text = replace(text, section(text, "        var reused = independent ?", "        reserve(prompt.count"),
                   "        let reused = 0\n")
    text = replace(text, "Unexpected K32 chunk plan", "Unexpected chunk plan")
    text = replace(text, section(text, "        if let unified {", "        let output = withPreparedCache"),
                   """        guard let tail = try unified.prepare(input, promptCache, prefill,
                                             reused: reused, kvBits: kvBits, limit: limit)
        else { throw EngineError("Native resident-fused route unavailable") }
        rem = tail
""")
    text = replace(text, "try fastK32.check(promptCache, unified)", "try nativeWidth.check(promptCache, unified)")
    text = replace(text, section(text, "        let audit = try FastAudit.begin", "        let ok = withExtendedLifetime"), "")
    text = replace(text, section(text, "        try withExtendedLifetime(tensors) {", "        success = true"), "")
    if profile == "g64":
        # Keep the same explicit preallocated writer as K32. Change only
        # key group width, its two coefficient planes and readback width.
        text = replace(text, "rows, codes ? 16 : (i < 3 ? 4 : 2)", "rows, codes ? 16 : 2")
        text = replace(text, "write(keys, 0, 32)", "write(keys, 0, 64)")
        text = replace(text, "attentionInput(k, keys, 32)", "attentionInput(k, keys, 64)")
        text = replace(text, section(text, "        guard kvBits == 4 else { return row + row }",
                                     "        return narrow + row") + "        return narrow + row",
                       "        return row + row")
    return text


def attention(text):
    # The resident Metal helper sees the same BF16 current values. G64
    # indexes one coefficient pair per eight packed words for both K and V.
    text = replace(text, "denseK, x, row, past, capacity, 2u);", "denseK, x, row, past, capacity, 3u);")
    text = replace(text, "capacity, codes ? 16 : (i < 3 ? 4 : 2)", "capacity, codes ? 16 : 2")
    return replace(text, '"oscilla_k32_v64_split" : "oscilla_k32_v64_joint"',
                   '"oscilla_g64_v64_split" : "oscilla_g64_v64_joint"')


def session(text):
    text = replace(text, "var fastK32: FastK32 { reader.fastK32 }",
                   "var nativeWidth: NativeWidth { reader.nativeWidth }")
    text = replace(text, "throw ActiveKV.Failure.history", 'throw EngineError("Invalid native cursor")')
    return replace(text, section(text, "        // Qwen3 ChatML closes", "        return (generated, reused)"), "")


def render(profile, pbench):
    check(profile in DECODERS, "Unregistered profile")
    host, files, parent, stock, control = inputs(pbench)
    kit, prompt, cli = host["KIT"], host["PROMPT"], host["COMMAND"]
    prompts = {"32704/" + k: control["prompts"]["32704/" + k] for k in CASES}
    check(len(set(prompts.values())) == 8 and
          {k for k in control["prompts"] if k.startswith("32704/")} == set(prompts),
          "Expected all and only eight original long cases")
    kg = 32 if profile == "k32" else 64
    arithmetic = parent if kg == 32 else control
    if kg == 64:
        for name in stock:
            if name.startswith(host["CORE"]):
                files[name] = stock[name]
        bridge = kit + "M5AttentionNext.swift"
        files[bridge] = attention(files[bridge].decode()).encode()
    # Reuse the exact CLI and allocation checks for each arithmetic.
    # Expand only the locked K32 input table, sourced from the G64 parent.
    cmd = fast["command"](stock[cli].decode(), control["prompts"], prompts)
    if kg == 32:
        locked = files[cli].decode()
        bounds = ("    static let prompts:", "    static let metadata:")
        cmd = replace(locked, section(locked, *bounds), section(cmd, *bounds))
    cmd = replace(cmd, "try FastK32.validate()", "try NativeWidth.validate()")
    files[cli] = replace(cmd, "try session.fastK32.emit", "try session.nativeWidth.emit").encode()
    files[prompt] = reader(files[prompt].decode(), profile).encode()
    files[kit + "Oscilla.swift"] = session(files[kit + "Oscilla.swift"].decode()).encode()
    path = kit + "M5Unified.swift"
    files[path] = replace(files[path].decode(), "guard FastK32.native,", "guard NativeWidth.authorized,").encode()

    for suffix in ("ActiveKV.swift", "FastAudit.swift", "FastK32.swift"):
        del files[kit + suffix]
    template = fast["read"](HERE / "NativeWidth.swift.in",
                            "ed89553db627e553509da622c464e9345be97ae5b56e74f66283d288bd4d5075")
    text = replace(template.decode(), "@PROFILE@", profile)
    files[kit + "NativeWidth.swift"] = replace(text, "@KG@", str(kg)).encode()
    files["build.sh"] = replace(files["build.sh"].decode(),
                                '"$kit/ActiveKV.swift" "$kit/FastAudit.swift" "$kit/FastK32.swift"',
                                '"$kit/NativeWidth.swift"').encode()
    check(all(digest(files[name]) == pin for name, pin in arithmetic["output"].items()
              if name.startswith(host["CORE"])), "Changed native arithmetic")
    info = dict(parent, profile="native-" + profile, parent_stage=DECODERS[profile], fast_parent=FAST,
                prompts=prompts, seen_plan=SEEN, audit_format="disabled",
                kv_group_size=arithmetic["kv_group_size"], row_bytes=arithmetic["row_bytes"],
                output=host["hashes"](files),
                generator={**parent["generator"], "ProjectNativeWidths/stage.py": digest(Path(__file__).read_bytes()),
                           "ProjectNativeWidths/NativeWidth.swift.in": digest(template)})
    return files, (json.dumps(info, sort_keys=True, separators=(",", ":")) + "\n").encode()


def stage(profile, pbench, out=None):
    files, receipt = render(profile, pbench)
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve() == out,
              "New private directory below .build required")
        out.mkdir(parents=True, mode=0o700)
        for name, data in {**files, "stage.json": receipt}.items():
            path = out / name
            path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(data)
    return digest(receipt)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=DECODERS)
    parser.add_argument("--pbench", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="New private directory below .build, omit for in-memory only")
    args = parser.parse_args()
    print(stage(args.profile, args.pbench, args.out))
