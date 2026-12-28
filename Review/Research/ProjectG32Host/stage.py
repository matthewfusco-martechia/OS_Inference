"""Generate a disposable, single-turn Qwen3-14B KV study from immutable Git blobs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = "f00d709deaa8706401529fdce26e18aec89fdb4e"
CORE = "Sources/OscillaEngine/"
KIT = "Apps/BaselineBench/Sources/OscillaSessionKit/"
CLI = "Apps/BaselineBench/Sources/oscilla/"
PROMPT, COMMAND = KIT + "PromptReader.swift", CLI + "Command.swift"
STOCK = {
    KIT + "Oscilla.swift": "2b4ae838c396c11148a3ccd0fad929b8ed07cd40fc7d7ba2199d917d0eb386ce",
    PROMPT: "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
    COMMAND: "9d742e17f1f636cbe17f7caf71100dda67e7297b78ed3473e5de12a9444ad5e0",
    CORE + "Backend.hpp": "e24a0b3ec948322d2b101e3c9a62151d1292bec1ea8b45d4e01907863a8a882a",
    CORE + "Checkpoint.mm": "3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    CORE + "Engine.cpp": "380b5b2895d877c521c6c335ef6245de695629e5dcce06ab991a3d6680af118f",
    CORE + "Metal/LongContext.hpp": "7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c",
    CORE + "Metal/MetalBackend.mm": "f01760d05814618182d94db10cbb72b725dd13a86e97310e5eaca67f54838c6e",
    CORE + "Metal/WideNorm.hpp": "c68543bba023b3fe4868ce2acd2e1b65cbc02c5f1b294c3b439b20c8cf05b4c6",
    CORE + "PromptProjection.cpp": "6ed805f41d51ae6fc69fac40be93b1b3efc3cf365e310f22d2402cbe5087f301",
    CORE + "include/OscillaEngine.h": "b7789002c9d87f7c4f783e01f7a47b4730bb8449a4136078f3cc97c356dac5f7",
}
TRANSFORM = "8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64"
NATIVE32 = {
    CORE + "Engine.cpp": "452ee73daf90fc8475948f22f2df1c7ae5d0f72b4012d56deb1c5097dd214dfc",
    CORE + "Metal/MetalBackend.mm": "bb2380a910066b0cefb7d230edeb2362d251399753f1a70bdfdc7ac091bf9930",
    CORE + "Metal/LongContext.hpp": "2af1add6f8fc55897fd7e5bf2fdebbedcc480d514a6bb925e44320095f4fad16",
}

# The precision registration plus the original 8192 baseline. Each identity
# covers the exact file, including its final LF for project prompts.
PRECISION = "3ae770d31b941c01ff88f3f63a9db79aebfaf8125139ad8860e4f1d204326631"
PROJECT = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
PROMPTS = {
    "8192/baseline": "05cc02989f4260066170adb39bb6a392f93e4ca114257f19cb8d2f5f3baddb77",
    "32704/archive_dictionary": "05cc91505cbdbc8eefd908023cd56bf20d99f31c1b14151d63fc11845f406d69",
    "32704/archive_logbook": "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "32704/held_out_dictionary": "e966a29d56aca4218969d73f18f3ec1a5ab9b9998355c6e97b47bea2a33d906c",
    "32704/held_out_logbook": "534be9ef0b589e26101507d005bfa077f9903ed201f8fbe57cfaf1839cd6e0e4",
    "32704/baseline": "7cc157613709007b0c0d91db98203bc9ae09d4c9abc50eebe0f3acfd5ec6ad00",
    "32704/agent_a": "52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23",
    "32704/agent_b": "541d71c0db95154ad460e0c92db3fea2292990133c277c617d750829e731a3b7",
    "32704/chat": "5d5f8b004688db62f2d94f61cdefe2ece88b6c0dada3a72519e6c03425ec31c0",
}
MODEL = {
    "added_tokens.json": "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "config.json": "f6a86cac8d4814282861df89eea3ddfe6a80d9e953bb5d1bcf717bd8be030fc2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model-00001-of-00002.safetensors": "5795efcfc7c96fd273e600562e8b111bfcc427415de9001d0a07e70cd99cff19",
    "model-00002-of-00002.safetensors": "7f09c2842d95dff6e0d3ab6328038ba25ab57f515732709a3f1f3951f317f268",
    "model.safetensors.index.json": "eb522fa2269e4a958bf625765bccde4a0677895a09eed23cdd8d1760dfc0259c",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def digest(data):
    return sha256(data).hexdigest()


def hashes(files):
    return {key: digest(data) for key, data in files.items()}


def require_pins(files, pins):
    if set(files) != set(pins) or hashes(files) != pins:
        raise ValueError("Unexpected source paths or contents")


def stock():
    def git(*args):
        env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
                   GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
        return subprocess.check_output(["git", "-C", ROOT, *args], env=env)

    rows = git("ls-tree", "-r", REV, "--", KIT, CLI, CORE).decode().splitlines()
    if (not all(row.startswith("100644 blob ") for row in rows)
            or sorted(row.split("\t", 1)[1] for row in rows) != sorted(STOCK)):
        raise ValueError("Changed stock tree")
    files = {name: git("show", REV + ":" + name) for name in STOCK}
    require_pins(files, STOCK)
    return files


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Unmatched Swift source anchor")
    return text.replace(before, after)


def cache32(source):
    text = once(source.decode(), "QuantizedKVCache(groupSize: 64, bits: 4)",
                "QuantizedKVCache(groupSize: 32, bits: 4)")
    return once(text, "[(16, .uint32), (2, .bfloat16), (2, .bfloat16)]",
                "[(16, .uint32), (4, .bfloat16), (4, .bfloat16)]").encode()


def command(source, template, group):
    # Preserve the CLI's timing boundary, text assembly and exact result keys.
    text = source.decode()
    turn = dedent(text[text.index("            func runTurn("):text.index("            var output = try runTurn")])
    turn = once(turn, "independent: Bool = false, ", "")
    turn = once(turn, "fixed: !stopAtEOS, independent: independent", "fixed: true, independent: false")
    turn = once(turn, "let memory = ProcessMemorySnapshot.take()", """let memory = try ProcessMemorySnapshot.take()
    guard result.ids.count == limit, result.reused == 0 else { throw EngineError("Incomplete fresh probe") }""")
    turn = once(turn, '"kv_bits": kvBits,', '"kv_bits": kvBits, "kv_group_size": groupSize,')
    prompts = "\n".join(f'        "{pin}": {name.split("/")[0]},' for name, pin in sorted(PROMPTS.items()))
    metadata = "\n".join(f'        "{name}": "{pin}",' for name, pin in sorted(MODEL.items())
                         if not name.endswith(".safetensors"))
    text = once(template.decode(), "@GROUP@", str(group))
    text = once(text, "@PROMPTS@", prompts)
    text = once(text, "@METADATA@", metadata)
    return once(text, "@TURN@", indent(turn.rstrip(), "        ")).encode()


def render(group, metal=None):
    if type(group) is not int or group not in (32, 64) or (group == 32) != (metal is not None):
        raise ValueError("Only G32 takes and requires the pinned Metal transform")
    files = stock()
    tools = {name: (HERE / name).read_bytes() for name in ("stage.py", "Probe.swift.in", "build.sh")}
    if group == 32:
        metal = Path(metal).resolve(strict=True)
        tools["ProjectG32Metal/stage.py"] = metal.read_bytes()
        if digest(tools["ProjectG32Metal/stage.py"]) != TRANSFORM:
            raise ValueError("Unregistered Metal transform")
        files = runpy.run_path(str(metal))["transform"](files)
        require_pins(files, {**STOCK, **NATIVE32})
        files[PROMPT] = cache32(files[PROMPT])
    files[COMMAND] = command(files[COMMAND], tools["Probe.swift.in"], group)
    files["build.sh"] = tools["build.sh"]
    receipt = dict(schema=1, source=REV, input=STOCK, output=hashes(files), generator=hashes(tools),
                   kv_bits=4, kv_group_size=group, row_bytes=40*8*2*(64+4*(128//group)),
                   weight_group_size=64, forced_predictions=64, precision_plan=PRECISION,
                   project_plan=PROJECT, prompts=PROMPTS, model=MODEL)
    return files, (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()


def stage(group, output=None, metal=None):
    files, receipt = render(group, metal)
    if output is not None:
        out = Path(output).absolute()
        if ".build" not in out.parent.parts or ".." in out.parts or out.resolve() != out:
            raise ValueError("Choose a new private directory under .build")
        out.mkdir(mode=0o700, parents=True)
        for name, data in {**files, "stage.json": receipt}.items():
            path = out / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(data)
    return digest(receipt)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", type=int, choices=(32, 64))
    cli.add_argument("--metal", type=Path, help="Pinned ProjectG32Metal/stage.py for G32 only")
    cli.add_argument("--out", type=Path, help="New directory below .build. Omit for an in-memory check.")
    args = cli.parse_args()
    print(stage(args.group, args.out, args.metal))
