"""Isolated single-turn native-position G64 probe for the nine prior precision cases."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = "a54ec18ffe24f3c909e9556471dc156ed9b3b61b872008831c7cba9d4768b4a5"
CHECKPOINT = "59f87f1f65d961c198cf7c93dee17b50d89be24c9d153157d16b15adaf19bea1"
CONTROL = "bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b"
HOST = "ea4d797dab2956c86fe779934454d9c66c41a3c52d3172ae1ea60a77b92dfc4f"
DOMAIN = dict(schema=1,checkpoint_sha256=CHECKPOINT,config_sha256=CONFIG,control_stage=CONTROL,
              rope="native",max_position_embeddings=40960,max_total_ids=32768,
              kv_bits=4,kv_group_size=64,chunk="balanced-2048-current-bf16",predictions=64,
              reuse=False,persistence=False)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()


SCOPE = digest(encode(DOMAIN))


def check(ok,message):
    if not ok:
        raise ValueError(message)


def once(text,before,after):
    check(text.count(before)==1,"unexpected range source "+before[:40])
    return text.replace(before,after)


def adapter(text):
    # The stock selector couples BF16 current rows to the extended profile.
    # Keep its arithmetic and balanced boundaries, changing just the RoPE policy.
    text = once(text,"        let extended = kvBits == 4 && c.yarn_factor > 1",
                """        guard kvBits == 4, c.yarn_factor == 1, c.context == 40960,
              c.layers == 40, c.kv_heads == 8, splitCount == nil,
              !independent, cache.isEmpty, priorChunks == nil, prefillStep == 2048,
              limit == 64, prompt.count == 8192 || prompt.count == 32704,
              prompt.count + limit <= 32768,
              osc_begin_native_range(native, prompt, prompt.count, UInt32(limit), "@SCOPE@")
        else { throw EngineError("Fresh native-range authorization required") }
        let extended = true""".replace("@SCOPE@",SCOPE))
    text = once(text,"        let input = LMInput(tokens:",
                """        guard reused == 0, width == (prompt.count == 8192 ? 2048 : 2044)
        else { throw EngineError("Changed native-range boundaries") }
        let input = LMInput(tokens:""")
    return once(text,"        if (independent || reused == 0), extended, prompt.count > prefillStep, let width {\n"
                "            priorChunks = (width, (prompt.count - 1) / width * width)\n        }",
                "        osc_reset(native)")


DECLARE = """bool osc_begin_native_range(OscModel *m, const uint32_t *prompt, size_t count,
                            uint32_t limit, const char *scope)"""


def engine(text):
    text = once(text,"#include <algorithm>","#include <algorithm>\n#include <cstring>")
    text = once(text,"    std::vector<uint32_t> prefix;",
                """    std::vector<uint32_t> prefix;
    std::vector<uint32_t> authorized;
    bool consumed = false;""")
    text = once(text,"        m->gpu = makeMetal(m->weights, kernels);",
                """        const auto& cfg = m->weights.config;
        require(cfg.yarn_factor == 1.0f && cfg.context == 40960 && cfg.layers == 40 && cfg.kv_heads == 8,
                "Expected the aligned native position profile");
        m->gpu = makeMetal(m->weights, kernels);""")
    begin = text.index("void osc_reset(")
    end = text.index("bool osc_generate(",begin)
    text = text[:begin]+DECLARE+""" {
    if (!m || m->consumed || !prompt || !scope || limit != 64 ||
        (count != 8192 && count != 32704) || count + limit > 32768 ||
        std::strcmp(scope, "@SCOPE@") != 0 ||
        m->weights.config.yarn_factor != 1.0f || m->weights.config.context != 40960) return false;
    m->consumed = true;
    try {
        m->authorized.assign(prompt, prompt + count);
        return true;
    } catch (...) {
        m->authorized.clear();
        return false;
    }
}
void osc_reset(OscModel *m) { m->prefix.clear(); m->authorized.clear(); }
size_t osc_reusable(const OscModel *, const uint32_t *, size_t) { return 0; }

""".replace("@SCOPE@",SCOPE)+text[end:]
    return once(text,"        auto c = m->weights.config;",
                """        auto c = m->weights.config;
        std::vector<uint32_t> permitted;
        permitted.swap(m->authorized);
        require(m->consumed && m->prefix.empty() && permitted.size() == count &&
                (count == 8192 || count == 32704) && limit == 64 && count + limit <= 32768 &&
                c.yarn_factor == 1.0f && c.context == 40960 && kvCount == 6*c.layers &&
                capacity == ((count+limit+1024+511)/512)*512 &&
                std::equal(permitted.begin(), permitted.end(), prompt),
                "Decode authorization or cache profile mismatch");""")


def command(text,old_config):
    text = once(text,old_config,CONFIG)
    text = once(text,'    static let groupSize = 64',
                '    static let groupSize = 64\n    static let nativeScope = "'+SCOPE+'"')
    text = once(text,'args.count == 7','args.count == 9')
    text = once(text,'["--kv-bits", "4", "--max-tokens", "64"]',
                '["--kv-bits", "4", "--max-tokens", "64", "--native-range", nativeScope]')
    text = once(text,'guard let length = prompts[sha256(data)] else',
                'guard let length = prompts[sha256(data)], length + 64 <= 32768 else')
    return once(text,'        let output = try runTurn { ids }',
                """        var output = try runTurn { ids }
        output["position_scope"] = nativeScope
        output["cache_identity"] = nativeScope + "/" + sha256(data)""")


def render():
    host = ROOT/"Research/ProjectG32Host/stage.py"
    check(host.resolve()==host and digest(host.read_bytes())==HOST,"unknown G64 generator")
    h = runpy.run_path(str(host))
    files,raw = h["render"](64)
    check(digest(raw)==CONTROL,"unknown G64 probe")
    manifest = json.loads(raw)
    manifest["model"]["config.json"] = CONFIG
    head = h["CORE"]+"include/OscillaEngine.h"
    cpp = h["CORE"]+"Engine.cpp"
    files[head] = once(files[head].decode(),"void osc_reset(OscModel *model);",
                       DECLARE+";\nvoid osc_reset(OscModel *model);").encode()
    files[cpp] = engine(files[cpp].decode()).encode()
    files[h["PROMPT"]] = adapter(files[h["PROMPT"]].decode()).encode()
    files[h["COMMAND"]] = command(files[h["COMMAND"]].decode(),h["MODEL"]["config.json"]).encode()
    manifest["generator"]["ProjectNativeRange/stage.py"] = digest(Path(__file__).read_bytes())
    manifest.update(parent=CONTROL,position_scope=SCOPE,cache_profile=DOMAIN,output=h["hashes"](files))
    return files,encode(manifest)


def stage(out=None):
    files,receipt = render()
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve()==out,
              "fresh private directory under .build required")
        out.mkdir(parents=True,mode=0o700)
        for name,data in {**files,"stage.json":receipt}.items():
            path = out/name
            path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
            with path.open("xb") as f:
                os.fchmod(f.fileno(),0o700 if name=="build.sh" else 0o600)
                f.write(data)
    return digest(receipt)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    print(stage(args.out))
