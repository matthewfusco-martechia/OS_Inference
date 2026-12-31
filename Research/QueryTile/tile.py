"""One synthetic A16x16, B32x16 and its exact A @ B.T. No device interface."""
from hashlib import sha256
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
PARITY = "Review/Research/ProjectMatrixParity/"
FIXTURE = "Research/RelayRoles/fixture.hpp"
OUTCOME = "Research/RelayOutcome/record.json"
HOT = "Review/scripts/first_read/project_hot.metal"
FRAG = "Review/Research/RegisteredSources/M5AttentionNextSource.swift"
PINS = {
    FIXTURE: "56f4ae9702b089cdf0756540ef2be0440668466f2b011a9fd53530da067ecb84",
    OUTCOME: "1df8bf202154fb672d5617b1b7056ab2f300d327322e323400ac50e0711e4814",
    "Research/RelayRoles/roles.mm": "7aaee5bad404b2f0e4ead149544fc5ed62405cd52063c5090afda7dc8f436211",
    "Research/RelayRoles/control.py": "f440d174ec294b07b3dcd565e1a8f95402f68f628fe661575c6a9dab826e1d6c",
    "Research/RelayRoles/README.md": "cce78ad945a55784e3036ee68de7e822a767a37bbc55e818f65e01f7b23e4e75",
    PARITY+"capture.metal": "241f26e9f6cbaf90539edd76a43a8b9780073429faed02ef3bc0549757dcf4a3",
    PARITY+"capture.mm": "db03bfe0fe928e1ea6ea96e7fe7136c293eb694995ebf81e435054649b86f92d",
    PARITY+"trial.py": "cf0339cb0de3c8c64e94c5b29d7ae076249e57ea2692c158274e681a5be88d51",
    PARITY+"build.sh": "76272ccc65ebf153e593e15c3a6aa52ee7453551dc45f50f28363283ac528efc",
    HOT: "b03ffee758afb66f8ec96226f54a6a4ff88e1e215ee9546e4e44e965c1a3f443",
    FRAG: "7f15d58f1b7c5bd3102eec0241b3c75833956e56d8e2787415ee6851f2a2e040",
}
SHADER = "f45144477064a7f513cb1970960d09b6975d39a6c24a56471c9e0b9a33cd1d44"
INPUT = "a601ba8d687c187779b9f603b0caaacd67e1a2cce864ad8093e2bdf4fe673089"
IDEAL = "98908b422262da831a62e32a526d83c6fb2bbde9a6f7e598d1851029f4112fa3"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return sha256(b).hexdigest()


def checked(path, pin):
    p = ROOT/path
    need(p.resolve(strict=True) == p and p.is_file(), "source path")
    raw = p.read_bytes()
    need(digest(raw) == pin, "source digest " + path)
    return raw


def verify_capture(src):
    text = src[FRAG]
    i = text.index("METAL_FUNC static constexpr void mma(")
    mma = text[text.rindex("  template <",0,i):text.index("\n  }",i)+4]
    need(digest(mma.encode()) == "6da6be0cc180cfb1faffa5d31147e73d31485e0c5d5bc6c83e0892bcb4b7d8b2",
         "fragment identity")
    head = src[HOT].split("// @KERNEL_BEGIN\n")[0]
    head = head.replace("  // @PINNED_HELPER", "  // MLX NAX fragment helper, Copyright © 2025 Apple Inc.\n"+mma)
    # The original stages retain two newlines between the helper and capture kernel.
    program = head+"\n\n"+src[PARITY+"capture.metal"]
    need(digest(program.encode()) == SHADER and f'GEN = "{SHADER}"' in src[PARITY+"trial.py"],
         "registered capture")
    host = src[PARITY+"capture.mm"]
    need("opts.languageVersion=MTLLanguageVersion4_0;" in host and "newLibraryWithSource:code" in host
         and "fastMathEnabled" not in host and "mathMode" not in host, "runtime compile mode")
    flags = src[PARITY+"build.sh"].split(' -o sme-parity')[-1]
    need(all(flag in flags for flag in ("-std=c++20","arm64-apple-macos26.0","-O3","-fobjc-arc",
         "-fblocks","-fno-modules","capture.mm")), "host flags")
    need("-std=metal4.0 -fno-fast-math" in src["Research/RelayRoles/README.md"], "role compile mode")


def mix(v):
    v = ((v ^ (v >> 16))*0x7feb352d) & 0xffffffff
    v = ((v ^ (v >> 15))*0x846ca68b) & 0xffffffff
    return v ^ (v >> 16)


def bf16(x):
    u, = struct.unpack("<I",struct.pack("<f",x))
    return (u+0x7fff+((u>>16)&1))>>16


def original_tile():
    """Return only the packed capture input. Preserve the original 5120 reduction pitch."""
    checked(FIXTURE,PINS[FIXTURE])
    a = [bf16((mix(r*5120+k+1234567)%255-127)/128) for r in range(16) for k in range(16)]
    b = []
    for c in range(32):
        meta = mix(c*80+98627)
        scale = (129+(meta&63))/65536
        bias = -(128+((meta>>6)&63))/8192
        for j in (0,1):
            word = mix(c*640+j+12711111)
            for shift in range(0,32,4):
                b.append(bf16(((word>>shift)&15)*scale+bias))
    raw = struct.pack("<768H",*a,*b)
    need(digest(raw) == INPUT, "first tile")
    return raw


def scalar(raw):
    """Independent ideal output from decoded ABI bytes, never an observed Metal result."""
    need(type(raw) is bytes and digest(raw) == INPUT, "input identity")
    def integer(u, scale):
        value, = struct.unpack("<f",struct.pack("<I",u<<16))
        need((value*scale).is_integer(), "nonintegral operand")
        return int(value*scale)
    words = struct.unpack("<768H",raw)
    a = [integer(v,128) for v in words[:256]]
    b = [integer(v,65536) for v in words[256:]]
    totals = []
    bound = 0
    for r in range(16):
        for c in range(32):
            terms = [a[r*16+k]*b[c*16+k] for k in range(16)]
            bound = max(bound,sum(map(abs,terms)))
            totals.append(sum(terms))
    need(bound < 2**24 and 0 not in totals, "inexact or ambiguous zero")
    target = struct.pack("<512f",*(v/2**23 for v in totals))
    need(digest(target) == IDEAL, "scalar digest")
    return target,bound


def compare_words(candidate, reference):
    """Compare two supplied blocks without claiming provenance for either."""
    for block in (candidate,reference):
        need(type(block) is bytes and len(block)==2048, "one complete FP32 tile required")
        need(all((v & 0x7f800000)!=0x7f800000 for v in struct.unpack("<512I",block)), "nonfinite")
    bad = [i for i in range(512) if candidate[4*i:4*i+4] != reference[4*i:4*i+4]]
    return dict(different=len(bad),first_rc=divmod(bad[0],32) if bad else None)


def report():
    src = {name:checked(name,pin).decode() for name,pin in PINS.items()}
    verify_capture(src)
    rec = json.loads(src[OUTCOME])
    failure = rec["roles"]
    need(rec["decision"]=="retired" and failure["complete_fp32_words_retained"] is False
         and failure["byte_index"]==0 and failure["first_column"]==0, "evidence scope")
    raw = original_tile()
    ideal,bound = scalar(raw)
    return dict(input_sha256=digest(raw),scalar_sha256=digest(ideal),max_abs_sum_units=bound,
                scalar_first_fp32=ideal[:4][::-1].hex(),capture_shader_sha256=SHADER,
                original_helper_measurement=None,role_control_tile=None,relay_tile=None,
                observed_low_byte=dict(role_control=failure["control_byte"],relay=failure["relay_byte"]),
                role_word_agreement=None,device_eligible=False,timing_eligible=False)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True))
