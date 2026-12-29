"""Finite CPU witnesses and an offline adapter for the registered K16 comparison."""
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
import re
import runpy
import struct


REVIEW = Path(__file__).resolve().parents[2] / "Review"
TRIAL = "Research/ProjectMatrixParity/trial.py"
SOURCES = {
    TRIAL: "cf0339cb0de3c8c64e94c5b29d7ae076249e57ea2692c158274e681a5be88d51",
    "Research/ProjectHalfExact/proof.py": "0358aac7b4b0c2917139da7ea0b49442b873ea0787037671884c08ae2b51c468",
    "Research/ProjectColumnSplit/Suffix.inc": "2eac6e6bf614c177c56366724df2d24931342231f92dc70506ddb11d6074e4a6",
    "Research/ProjectSMEParity/sme.cpp": "b2f99ffc1c862fa6d34d6055e6410b07c3a35a1712e760f077cf711fa377633a",
    "scripts/first_read/m5_extended.py": "20943f91763d74136af960d4353b4395ba88c20fbf9966e62b05ea7cfd433926",
    "scripts/first_read/M5Unified.swift": "db61d7237935a8e00a9d7c1d24553ec88ea94ebda7e5186f9d71410d897fc0e0",
    "scripts/first_read/M5UnifiedFFN.swift": "df6a0d6ea03922e6e4c0d502afd1227db7da6f1d55a2678d6e1e49dd9ccd04bf",
    "scripts/first_read/m5_packed_source.py": "3381f0f7e463b82d38720dd39361f0c1b005edfd62d9d017cbc2efb2ab9da04d",
    "scripts/first_read/m5_unified_fusion_source.py": "113f546aac742acd5fad7705e7412cc144dff7d9124a24c7ee62f6c042de173f",
}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def checked(name, digest):
    path = REVIEW / name
    require(path.resolve(strict=True) == path and path.is_file()
            and sha256(path.read_bytes()).hexdigest() == digest, "changed input " + name)
    return path


def trial():
    for name, pin in SOURCES.items():
        checked(name, pin)
    # The pinned parent verifies its case generators, capture sources and helper.
    # The optional replay below calls neither its stage nor its launcher.
    parent = runpy.run_path(str(REVIEW / TRIAL))
    parent["sources"]()
    return parent


def parity(parent, proof=None):
    """proof = (published records directory, externally trusted plan hash, evidence hash)."""
    if proof is None:
        return {"decision": "hold_missing_parity"}
    require(len(proof) == 3 and all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
                                    and x != "0"*64 for x in proof[1:]), "parity pins")
    box, pin, evidence = proof
    result = parent["replay"](Path(box).absolute(), pin, evidence)
    disposition = result["disposition"]
    require(result["pin"] == pin and result["evidence"] == evidence, "unbound replay")
    if disposition in ("arithmetic_mismatch", "oracle_failure"):
        decision = "retire_sme_path"
    elif disposition == "interrupted" or result["observed_on_ac"] is not True:
        decision = "hold_interruption_or_environment"
    else:
        require(disposition == "identical_fixture_words" and result["failure"] is None
                and result["pending"] == [] and result["all_cases"] is True
                and result["compared"] == len(result["checked"]) == 10
                and all(x["passed"] is True and x["failed_panels"] == 0 for x in result["checked"])
                and sum(x["panels"] for x in result["checked"]) == 1433
                and result["words_per_arm"] == 733696, "incomplete parity")
        decision = "packed_arithmetic_check_only"
    return dict(decision=decision, plan=pin, evidence=evidence, disposition=disposition,
                compared=result["compared"], words_per_arm=result["words_per_arm"],
                first=next((x["first"] for x in result["checked"] if x["first"]), None),
                failed_process=result["failure"], ac_and_zero_swap=result["observed_on_ac"])


def f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bf(x):
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    result = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    require(result & 0x7f80 != 0x7f80, "nonfinite BF16")
    return result


def value(word):
    require(type(word) is int and 0 <= word <= 65535 and word & 0x7f80 != 0x7f80,
            "invalid finite BF16")
    return struct.unpack(">f", struct.pack(">I", word << 16))[0]


def activate(g, u, sig):
    """Given a rounded sigmoid, reproduce the two remaining BF16 boundaries."""
    activated = bf(value(g) * value(sig))
    return activated, bf(value(activated) * value(u))


def verify_table(reference, worker):
    """Byte-string contract for a future route-matched Metal SiLU table and CPU copy.

    65,280 finite gate codes, both zeros included. Nonfinite lanes are never eligible.
    The caller must independently authenticate the origin of reference.
    """
    require(all(type(x) is bytes and len(x) == 2*65536 for x in (reference, worker)),
            "table extent")
    for g in range(65536):
        if g & 0x7f80 == 0x7f80:
            continue
        a, b = (struct.unpack_from("<H", x, 2*g)[0] for x in (reference, worker))
        require(a == b and a & 0x7f80 != 0x7f80, "SiLU word")
        if g in (0, 0x8000, 0x3fa0):
            require(a == (0x3f79 if g == 0x3fa0 else g), "SiLU anchor")
    return 65280


def sparse_prefixes(k, selected, inputs):
    """Group-64 affine4 with scale -1 and bias 15. Each row selects one channel."""
    require(k in (5120, 17408) and 0 <= selected < k, "projection geometry")
    packed = (1 << 32)-1 - (1 << (4*(selected % 8)))  # all F except one E
    state, prefixes = 0.0, []
    for begin in range(0, k, 16):
        for i in range(begin, begin+16):
            code = packed >> (4*(i % 8)) & 15 if i//8 == selected//8 else 15
            state = f32(state + value(inputs.get(i, 0)) * (15-code))
        prefixes.append(struct.pack("<f", state))
    return prefixes, bf(state)


def witness():
    """Only one nonzero product per K16, so no assumed within-panel reduction tree."""
    with localcontext() as ctx:
        ctx.prec = 40
        sigmoid = bf(float(1 / (1 + Decimal("-1.25").exp())))
    inputs = {63: bf(1.25), 64: 0x3f9f}
    gate, g = sparse_prefixes(5120, 63, inputs)
    up, u = sparse_prefixes(5120, 64, inputs)
    silu, act = activate(g, u, sigmoid)
    down, output = sparse_prefixes(17408, 17407, {17407: act})
    for stream, first, word in ((gate, 3, 0x3fa0), (up, 4, 0x3f9f), (down, 1087, 0x3f9b)):
        require(all(x == struct.pack("<I", 0 if i < first else word << 16)
                    for i, x in enumerate(stream)), "K16 prefix or affine nibble")
    require(output == act and sum(map(len, (gate, up, down))) == 1728, "sparse geometry")
    fused = bf(value(g) * value(sigmoid) * value(u))
    require((sigmoid, silu, act, fused) == (0x3f47, 0x3f79, 0x3f9b, 0x3f9a), "BF16 boundary")
    require(activate(0x8000, bf(1), bf(.5)) == (0x8000, 0x8000), "lost zero sign")
    exact = narrowed = 0.0
    for term in (1.0, 2**-9, -1.0):
        exact = f32(exact + term)
        narrowed = value(bf(narrowed + term))
    require(exact == 2**-9 and narrowed == 0 and bf(1.0) == bf(f32(1.0 + 2**-9)), "K16 carry")
    return dict(sparse_fp32_prefixes=1728, sigmoid=hex(sigmoid), silu=hex(silu), activation=hex(act),
                missing_silu_cast=hex(fused), correct_carry=hex(bf(exact)),
                narrowed_carry=hex(bf(narrowed)), signed_zero_checked=True,
                metal_table_observed=False, packed_parity_observed=False)
