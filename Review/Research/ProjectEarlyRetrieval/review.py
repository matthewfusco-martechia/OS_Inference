"""Model-free state checks for early keys. The caller owns scoring and process receipts."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/"docs/prefill/project-cycle2/evidence/order-01"
INDEX = "e0c4ebd07bb8ded88097359e6430660466ff230ea436911601c9b43b7e3a0c6c"
LOGICAL = "107b2cc23f6428ba1fbc11c6656573b8eb814b6ac4d41fc2cef67a59d743d634"
STAGE = "f0dc7a74a5337d84e3f7e0d35dec5c1df710975c4b6dd23ce7bb8bbcdd1f1524"
PROMPTS = {
    "sham": "12e989659d4f8da91b0b97d3625a492036c0928dca5872118bbdf24bc30ee5af",
    "original": "229f084a4246613c7c7df4507b2611fca60e984d61174e853deb91239f88b1b8",
    "exchange": "72f8f8c00ef7c0a03bc0e7aa47fb6d9db2ee79955b79ae263f12fea897ca3ac1",
}
MODES = ("reference","shadow","bf16")
N, WIDTH, PITCH = 32704, 2044, 33792
CHUNKS = [WIDTH]*15 + [2043,1]
VISITS = 40 * 63 * 8 * 64
ROUTE = dict(engine="oscilla-cpp-metal", prefill="mlx", prefill_step=2048,
             dense_prefill=False, split_prefill=False, grouped_prefill=False,
             split_projections=0, overlapped_attention=0, reused_tokens=0, kv_bits=4,
             kv_group_size=dict(key=32, value=64), kv_allocated_bytes=48640*PITCH)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin):
    require(path.resolve() == path and path.is_file() and path.stat().st_size < 2**21, "unsafe audit input")
    raw = path.read_bytes()
    require(digest(raw) == pin, "changed "+path.name)
    return raw


path = HERE.parent/"ProjectActiveKV/logical.py"
read(path, LOGICAL)
kv = runpy.run_path(str(path))


def authorize(case, raw):
    require(case in PROMPTS and digest(raw) == PROMPTS[case], "unauthorized prompt")
    ids = json.loads(raw)
    require(len(ids) == N and all(type(t) is int and 0 <= t < 151936 for t in ids), "prompt extent")


def anchors(case):
    index = json.loads(read(ARCHIVE/"index.json", INDEX))
    i = {"original":1,"exchange":2,"sham":5}[case]
    def get(name):
        return json.loads(read(ARCHIVE/"data"/name, index["files"][name]))
    plan = get("plan.json")
    job = plan["jobs"][i]
    require(job["index"] == i and job["name"] == case and job["group"] == "k32"
            and job["n"] == N and job["prompt_file_sha256"] == PROMPTS[case], "order identity")
    ids = get(f"{i:02}.result.json")["token_ids"]
    report = json.loads(read(ARCHIVE/"verified.json", index["report_sha256"]))
    row = report["cases"][i]
    require(report["complete"] and not report["failures"] and row["name"] == case and row["arm"] == "k32"
            and len(ids) == 64 and row["predictions_sha256"] == digest(compact(ids)), "order anchor")
    return ids


def receipt(case, mode, sidecar, sample):
    require(case in PROMPTS and mode in MODES, "request identity")
    capture = mode != "reference"
    if capture:
        require(kv["stamp"](sidecar) and kv["stamp"](sample) and sidecar != sample, "sidecar witness")
    else:
        require(sidecar is None and sample is None, "reference read sidecar")
    return dict(schema=1, mode=mode, prompt_sha256=PROMPTS[case], chunks=CHUNKS.copy(),
                captures=[[32640,32703],[32703,32704]] if capture else [],
                first_decode=N, last_decode=N+62, sidecar_bytes=5242880 if capture else 0,
                witness_bytes=4*VISITS if capture else 0, visits=VISITS if capture else 0,
                bf16_visits=VISITS if mode=="bf16" else 0, sidecar_sha256=sidecar, sample_sha256=sample)


def verify(row, case, mode):
    marker = row["early_keys"]
    expected = receipt(case, mode, marker["sidecar_sha256"], marker["sample_sha256"])
    require(compact(marker) == compact(expected), "early key fields")
    require(compact({k:row[k] for k in ROUTE}) == compact(ROUTE)
            and type(row["native_active_rows"]) is int and row["native_active_rows"] == N+63, "route drift")
    if row.get("prompt_ids") is not None:
        authorize(case, compact(row["prompt_ids"]))
    state = kv["verify"](row["active_kv"],"k32",PROMPTS[case],N)
    ids, old = row["token_ids"], anchors(case)
    require(type(ids) is list and len(ids)==64 and all(type(t) is int and 0<=t<151936 for t in ids),
            "forced stream")
    require(ids[0] == old[0], "changed MLX first ID")
    require(mode=="bf16" or ids == old, "reference or shadow diverged")
    stop = next((j for j,t in enumerate(ids) if t in (151643,151645)), None)
    return dict(case=case, mode=mode, prompt_sha256=PROMPTS[case], predictions_sha256=digest(compact(ids)),
                stop_index=stop, stop_id=None if stop is None else ids[stop], **state)


def compare(case, reference, shadow, candidate=None):
    base = verify(reference, case, "reference")
    verify(shadow, case, "shadow")
    a, b = reference["active_kv"], shadow["active_kv"]
    kv["compare"](a,b)
    result = dict(case=case, controls_match=True, prompt_sha256=PROMPTS[case], candidate_checked=False,
                  prefill_sha256=base["prefill_sha256"], reference_final_sha256=base["final_sha256"])
    if candidate is None:
        return result
    measured = verify(candidate, case, "bf16")
    c = candidate["active_kv"]
    require(kv["same"](a["prefill"],c["prefill"]), "different prompt KV")
    for key in ("sidecar_sha256","sample_sha256"):
        require(shadow["early_keys"][key] == candidate["early_keys"][key], "different "+key)
    old, new = reference["token_ids"], candidate["token_ids"]
    differences = [j for j,(x,y) in enumerate(zip(old,new,strict=True)) if x!=y]
    changed_planes = [j for j,(x,y) in enumerate(zip(a["final"]["planes"],c["final"]["planes"],strict=True))
                      if x!=y]
    # Layer 0 appends its own keys and values upstream of attention. Its
    # consumed input sequence excludes the 64th proposal.
    if old[:-1] == new[:-1]:
        require(not set(changed_planes).intersection(range(6)), "same IDs changed layer 0")
    else:
        require(changed_planes, "different consumed IDs with identical final state")
    result.update(candidate_checked=True, candidate_final_sha256=measured["final_sha256"],
                  changed_final_planes=changed_planes, differing_indices=differences,
                  first_difference=differences[0] if differences else None,
                  same_prefix_to_42=old[:42]==new[:42], proposal_42=new[42],
                  same_prefix_to_48=old[:48]==new[:48], candidate_stop_index=measured["stop_index"])
    return result
