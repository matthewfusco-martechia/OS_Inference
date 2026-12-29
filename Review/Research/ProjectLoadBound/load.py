"""Offline bounds on explicit load payloads. No model or launch entry point."""
from hashlib import sha256
from pathlib import Path
import json
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PLAN = "docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json"
FLOOR = "Research/ProjectRouteBudget/result.json"
INSPECT = "scripts/project/registration.py"
LOADER = "Sources/OscillaEngine/Checkpoint.mm"
PROMPT = "Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift"
PINS = {
    PLAN: "4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440",
    FLOOR: "92a6b8d08bc971d969a80093a96a687b039673dc107327fb82d255d019749c8d",
    INSPECT: "e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5",
    LOADER: "3280fce6bbbe88e6f92497e2ff22f773d4c86981d94319d6f720aeb16c9c12cc",
    PROMPT: "0e0a5cf4e77fcb405eca146089f5b6b51ebab88dd4f8d120d717aa44a3978e0c",
    "Sources/OscillaEngine/Engine.cpp": "855a36323653e9f8be6705763ac4dae2a32e29d4886b0b7c92782ce19b2b0d5d",
    "Sources/OscillaEngine/Metal/MetalBackend.mm": "ab5e01fed3e5d182209bdfb7639af682331743c9273ecf4d0eb34e5b44674a16",
    "Research/ProjectBoundedRoute/route.py": "9e4191dbf2b9ffd76aa05ffc89995b3bbddcaea7440ad0a3dda759b40e25ad66",
}
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
CONFIG, INDEX = "config.json", "model.safetensors.index.json"
PAGE, HEADER_LIMIT, JSON_LIMIT = 16384, 100_000_000, 2**21


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    path = ROOT/name
    check(path.is_file() and path.resolve() == path, "ordinary files only")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "changed public input")
    return raw


def identity():
    raw = {name: read(name) for name in PINS}
    proof = json.loads(raw[FLOOR])["proof"]
    ck = json.loads(raw[PLAN])["checkpoint"]
    frames = b"".join(b"\x00\x00\x00\x20" + bytes.fromhex(ck["inputs_sha256"][k]) for k in ck["order"])
    check(proof["checkpoint"] == ck["checkpoint_sha256"] == sha256(frames).hexdigest()
          and len(ck["order"]) == len(set(ck["order"])) == 10 and tuple(ck["order"][-2:]) == SHARDS
          and proof["ac_plan"] == PINS[PLAN] and proof["matched_receipts"] == 3
          and not proof["dispatch_allowed"], "wrong provenance")
    check([page(x) for x in proof["shard_bytes"]] == proof["mapped_bytes"]
          and sum(proof["mapped_bytes"]) == proof["required_model_bytes"], "mapping geometry")
    return ck, proof


def page(x):
    return ((x + PAGE-1)//PAGE)*PAGE


def lengths(sizes, headers):
    check(len(sizes) == len(headers) == 2 and
          all(type(x) is int and 10 <= x <= 8589869056 for x in sizes), "shard size")
    check(all(type(h) is int and 0 < h <= min(size-8, HEADER_LIMIT)
              for size, h in zip(sizes, headers)), "unsupported header")


def payload(sizes, headers, config, index):
    """One native checkpoint load plus one Swift config read. Logical inputs only."""
    lengths(sizes, headers)
    check(all(type(x) is int and 0 < x <= JSON_LIMIT for x in (config, index)), "metadata size")
    return dict(header_copy_requests=sum(headers), native_metadata_inputs=sum(headers)+config+index,
                swift_config_input=config, no_release_input_sum=sum(headers)+2*config+index,
                dispatch_allowed=False, whole_device_bound_bytes=None)


class _Tally:
    """Pass through the original SHA-256 stream. Keep the 8-byte word only for each shard."""
    def __init__(self, checkpoint, sizes):
        self.names = ("probe", *checkpoint["order"])
        self.pins = {"probe": checkpoint["binary_sha256"], **checkpoint["inputs_sha256"]}
        self.ck = checkpoint["checkpoint_sha256"]
        self.sizes = list(sizes)
        self.active = None
        self.prior = None
        self.state = "initial"

    def hasher(self):
        tape = self.active
        check(tape is not None and len(tape) < len(self.names), "unexpected input")
        name = self.names[len(tape)]
        check(all(v is not None for v in tape.values()), "previous input not closed")
        tape[name] = None
        h, count, word = sha256(), 0, b""

        def update(block):
            nonlocal count, word
            check(tape is self.active and tape[name] is None and type(block) is bytes, "stale input")
            if name in SHARDS and len(word) < 8:
                word += block[:8-len(word)]
            h.update(block)
            count += len(block)

        def finish():
            check(tape is self.active and tape[name] is None and count > 0, "incomplete scan")
            digest = h.hexdigest()
            check(digest == self.pins[name], "changed input")
            tape[name] = (count, int.from_bytes(word, "little") if len(word) == 8 else None)
            return digest
        return SimpleNamespace(update=update, hexdigest=finish)

    def scan(self, original):
        check(self.state in ("initial", "held"), "completed or interrupted scan")
        first = self.state == "initial"
        self.state = "failed"
        self.active = tape = {}
        try:
            receipt = original()  # all existing file, lease and host checks must return first
            check(tuple(tape) == self.names and all(tape.values()), "missing input")
            check(receipt["checkpoint"] == self.ck and receipt["plan"] == PINS[PLAN]
                  and receipt["dispatch_allowed"] is False and receipt["whole_process_bound_bytes"] is None
                  and receipt["shard_bytes"] == self.sizes == [tape[k][0] for k in SHARDS], "scan identity")
            charge = payload(self.sizes, [tape[k][1] for k in SHARDS], tape[CONFIG][0], tape[INDEX][0])
            pair = json.dumps([receipt, charge], sort_keys=True, allow_nan=False)
            if first:
                self.prior, self.state = pair, "held"
            else:
                check(self.prior == pair, "changed postflight")
                self.state = "done"
            return receipt, charge
        finally:
            self.active = None


def _tap(lease, ck, sizes):
    """Private function bindings only. Keep the original registration function unmodified."""
    check(lease["ORDER"] == ck["order"] and lease["INPUTS"] == ck["inputs_sha256"], "registration")
    meter = _Tally(ck, sizes)
    fn = lease["inspect"]
    wrapped = FunctionType(fn.__code__, dict(fn.__globals__, sha256=meter.hasher),
                           fn.__name__, fn.__defaults__, fn.__closure__)
    return dict(lease, inspect=wrapped), meter.scan


def tapped_data(data):
    """Future BoundedRoute integration point before creating its observer. Does no scan."""
    ck, proof = identity()
    check(data["plan"]["checkpoint"] == ck, "foreign checkpoint")
    c = data["c"]
    source = c["lease"]["inspect"]
    check(Path(source.__code__.co_filename).resolve() == ROOT/INSPECT
          and source.__globals__.get("sha256") is sha256, "expected original inspector")
    lease, scan = _tap(c["lease"], ck, proof["shard_bytes"])
    return dict(data, c=dict(c, lease=lease)), scan


def required():
    """MetalBackend.load on the specific untied 151936-vocabulary profile."""
    kinds = {}

    def matrix(prefix, rows, cols):
        kinds[prefix+".weight"] = (rows, cols//8, True)
        for leaf in (".scales", ".biases"):
            kinds[prefix+leaf] = (rows, cols//64, False)
    d, k, mid = 5120, 1024, 17408
    matrix("model.embed_tokens", 151936, d)
    matrix("lm_head", 151936, d)
    kinds["model.norm.weight"] = (d, 0, False)
    for layer in range(40):
        p = f"model.layers.{layer}."
        for head in ("input_layernorm", "post_attention_layernorm"):
            kinds[p+head+".weight"] = (d, 0, False)
        for head in ("q", "k"):
            kinds[p+"self_attn."+head+"_norm.weight"] = (128, 0, False)
        for head in ("q", "k", "v", "o"):
            matrix(p+"self_attn."+head+"_proj", d if head in ("q", "o") else k, d)
        for role in ("gate", "up", "down"):
            rows, cols = (d, mid) if role == "down" else (mid, d)
            matrix(p+"mlp."+role+"_proj", rows, cols)
    return kinds


def nbytes(shape):
    rows, cols, packed = shape
    return rows * (cols or 1) * (4 if packed else 2)


def audit_views(sizes, headers, descriptors):
    """Optional stronger rule on authenticated native absolute offsets and tensor shapes.

    Requires the untied layout explicitly. A matching descriptor geometry by
    itself does not authenticate a file or establish no-copy behavior in MLX.
    """
    lengths(sizes, headers)
    need = required()
    spans = [[], []]
    seen = set()
    for name, shard, offset, rows, cols, packed in descriptors:
        check(name in need and name not in seen, "unknown or duplicate tensor")
        seen.add(name)
        check(type(rows) is type(cols) is int and type(packed) is bool
              and need[name] == (rows, cols, packed), "tensor geometry")
        length = nbytes(need[name])
        check(type(shard) is int and shard in (0, 1) and type(offset) is int and offset % 4 == 0
              and 8+headers[shard] <= offset <= sizes[shard]-length, "bad extent")
        spans[shard].append((offset, offset+length))
    check(seen == need.keys() and all(spans), "missing tensor or shard")
    for group in spans:
        ordered = sorted(group)
        check(all(u[1] <= v[0] for u, v in zip(ordered, ordered[1:])), "overlapping tensors")
    cap = sum(sizes) - 16 - sum(map(nbytes, need.values()))
    check(sum(headers) <= cap, "header capacity")
    return cap


def report():
    ck, proof = identity()
    sizes = proof["shard_bytes"]
    conservative = payload(sizes, [HEADER_LIMIT]*2, JSON_LIMIT, JSON_LIMIT)
    specs = required()
    total = sum(map(nbytes, specs.values()))
    layer = sum(nbytes(shape) for key, shape in specs.items() if key.startswith("model.layers.0."))
    check(len(specs) == 1007 and total == 40*layer + 2*(151936*5120*9//16) + 2*5120, "tensor arithmetic")
    mapped = proof["required_model_bytes"]
    return dict(schema=1, ac_plan=proof["ac_plan"], checkpoint=ck["checkpoint_sha256"],
                actual_header_sizes=None, ac_binary_equivalence_attested=False,
                model_mapping_bytes=mapped, reviewed_source_with_bounded_metadata=conservative,
                conditional_untied_layout=dict(required_tensors=len(specs), one_copy_bytes=total,
                    one_layer_copy_bytes=layer, max_header_if_all_disjoint=sum(sizes)-16-total,
                    mapping_plus_one_full_copy=mapped+total,
                    max_extra_whole_layer_copies_before_12gib_ignoring_all_else=((12<<30)-1-mapped)//layer),
                dispatch_allowed=False, whole_device_bound_bytes=None)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
