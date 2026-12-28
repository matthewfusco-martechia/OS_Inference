"""Single overlay on the pinned BF16 decode screen. Never patch the engine checkout."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ProjectStandardDecode"
PARENT = "7663f3674cc32a4ad1925ab64f1f7b6d29141c9cb2519a9f5ea3be07d09bfb55"
PINS = {
    "stage.py": "e19178087bab203ca4a680ecaf25e1553e433e75d7ce47cf042a75844e47d69f",
    "screen.py": "9b2ef1427596434e1e624ee8fcd34c24f180791c0be6400c2ff99360804813dd",
    "probe.mm": "c1c7a77b6b7dc4dbf705144c8c01bd3cad8cd258773c9521382c464abbf7cd01",
}
for name, pin in PINS.items():
    p = BASE / name
    if p.is_symlink() or sha256(p.read_bytes()).hexdigest() != pin:
        raise ValueError("changed parent " + name)

B = runpy.run_path(str(BASE / "stage.py"))
digest, encode, check, one = [B[k] for k in ("digest", "encode", "check", "one")]
OLD, NEW = B["NAME"], "osc_merge_shuffle"


def shuffle(src):
    check(src.count(OLD) == 3 and src.count("fast::exp(") == 2, "unexpected prior shader")
    src = one(src.replace(OLD, NEW), """    U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_gid] - max_score);""",
        """    U lane_factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += lane_factor * sums[simd_lid + BN * b];
    U factor = simd_shuffle(lane_factor, static_cast<ushort>(simd_gid));""")
    return one(src, """    maxs += BN;
    sums += BN;
    partials += BN * D;
  }""", """    partials += BN * D;
  }
  sum_exp_score = simd_sum(sum_exp_score);""")


def probe():
    host = (BASE / "probe.mm").read_text()
    return one(one(host, "planes.metal", "shuffled.metal"), OLD, NEW).encode()


def files(engine):
    data = B["files"](engine)
    check(digest(B["manifest"](data)) == PARENT, "changed original screen")
    shader = shuffle(data.pop("planes.metal").decode())
    data["shuffled.metal"] = shader.encode()
    data["probe.mm"] = probe()
    backend = B["read"](engine)[B["BACKEND"]]
    data["opt-in.diff"] = one(B["patch"](backend, shader), OLD, NEW).encode()
    return data


def manifest(data):
    return encode(dict(schema=1, name=NEW, parent=PARENT, scripts=PINS,
                       generator=digest(Path(__file__).read_bytes()),
                       staged={name: digest(raw) for name, raw in data.items()}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = files(args.engine)
    seal = manifest(payload)
    if args.out:
        check(args.out.resolve() == args.out.absolute() and args.engine.resolve() not in args.out.resolve().parents,
              "use a new output outside the control checkout")
        args.out.mkdir(mode=0o700, parents=True)
        for name, data in {**payload, "manifest.json": seal}.items():
            with (args.out / name).open("xb") as f:
                f.write(data)
    print(digest(seal))
