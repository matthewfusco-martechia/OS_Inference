"""Offline source reconstruction and known-input verification. Never execute trial code."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"retry.py"))
X, require = R["X"], R["require"]
G = X["G"]
STOCK = "f00d709deaa8706401529fdce26e18aec89fdb4e"
DESIGN = "f4878be22717e54d2ad35cbaf69ab62bba68a6d2008f25f76b31de43d90bf526"


def compose(repo):
    with TemporaryDirectory() as tmp:
        source = Path(tmp).resolve()
        for key, expected in G["inputs"]().items():
            raw = subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch",
                                           "-C", str(repo), "cat-file", "blob", STOCK+":"+key])
            require(X["digest"](raw) == expected, "stock source drift")
            path = source/key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return G["compose"](source)


def inputs(ctx, tokenizer, expected):
    tok_sha = ctx["old"]["inputs"]["tokenizer.json"]
    X["_load"](tokenizer, tok_sha, 64 << 20)
    op = ctx["operand"]
    primary = X["S"]["Study"](tokenizer, (X["BANK"]/X["OPERAND"]/"data", op["pin"], op["evidence"]))
    report = primary.replay(X["BANK"]/X["FIT"]/"data", X["PARENT_PIN"], evidence=X["PARENT_EVIDENCE"])
    require(X["_report"](report) == expected, "parent replay drift")

    def bind(fn, **changes):
        result = X["S"]["bind"](fn, **changes)
        result.__defaults__, result.__kwdefaults__ = fn.__defaults__, fn.__kwdefaults__
        return result

    load = X["_reader"](X, ctx, primary, bind)
    prompts = {"32704/"+key: X["digest"](load(key)) for key in X["NAMES"]}
    require(prompts == G["prompts"](ctx["anchor"]), "prompt mismatch")
    X["_load"](tokenizer, tok_sha, 64 << 20)
    return prompts


def verify(repo, trial, tokenizer):
    files, manifest = compose(repo)
    slot = trial/".build/fit"
    G["check"](slot/"stage.json", G["STAGE"])
    for key, data in files.items():
        G["check"](slot/key, X["digest"](data))
    plan_raw = X["_load"](trial/"data/plan.json")
    plan = json.loads(plan_raw)
    ctx, _, _, expected = X["_parents"](X["_approval"](plan))
    binary = plan["registered_cli"]["k32"]
    require(plan_raw == X["encode"](X["registration"](ctx, G["STAGE"], binary)), "old plan drift")
    G["check"](slot/"oscilla", binary)
    G["check"](slot/"build-inputs.json", plan["build_inputs"])
    G["check"](HERE/"registration.json", DESIGN)
    design = R["register"](ctx)
    require(json.loads((HERE/"registration.json").read_bytes()) == design, "design drift")
    prompts = inputs(ctx, tokenizer, expected)
    require(manifest["prompts"] == prompts, "source allowlist drift")
    for job in design["jobs"]:
        require(job["prompt"] == prompts["32704/"+job["name"]], "position drift")
    return dict(stock_files=len(G["inputs"]()), generated_files=len(files),
                stage=G["STAGE"], output=G["MAP"], design=DESIGN,
                forced_binary_matches_prior_plan=True, parent_replay=True,
                known_prompts=len(prompts), inputs_per_phase=len(design["jobs"]),
                natural_binary_verified=False, launch_allowed=False)


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(s).resolve(strict=True) for s in sys.argv[1:])), sort_keys=True, indent=2))
