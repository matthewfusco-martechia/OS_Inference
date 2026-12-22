"""Isolate Inkling kernel choices in the per-request child process."""

import os

PROFILES = {
    "standard": "control",
    "tuned": "paired-route-q-q81",
    "compact": "paired-route-q-q81-compact-depth",
    "large-buffer": "paired-route-buffer1024-q-q81",
}


def variant(key):
    key = PROFILES.get(key, key)
    parts = key.split("-")
    step = []
    opts = dict(
        OSC_INKLING_NATIVE="1",
        OSC_FUSE="off",
        OSC_DENSE="",
        OSC_AUDIT="0",
        OSC_ROUTE="0",
        VMLX_INKLING_ASYNC_EVAL_STRIDE="8",
        HF_HUB_OFFLINE="1",
    )
    if key in ("mlx", "control"):
        if key == "mlx":
            opts["OSC_INKLING_NATIVE"] = "0"
        return opts
    for v in parts:
        if v in ("paired", "wide", "small"):
            opts["OSC_FUSE"] = v
        elif v in ("q", "o", "head", "dense", "attn"):
            opts["OSC_DENSE"] = {"dense": "q,o,head", "attn": "q,o"}.get(v, v)
        elif v == "route":
            opts["OSC_ROUTE"] = "1"
        elif v in ("compact", "join", "split", "mix", "depth"):
            step.append(v)
        elif v.startswith("buffer") and v[6:].isdigit() and 1 <= int(v[6:]) <= 4096:
            opts["MLX_MAX_MB_PER_BUFFER"] = v[6:]
            opts["MLX_MAX_OPS_PER_BUFFER"] = v[6:]
        elif v.startswith("stride") and v[6:].isdigit() and 1 <= int(v[6:]) <= 48:
            opts["VMLX_INKLING_ASYNC_EVAL_STRIDE"] = v[6:]
        elif len(v) == 3 and v[0] in "qoh" and v[1] in "248" and v[2] in "1248":
            k = "head" if v[0] == "h" else v[0]
            opts["OSC_ROWS_" + k] = v[1]
            opts["OSC_SG_" + k] = v[2]
        else:
            raise ValueError(v)
    if step:
        opts["OSC_STEP"] = ",".join(step)
    return opts


def environment(options):
    # Avoid carrying tuning choices from a previous trial into a control process.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "OSC_ROWS_",
                "OSC_SG_",
                "OSC_STEP",
                "VMLX_INKLING",
                "MLX_MAX_MB_PER_BUFFER",
                "MLX_MAX_OPS_PER_BUFFER",
            )
        )
    }
    return dict(env, **options)
