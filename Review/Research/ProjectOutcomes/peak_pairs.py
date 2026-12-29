"""Compare host high-water marks around matched warm requests. Keep absolute gates intact."""

ARMS = {"veto": ("old", "recheck"), "service": ("conventional", "coalesced"),
        "generation-interrupt": ("old", "cut"),
        "yield": ("full", "quarters"), "postnorm": ("full", "postnorm")}


def delta(first, second, key):
    before = second["before"][key] - first["before"][key]
    after = second["after"][key] - first["after"][key]
    return before, after, after-before


def compare(kind, runs, markers):
    """Return candidate minus control, in bytes, for every adjacent process pair."""
    control, candidate = ARMS[kind]
    if len(runs)!=16 or len(markers)!=len(runs):
        raise ValueError("missing memory pair")
    for run, marker in zip(runs, markers, strict=True):
        if any(run[k] != marker[k] for k in ("n", "arm", "mode", "value")):
            raise ValueError("different memory observation")
        before, after = marker["before"], marker["after"]
        if not (before["at_ns"] < after["at_ns"] and
                run["initial_rss_bytes"] == before["peak_resident_bytes"] and
                run["lifetime_rss_bytes"] == after["peak_resident_bytes"] and
                run["lifetime_footprint_bytes"] == after["peak_footprint_bytes"]):
            raise ValueError("different counter or clock")
        for key in ("peak_resident_bytes", "peak_footprint_bytes"):
            if not (0 < before[key] <= after[key]):
                raise ValueError("invalid lifetime peak")
    pairs=[]
    for i in range(0,len(runs),2):
        a, b = runs[i:i+2]
        if ({a["arm"], b["arm"]}!={control,candidate} or
                any(a[k]!=b[k] for k in ("n","mode","value"))):
            raise ValueError("unmatched memory pair")
        x, y = (i, i+1) if a["arm"]==control else (i+1, i)
        def difference(key):
            return runs[y][key]-runs[x][key]
        pairs.append(dict(control=x, candidate=y, mode=a["mode"], value=a["value"],
                          resident=delta(markers[x],markers[y],"peak_resident_bytes"),
                          footprint=delta(markers[x],markers[y],"peak_footprint_bytes"),
                          sampled=difference("sampled_peak_bytes"), mlx=difference("peak_mlx_bytes")))
    return pairs
