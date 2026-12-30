"""Emit original and instrumented test kernels together to stdout."""
from pathlib import Path
from hashlib import sha256

def source():
    raw = (Path(__file__).resolve().parents[1]/"RelayPanel"/"relay.metal").read_bytes()
    if sha256(raw).hexdigest() != "ed885a3de5ba369e7bd1df36c18a9b67e22b2d39e93216966ac32d98b888b92b":
        raise ValueError("panel changed")
    orig = raw.decode()
    tap = orig[orig.index("kernel void relay_panel"):]
    for key, replacement in [
        ("relay_panel(", "relay_tap("),
        ("    uint2 tile", """    device bfloat* coeff [[buffer(7)]],
    device float* prefixes [[buffer(8)]],
    uint2 tile"""),
        ("    #pragma clang loop unroll(full)\n    for (int step", """    if (tile.y == 0) {
      for (int i = 0; i < 16; ++i)
        coeff[(col+r)*K+k+off+i] = bank[r*64+off+i];
    }
    #pragma clang loop unroll(full)
    for (int step"""),
        ("      op.run(left, right, acc);", """      op.run(left, right, acc);
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto p = acc.get_multidimensional_index(i);
          const int row = base + p[1];
          if (row >= first && row < M && uint(p[0]) < 32u)
            prefixes[((k+step)/16*M+row)*N+col+p[0]] = acc[i];
        }
      }""")]:
        if tap.count(key)!=1:
            raise ValueError("tap anchor")
        tap = tap.replace(key,replacement)
    return orig+"\n"+tap

if __name__ == "__main__":
    print(source(),end="")
