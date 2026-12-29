# Owner contract for a possible adjacent-band grid

**Source and CPU checks only.** No kernel entry point, admission, timing, or
claim of numerical agreement. A missing check leaves the original path in place.

From `Research/GridContract`, use Python 3.10+.
For an out-of-tree review add `--repo PATH_TO_REVIEWED_ROOT` to each Python call.

~~~sh
python3 -I -B -S test_grid.py -v
python3 -I -B -S contract.py
python3 -I -B -S contract.py --waves | shasum -a 256
~~~

The compact and detailed JSON digests respectively are
`3847a4bc5297072a3cc044cd9d7e1cd16eb5568e3bea144c720dd4438b7537a0` and
`00a16f0ad11942d0f447b8f97f8633a2304e72f68739978f151d9f5195083fa5`.
[contract.py](contract.py) pins the reviewed ProjectRequestSchedule dispatcher,
SerialBands and LongBands templates, checkers and complete dry manifests.
The public generators validate their source ancestry in memory. No external
generated weight header, model input, device or capture is read.

## Using the map

Each record from `--waves` has seven unsigned fields and a group-stream hash.
The tuple order is n, past, qL, kL, baseTile, postRows, attentionRows.
Call [osc_grid_owner](GridOwner.h) with these fields and the x **group**
ordinal, or iterate `owners(Wave(*record["wave"]))` in Python.
The MLXFast thread grid is (149504, 4, 1) with (32, 4, 1) threads per group.
Branch uniformly over all 128 threads. Reject role 0 and discard the entire
result on invalid geometry. A host must reject a stale launch before mutation.

| Role | tileX | tileY | Local BF16 destination |
|---|---|---|---|
| 1 attention | absolute query tile in chunk | query head | next band, 5,120 columns |
| 2 and 3 gate and up, 8K | 64-column tile | local 64-row tile | two separate 512 × 17,408 buffers |
| 4 paired activation, 32K | 32-column tile | local 64-row tile | one 512 × 17,408 buffer |

Use (tileX,tileY,0) for the original helper. Preserve full query and key
lengths and subtract baseTile only at the attention store. Local word offsets
are (row + i) × destination width + column + j with i < rows and j < channels.
The last attention tile writes one extra canary row, 128 words per head,
excluded from all computations. Each projection reads all 5,120 K channels
from the **earlier** post-normalization output. Keep the original reduction
steps, casts and barrier calls. There is no group-to-group synchronization.

The first attention band runs alone. After O, residual and RMSNorm, one grid
can own this band's gate/up and the next band's attention. Require completion
before consuming either output. Finish activation and down, repeat three
waves total, then finish the final band alone and join. Preserve one full
QKV, RoPE, append and expansion per original chunk. Chunk zero, layer 39,
the held last ID and generation remain outside this proposal.

`guard` takes the expected generation, layer, ABI and completed edges, plus
the ordered views described by `planes`. See the synthetic example in
[test_grid.py](test_grid.py). Keep ensureRowContiguous false to preserve the
strided Q. Check every other plane separately, using short head-major or long
token-major K/V, disjoint spans and conservatively 16-byte aligned origins.
Strides are in elements, offsets and allocation extents in bytes. The caller
must establish real provenance, backing identities, availability, lifetime,
pitch, bounds and completion edges. Unknown facts reject. Descriptors alone
cannot prove them.

## What is proved

All 54 waves in final-chunk-first probe order have 320 attention and 4,352
projection groups each. For each ordinal the Python checker compares the
absolute owner to the original schedule. It independently removes one
aligned rectangle from each local output's complete partition, checks
ragged endpoints, causal slab counts and total area, then requires no holes.
The tests invert every physical owner and enumerate the canary channels.

| Across one layer | 8K | 32K |
|---|---:|---:|
| Mixed groups | 42,048 | 210,240 |
| Projection groups out of range with absolute Y | 26,112 | 130,560 |
| BF16 words lost if projection inherits the next band's tail | 34,816 | 1,061,888 |

The standalone C++17 inverse checker writes 7,064,064 bytes in
little-endian order, seven UInt32 per owner. Check both pipeline status and
digest. Use a new disposable output path under the coordinator's procedure.

~~~sh
set -eo pipefail
DISPOSABLE="$(mktemp -d)"
c++ -O2 -std=c++17 -Wall -Wextra -Werror -pedantic verify.cpp -o "$DISPOSABLE/owner"
"$DISPOSABLE/owner" | shasum -a 256
~~~

Expected SHA-256 is `50450784a26191e88fe13487dbc3bd5f40c1571f4212176fa67ac9286792e343`.
On the M5 Pro host the optimized C++17 check produced the same 252,288 owners
and byte digest as the Python enumeration across all 54 waves. The host check
also rejected each malformed geometry. The Python run does not compile the header. A later device test still needs
separate authorization, verified numerical predecessors, compatible Metal
headers, capacity for at least 18 KiB of projection scratch, direct store
coverage and numerical checks on both outputs. No concurrency or speed
follows from an ownership proof. Never replay a touched cache on failure.
