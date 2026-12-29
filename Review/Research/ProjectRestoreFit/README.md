# Fitting a restored project mapping to a verified prefix

This isolated v9 experiment asks whether the reader can avoid reserving pages for public chunks it will discard after an edit. The same serial binary exposes the ordinary path when `OS_PROJECT_RESTORE_FIT` is absent or `0`. Only a `restored` command accepts `1`. No app, published API, source checkout or stored record format changes.

## Registration and staging

Use the trusted sibling `project-admission` at revision `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b`. The [stager](stage.py) verifies all 26 source inputs and accepts a new empty destination name only. Keep the following independent pins.

| Input | SHA-256 |
|---|---|
| Parent source inventory | `e62e3a0fc7e9fb017ac7678bcf506f4974fd1ae09cde17fb3cf9e006004adfef` |
| stage.py | `79a9ac6693f2ddf7dbce61f44093211b32c9ebc39320e9643341dcaa2f5276ca` |
| Generated inventory including the receipt helper | `86ac00bc5ae3601088bd876d018cd92b9c67968c564b1b254509d7e4e3b466c2` |
| stage.json | `9f82f55a507137f002ad188cb8d3ae5be4d1bc362d9e93bdc2721270e622de76` |

From the coordinator root, run the CPU checks first. The portable receipt and arithmetic checks also work without `--parent`. The two source-specific tests and the small macOS Swift/C++ fixture need the pinned source checkout.

~~~sh
R=Research/ProjectRestoreFit
V9=../project-admission
python3 -I -B -S "$R/test_stage.py" --parent "$V9" -v
python3 -I -B -S "$R/offline.py" --parent "$V9"
~~~

Only the queue owner builds the isolated full probe. Use the approved absolute LOCK and XCODE paths, with the existing Release objects and pinned dependency checkout.

~~~sh
S="$PWD/.build/restore-fit-01"
python3 -I -B -S "$R/stage.py" --parent "$V9" --out "$S"
python3 -I -B -S "$R/stage.py" --parent "$V9" --out "$S" --check
bash "$LOCK" bash "$S/scripts/project/build.sh" "$XCODE" fit serial
P="$S/.build/project/fit/project-probe"
python3 -I -B -S "$R/stage.py" --parent "$V9" --out "$S" --check-build
~~~

The build records the exact Release object hashes before compiling and requires identical hashes after linking. The [helper](receipt.py) records the final object and executable digests and the source receipt hash in `$S/build-inputs.json`. No paths are exported. In the coordinator, call `check(parent,out)` and `build_receipt(parent,out)` before registration and again around each launch. For public replay call `validate_stage(info)` and `validate_build(obj,info)` against the independently pinned stage and receipts. These checks establish consistency of the supplied hashes. They cannot prove compiler provenance or detect replacement and restoration of an input entirely between the checks.

## Host contract

Use the pinned v9 fixture, owner and checkpoint guards and the unchanged `project-probe FIXTURES N MODE RUN CASE` form. Test each length separately. Use one private disposable archive per length and the existing ephemeral, exactly 32-byte research key channel over stdin for disk commands only. Never write the key to the experiment directory. A single fresh `save baseline` supplies the archive for both restored cases. Use the independent coordinator to control access, replay, cleanup and sampling.

| Request | Fit flag | Required comparison |
|---|---|---|
| `fresh RUN edit_at` | absent | Original independent answer and active KV |
| `save RUN baseline` | absent | Original public project only |
| `restored RUN edit_at` | absent, then `1` | Same matched prefix, private allocation, 64 IDs and active digest |
| `restored RUN baseline` | absent, then `1` | Full match and allocation unchanged |

Each launch gets a distinct registered RUN label. The v9 executable uses its original **6 GiB research KV allowance**, alongside the independent 4 GiB archive storage budget. A comparison with the usual 2,560 MiB reader ceiling is an offline planning check. It cannot establish that the measured executable enforced that lower ceiling.

## What changes

After the original authorization and balanced range calculation, [the fit scan](RestoreFit.swift.in) uses the same open descriptor, authenticated archive generation and record indices. It reads at most one 60-byte encrypted cumulative token digest per complete authorized chunk, stopping at the first mismatch. It never scans a private suffix. A separate incremental hash and [bounded positioned reads](RestoreFit.cpp.in) leave the sequential reader and its cumulative state intact.

The ordinary second pass authenticates every matching token record and each of its 40 layers in order. It checks the first incompatible digest again. The complete row count must agree with the scan. Any attempted import beyond that count fails before writing the mapping. An unexpected change of file identity, metadata or length at the guard points also rejects publication. Only the mapping request and corresponding admission shrink. The public cap supplied to generation, input positions, original arithmetic, leases, cancellation and post-seal checks remain intact.

A zero match preserves ordinary admission, sequential miss and recomputation. Changed widths skip the extra reads. The original host handles rejected or unavailable archives by rechecking the lease and recomputing where authorized. Cancellation, denials and deferral still propagate. Reject fallback or missing fit telemetry in either positive comparison. The guard checks do not establish continuous protection against an external writer or rollback of an entire previously valid archive. A successful restore uses only the authenticated in-memory copy.

## Accounting

Successful fit restores add `fit_rows` before page rounding, `fit_read_bytes` for additional positioned reads, and `fit_s` for the extra scan including its lease checks. The original `archive_read_bytes` and `restore_s` include those costs once. Even identical full matches pay for the scan. For a completed read, the original byte count is 52 plus the number of matching chunks times `width × 46,080 + 1,180`, plus 60 if a mismatching digest was read. No extra reads are counted when the width is incompatible.

| N | Case | Matched IDs | Extra read bytes | Stock → fitted allocated KV, MiB |
|---:|---|---:|---:|---:|
| 8,192 | edit_at | 4,096 | 180 | 472.5 → 382.5 |
| 8,192 | baseline | 6,144 | 180 | 382.5 → 382.5 |
| 32,704 | edit_at | 16,352 | 540 | 2,092.5 → 1,462.5 |
| 32,704 | baseline | 30,660 | 900 | 1,462.5 → 1,462.5 |

These are expected allocations for 16 KiB pages, 512-row private alignment and 46,080 bytes per row. The 90/630 MiB differences are changes in reserved mapping capacity. Physical resident savings and latency require independent device evidence.

The [CPU fixture](Fixture.swift.in) compiles the exact staged restore routine and real Apple archive implementation against inert layer import, allocation and lease substitutes. It uses only tiny synthetic data and a disposable test key. It compares every imported active byte on the partial hit and covers misses, exact matches, a shortened public cap, width mismatch, revoked or unrelated owners, cancellation, corruption, replacement and truncation. It cannot establish model output, GPU precision, actual page residency or live Keychain behavior.
