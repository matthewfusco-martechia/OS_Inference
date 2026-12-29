# Does the last borrower really release shared memory?

A cancelled reader can stop using a history while a Metal buffer or MLX view still points to it. Reusing the reservation too early risks invalidating a live view. Keeping it forever can block a new request that would otherwise fit.

This probe checks the native [prefix witness](../ProjectPrefixDrain/README.md) with actual MLX and Metal wrappers. The separate [host registry](../ProjectPrefixRegistry/README.md) tests the accounting rules on CPU. A clean result here grants **zero bytes** to a running reader. The two components still need a joined test on a real request.

## What one pair covers

Each layout runs in a new process with 512 public synthetic rows across 40 layers and 240 planes. The harness imports a unique byte pattern per plane using the native mapping and seal operations. The registered source extracts the Swift reader's views and the no-copy Metal initializer from the pinned overlay. A metadata fixture supplies the model geometry. The decode stub aborts if entered.

| Layout | Bytes per row | MiB per mapping | Release orders |
| --- | ---: | ---: | ---: |
| G64 | 46,080 | 22.5 | 2 |
| K32/V64 | 48,640 | 23.75 | 2 |

1. Read every MLX view without copying. Check the address, size and every byte against the sealed data. Check each Metal buffer's address and length as well.
2. Drop the Swift holder's direct reference. First release MLX and perform the entire GPU blit with Metal still holding the mapping. In a separate run, finish the blit and release Metal first. For both orders verify every copied byte after command completion. Require a pending witness as long as either family retains the data.
3. Expect 240 finalizers per family, exactly one successful unmap per mapping and no lost ownership receipts. Reject a stale generation and a second attempt to collect the same result.

The full target is four independent mappings, 960 finalizers per family and 92.5 MiB checked per API. The blit writes to an independent verification buffer. This is a lifetime check. It gives no model, latency, peak memory or sustained multi-agent result.

## Review

From the review root, run the portable checks with Python 3.10 or later.

```sh
python3 -I -B -S Research/ProjectPrefixDevice/test_probe.py
python3 -I -B -S Research/ProjectOutcomes/test_follow.py
```

With the pinned native source and compiler inputs available, the following command compares a syntax and type check of both layouts with [the reviewed source digests](typecheck.json).

```sh
python3 -I -B -S Research/ProjectPrefixDevice/stage.py | cmp - Research/ProjectPrefixDevice/typecheck.json
```

A physical run requires the registered M5 Pro, the exclusive host queue and an unused build slot. The runner checks source, library and executable identities, AC power, swap-out counters, process order and a 30-second limit per layout. A failed launch consumes its marker. Preserve the raw record in the private run directory. Only a complete pair can produce the reviewed three-file payload.

To verify that payload without a model or GPU, supply the published registration and evidence digests for its directory.

```sh
python3 -I -B -S Research/ProjectPrefixDevice/probe.py replay "$DATA" --pin "$PIN" --evidence "$EVIDENCE"
```

Keep the previous reservation charged if the witness is missing or incomplete. Never use elapsed process time, object destruction alone or a successful blit as proof that the mapping retired.
