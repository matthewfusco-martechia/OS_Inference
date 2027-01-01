# Synthetic relay coordinate audit

This offline check connects the measured [attention ownership](../AttentionOwnership/README.md)
map to the disabled [relay](../AttentionRelay/README.md) packet and dispatch.
Run from the repository root with Python 3.11 or newer.

```sh
python3 -I -B -S Research/RelayCoordinates/test_coordinates.py Research -v
python3 -I -B -S Research/RelayCoordinates/coordinates.py Research
```

The explicit Research argument selects the pinned public generators and their
adjacent Review Swift bridge. The audit regenerates 299,520 bytes from public
coordinate formulas and requires the measured SHA-256. It checks the emitted
packet and grid snippets without loading a registered header or a capture.

* For all 15 history calls, map 64 physical groups per query head to 32 tiles
  of 64 rows, with four 16-row panels per tile. Check inclusive causal coverage
  against the absolute triangle, including 2,044 and 2,043 live rows. This gives
  30,659 valid rows per head and 21,306,778,640 visible query/key pairs per layer
  across 40 heads. The planned rotating last-tile trace samples only 899 of
  1,226,360 query/head rows. First-chunk, decode and 8K paths stay excluded.
* Exercise both banks with a 2,304-word symbolic packet, one threadgroup at a
  time. Calls 1, 8 and 15 include aligned and mixed history/live boundaries.
  Groups 0, 1, 62 and 63 and heads 0, 4, 5 and 39 test both halves of the
  first and final tiles and the five-to-one head grouping. Re-prime and drain
  local windows at the beginning, history transition and causal cut. The
  516,096 comparisons count repeated and masked slots. Inactive rows are
  excluded from output eligibility, with no assumption about their arithmetic.
* Join each relaxed QK C coordinate to two ordered K16 PV A panels. Check
  factor ownership against both the P row and PV C row, the V fragment's
  key/column coordinates and repeated C strips covering 128 channels.
  Four independent mutations exchange K16 halves, exchange factor rows,
  consume the wrong bank and substitute strict PV ownership. Each must fail
  a semantic check. Additional tests reject identity and causal-cut drift.

**Decision.** Hold hardware qualification. The audit assumes the measured relaxed descriptor, original fragment order,
lane-local row operations and a correctly synchronized bank handoff. Head,
history and mask labels are symbolic. This does not observe actual dense loads,
physical strides, reductions, numerical results, barrier progress, compilation,
or output stores. The complete [operator audit](../RelayAudit/README.md)
and independent device qualification remain necessary. No timing, model
quality, execution approval or backend selection follows from this check.
