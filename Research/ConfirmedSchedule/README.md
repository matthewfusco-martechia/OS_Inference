# The CPU confirmation check stopped a two-layer Metal comparison

**Reject the comparison.** Only the first serial control returned.
The candidate produced no complete record. There is no elapsed-time
comparison, speedup, model accuracy result or release change.

## Question and controls

Would confirming every ready group of commands on the CPU avoid the
[negative dependency gaps](../EventDependency/) and still let matrix
work overlap attention? We kept the five Metal libraries, two layers
and two 2,048-row chunks on the AC-powered 48 GiB M5 Pro. The program
submits 52 commands per window. A serial window has 52 groups. The
candidate has 38 groups, including 14 pairs. Both paths account for
all CPU confirmations. We planned control, candidate, candidate,
control. A win required exact outputs, valid measurements, more
projection and attention overlap, and less wall time in both orders.

The host built with nine resource checks. In a separate attempt four
system swap-ins before registration stopped the request. That attempt
had no ticket and launched nothing. A new five-minute observation and
a new registration preceded the run below.

## What ran

| Check | Result |
| --- | --- |
| Final admission | CPU idle 97–100%, GPU 0% |
| First control | 52 confirmations and all 86 output digests matched |
| First normalization to query gap | +635,917 GPU ticks |
| Minimum of the 8 original and 42 added dependency gaps | +201,667 GPU ticks |
| First candidate | Stopped at the CPU block clock check |
| Process memory | 2,700,740,984 bytes, maximum of five partial samples |
| Remaining candidate and control | Never reached |

The first control cleared the edge that failed previously. This
observation covers one window only. GPU ticks are reported in their
original units. The monitor saw no swap change through its last sample.
The final sample and normal completion handshake are missing.

The child reported `block clock` and exited 2. The supervisor reported
a failed completion barrier. It contained the child and exited 1, as
did the wrapper. The independent rejection review verified the saved
receipts and process cleanup. It did not grant acceptance. The public
[summary](observed.json) contains relative gaps, checks and failure
information. The raw transfer, logs and process identities remain private.

## Next decision

The assertion combines three requirements. Submission must take
positive time, confirmation cannot begin before submission finishes,
and confirmation must take positive time. The failed tuple is missing.
An already completed second command is one possible explanation.
A tied timestamp has not been established.

Retain every timing rule. In a separate build verify queue identity
and command status during each confirmation, charge that time to both
paths and report all four original timestamps on failure. Stop again
on any failed inequality. Require complete monitoring, active state,
reference commitments and both orders before interpreting performance.

Run `python3 -I -B -S audit.py` and
`python3 -I -B -S -m unittest discover -s .` here. The replay checks
the reference against the previous study, the serial graph, monitoring,
failure classification and claim limits. It has no device entry point.
