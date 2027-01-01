# Query projection after normalization

The query start counter preceded the end counter for normalization even though both output planes matched exactly. Requiring a nonnegative gap would reject this particular case. The counters alone do not establish when the consumer read the data.

## Why run this check?

In the [previous comparison](../StageDependency/) the serial control failed an interval check by 1,250 GPU ticks. That failure stays closed. This separate experiment asks whether the first pair of encoders can produce exact, independently predictable results while their timestamp intervals intersect.

## Method

We ran one ordered pair on an AC-powered M5 Pro with 48 GiB. Both paths used the same original libraries, tracked shared memory and grids. The first path waited for normalization, checked the entire intermediate on the CPU and only then created the query command buffer. The second path put both encoders next to each other in one command buffer. We did not insert a readback or a new wait between them.

The input contains 2,048 rows of 5,120 BF16 values each. Magnitudes are two and deterministic sign bits vary by position. The expected normalized values round to plus or minus one. Each output of the packed four-bit identity matrix has exactly one nonzero coefficient. Groups contain 64 weights, scale one and bias zero. A bypass of normalization would leave magnitude two. The two paths have separate scratch and output buffers, initialized with four different NaN patterns. The eight guarded allocations request 119,607,296 bytes before runtime costs.

The independent reference reconstructs all 15 digests, including the immutable inputs and the untouched query destination after the first normalization. It verifies the producer and consumer planes against the original signs. Equivalent values at some positions mean this input cannot distinguish every possible permutation.

## Result

| Path | Query start minus normalization end, GPU ticks | Expected output words per plane | Result |
| --- | ---: | ---: | --- |
| Separate commands with CPU verification | 33,349,125 | 10,485,760 | Exact |
| Adjacent encoders | -1,458 | 10,485,760 | Exact |

These are signed differences within the GPU clock domain. The published record retains all differences by translating the two clock origins independently. Twenty 64-bit counter values and 960 bytes of ASCII digests account for the full 1,120-byte reply.

The first build registration stopped before submission after four additional swap-ins. No compiler ran on that attempt. A separate registration passed 9 guard checks and one compilation. Admission recorded 97–99% idle CPU and 0% GPU utilization. The separate probe recorded 95–99% idle CPU and 0% GPU utilization at admission. Swap counters stayed unchanged during the accepted build and probe. The largest of three process memory samples was 186,696,352 bytes. The worker, reap, supervisor, wrapper and offline review all returned zero.

## Decision

Keep the previous comparison rejected. This observation establishes neither concurrent arithmetic nor a speedup. It leaves service qualification and model quality open. A single fixed order and a deliberate CPU wait cannot measure a speed difference. The next mixed test needs explicit dependencies, independently checked intermediate and final values, complete costs through drain and valid evidence in both orders. Any failed dependency or changed result stops the comparison.

Run `python3 -I -B -S audit.py` and `python3 -I -B -S -m unittest discover -s .` from this directory. These run the public evidence replay and its negative controls. The private capture, host executable, libraries and device identifiers are excluded.
