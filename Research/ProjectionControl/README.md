# Seven projections against the retargeted control

**All seven projections passed the isolated comparison on the M5 Pro.** A separate submission used the original [projection host](../RelayRoles/roles.mm) and candidate library with the [26.2 reference](../OperandTarget/README.md). The old [first-stripe failure](../RelayOutcome/README.md) stands. The specific candidate produced a match with this control across the full synthetic workload. This result supplies no model-level accuracy or latency estimate.

## What changed

The old reference library had produced a different first byte at query row zero, column zero. The new invocation changed the path of the control library only. The same executable, candidate, input generators, logical shapes and barrier protocol were retained. The new library provides both reference projection and activation. A separate [signed order test](../OrderControl/README.md) had checked the reduction order of the new reference. The candidate retained its own signed and zero-padding evidence.

An initial registration omitted a required history field. Its wrapper returned 1 before the supervisor or arithmetic process started. A separate registration verified the complete record on readback. The process, reap, supervisor, wrapper and two off-device reviews returned zero. The [aggregate](observed.json) preserves the two dispositions separately.

## What the host compared

Each projection used 2,048 rows. Each sampled stripe covers 32 output columns. The host compared every K16 prefix along these three stripes. It also checked full-width final outputs.

| Projection | Input width | Output width | Stripe starts | K16 updates |
| --- | ---: | ---: | --- | ---: |
| Query | 5,120 | 5,120 | 0, 1,216, 5,088 | 320 |
| Key | 5,120 | 1,024 | 0, 480, 992 | 320 |
| Value | 5,120 | 1,024 | 0, 704, 992 | 320 |
| Output | 5,120 | 5,120 | 0, 4,768, 5,088 | 320 |
| Gate | 5,120 | 17,408 | 0, 5,952, 17,376 | 320 |
| Up | 5,120 | 17,408 | 0, 7,136, 17,376 | 320 |
| Down | 17,408 | 5,120 | 0, 3,264, 5,088 | 1,088 |

The host checked 4,620,288 decoded coefficients, 591,396,864 FP32 intermediate values and 106,954,752 final output positions. The audited path compared the FP32 and BF16 outputs. The compact path compared BF16 and checked that the FP32 destination retained its poison bytes. Both activation calls used the same SiLU implementation. Their agreements on 35,651,584 activation values and as many products include an independent CPU check of product rounding.

The 65 serial dispatches produced all 35 expected phase markers. The observer sampled the process seven times with a maximum of 1,155,974,512 bytes (1.077 GiB). The host separately counted a maximum of 1,140,466,688 live buffer bytes including guards. These quantities have different definitions. The process samples can miss brief peaks. No model was loaded. Swap counters stayed fixed throughout the run.

## Reproduction and decision

Run `python3 -I -B -S Research/ProjectionControl/test_score.py -v`. The checks reconstruct counts, marker bytes and output digests from the registered shapes. They reject changed pins, duplicate or incomplete outputs, unverified exits and blanket success flags. The private execution retained raw stdout, stderr and guard records. The host made the array comparisons internally. Its summary cannot reconstruct the full tensors.

Keep service timing on hold. Verify the activation against the frozen operation independently, then check the actual staged projections, QK, PV, causal masking and active cache. Require exact output and state on equivalent paths before paired timing. The application, standard reader and MLX fallback remain unchanged.
