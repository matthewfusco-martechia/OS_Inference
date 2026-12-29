# Room for two agents after a 32K edit

**Keep the ordinary reader.** For the reviewed midpoint edit, changing the
private row capacity of **both agents** from 16,896 to 16,448 saves **37.5 MiB**
of modeled backing storage. With the existing full-size chat and a second
full-size chat reserve, that changes the KV calculation from **20 MiB over**
to **17.5 MiB under** the 2,560 MiB ceiling. Changing just one agent still
leaves a 1.25 MiB deficit. No measured memory, quality or speed change follows.

## What stays the same

The [restoration reference](../../Review/Research/ProjectRestorePitch/README.md)
checks the 32,704-token G64 edit and a separate K32/V64 inventory. The
G64 controls failed on three answers. The inventory never restored a K32
archive. We use the first only for the request geometry and the second only
for K32/V64 plane sizes. Neither supplies a valid restored K32 answer.

The grant covers 30,660 public rows. Only 16,352 match. The immutable
16,384-row mapping counts once. Every agent processes the remaining 16,352
prompt rows privately. Its 64 predictions create another 63 rows of KV.
We keep room for the full output limit and round to the next 64-row
boundary, leaving 33 rows beyond the last written row. A 16,416-row pitch
is smaller but ends halfway through a 64-row tile and leaves just
one unwritten row. The 64-row choice is a design assumption for this test.
Neither prompt truncation nor a change of precision is part of the calculation.

## Worst case under explicit backing bounds

All numbers are MiB. Each bank has 240 planes. Round each whole plane up to
a 16 KiB page. Allow **one additional page per plane** on all four private
banks, including the protected future ticket, under the
[reviewed allocator assumptions](../../Review/Research/ProjectRestoreChatPitch/README.md).
Charge all other owners separately. A full copy, unbounded allocator, missing
backing proof or failure to keep a single direct binding invalidates this table.

| A pitch | B pitch | A | B | Mapping | Held chat | Future chat | Total | Margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,896 | 16,896 | 787.50 | 787.50 | 760 | 122.50 | 122.50 | 2,580.00 | −20.00 |
| 16,448 | 16,896 | 768.75 | 787.50 | 760 | 122.50 | 122.50 | 2,561.25 | −1.25 |
| 16,896 | 16,448 | 787.50 | 768.75 | 760 | 122.50 | 122.50 | 2,561.25 | −1.25 |
| 16,448 | 16,448 | 768.75 | 768.75 | 760 | 122.50 | 122.50 | 2,542.50 | +17.50 |

A third agent-sized bank during replacement increases the last row to
3,311.25 MiB. Keep the old bank charged until every owner releases it.
The 17.5 MiB margin covers at most 18,350,080 other KV bytes. Adding one
more byte fails. This is separate from the 12 GiB process limit.

## Why the address calculation matters

[Layout.h](Layout.h) computes the head stride using the logical pitch.
Only the buffer extent passed to native code includes the end padding.
The owner can be larger again. Those three numbers have different uses.
The following sizes apply to each of 40 layers, with two planes per row.

| Plane type | Bytes per row per head | Stride per head | MLX payload | Native wrap |
|---|---:|---:|---:|---:|
| K or V codes | 64 | 1,052,672 | 8,421,376 | 8,421,376 |
| K metadata | 8 | 131,584 | 1,052,672 | 1,064,960 |
| V metadata | 4 | 65,792 | 526,336 | 540,672 |

Distributing the padding across eight heads shifts head 1 by 1,536
bytes for K metadata and 1,792 for V metadata. The C++ check reproduces
that error with distinct synthetic row contents. It verifies each active
byte against the stock layout and leaves unused rows, padding and the
spare allocator page untouched. It also rejects unexpected strides, offsets,
wrapper lengths and owner sizes.

## Reproduce

Use Python 3.10+ and a C++17 compiler. From the repository root run

~~~sh
python3 -I -B -S Research/EditedAgentPitch/estimate.py
python3 -I -B -S Research/EditedAgentPitch/test_layout.py -v
~~~

The JSON including the final newline has SHA-256
`503c1db604a225f9a19b653a95e6fcbbe8f71ddd192532bcbd7f35f490ed86b6`.
The tests compile [verify.cpp](verify.cpp) in a temporary directory and
compare the native ledger and six plane layouts to a separate Python
calculation. The host code has no API to open a model or reserve memory.

## Next decision

1. Require the [full fresh controls](../../Review/Research/ProjectRestoreKeyCheck/README.md)
   including the edited answers, then an independently authorized K32 restore
   with the original pitch. A G64 archive cannot stand in for K32.
2. Compare the compact and stock strides on the identical authorized edit.
   Validate actual descriptor and backing identity for every plane before
   native wrap, during both agent lifetimes and after drain. Keep the chat
   and its reserve unchanged. Measure simultaneous owners, transient copies
   and workspace. Reject pressure, swap, an unverified owner or any excess.
3. Check every prediction through the requested limit, both active states,
   prefix immutability, restored scope, all private answers, stop positions
   and original strict scores. Test both orders. Keep any failure visible.
   Require separate process peak and latency evidence before any use in
   the live engine.
