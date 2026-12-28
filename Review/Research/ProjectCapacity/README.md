# Static KV capacity for private replacements

At 32,704 prompt IDs, two agents sharing 30,660 public IDs can each
replace a private answer while preserving room for one short chat. The
default 2,560 MiB KV ceiling can reject the next turn when the public
match shrinks or the total prompt length changes. The estimates below
come from a CPU call to the actual planner. They measure no process
memory, inference performance or live throughput.

## Reproduce

Run from the repository root. The two checked files match the reviewed
`888664cc3d97e8681d0f29c0c21ce7994b4ffa1b` planner byte for byte.

```sh
shasum -a 256 --check <<'PINS'
42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012  Sources/OscillaEngine/ProjectBudget.cpp
d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98  Sources/OscillaEngine/include/OscillaProjectBudget.h
PINS
mkdir -p .build/project
c++ -std=c++17 -Wall -Wextra -Werror -pedantic -ISources/OscillaEngine/include \
  Sources/OscillaEngine/ProjectBudget.cpp Research/ProjectCapacity/capacity.cpp \
  -o .build/project/project-capacity
.build/project/project-capacity
```

The program checks and prints 16 CSV rows. Each starts with an immutable
public mapping, fully matched agent branches, and an existing chat.
It counts the old target branch until the candidate commits, then tests
the same cost with the largest allowed chat interrupting that candidate.
Each alternative starts from the stated state. A deferral commits nothing.

## Assumptions

* One authorized owner, a single serial reader, 16 KiB pages and group-64
  affine4 KV at 46,080 bytes per row across 40 layers. Weights, private
  token IDs, temporary dense attention tensors, allocator caches and archive
  buffers must be budgeted and measured separately.
* The 8,192 and 32,704 ID prompts have balanced widths 2,048 and 2,044.
  The authorized caps are 6,144 and 30,660. The mapping occupies 6,144 or
  30,720 rows. Each matching private tail rounds to 2,560 rows including
  allowance for 64 predictions. Only 63 new positions have active KV.
* Slot 2 retains a previous 41-input, 64-output ticket (22.5 MiB) or a
  2,048-input, 256-output ticket (112.5 MiB). The latter uses as much
  KV as a fully matched project chat with 64 predictions. An incoming
  private short chat may consume the 112.5 MiB reservation. Its admission
  counts paused work once, the previous chat and all previous branches.
* In the reviewed Swift package only slots 0 and 1 can offer chat
  service. An offer happens at a newly evaluated prompt boundary, with
  no concurrent native decode. Four and eight agents are capacity
  projections. They would require additional Swift slots and scheduling.
  The public Swift conversation API has no such entry point.

## Replacement thresholds

Values are MiB of planned KV. Held includes the existing chat. Required
adds the incoming matching tail and one maximum chat allowance. The
table shows the long prompt under the ordinary ceiling.

| Agents | Held with small chat | Required | Held with maximum chat | Required |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,485 | 1,710 | 1,575 | 1,800 |
| 2 | 1,597.5 | 1,822.5 | 1,687.5 | 1,912.5 |
| 4 hypothetical | 1,822.5 | 2,047.5 | 1,912.5 | 2,137.5 |
| 8 hypothetical | 2,272.5 | 2,497.5 | 2,362.5 | **2,587.5 deferred** |

The minimum-hit columns vary the number of reusable complete chunks at
the same width. The original mapping stays allocated. `min_hit_once`
applies to one replacement of a fully matched branch. `min_hit_repeat`
requires that every agent already has the larger edited tail and the
next replacement also fits. The prior chat size stays fixed. A value of
`-1` means even the full match cannot fund the replacement.

With two agents and the smaller retained chat, the minimum hits are
14,308 and 26,572. Replacing one branch after a midpoint edit matching
16,352 IDs requires 2,452.5 MiB. Replacing the other at that same match
would require 3,082.5 MiB. The reader must defer the second edit.

## Width change and fallback

The complete prompt supplied for a later turn determines its width.
At 32,704 IDs, adding one ID preserves the width. Adding two changes
it to 2,045. Appending 64 changes it to 2,048. The new width prevents
all reuse even when the public IDs match. With two prior branches and
the small retained chat the +64 case requires 3,172.5 MiB. Releasing
only the branches still leaves the old mapping charged and requires
2,925 MiB. A separately authorized fresh private run from an empty
reader needs 1,575 MiB including its reserve. This last figure assumes
the prior allocations have actually been released. Never silently drop
a retained branch or replace a denied request with an unauthorized replay.
