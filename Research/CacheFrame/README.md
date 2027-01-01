# Synthetic memory observation frames

## M5 Pro result

All three 776-byte Swift frames matched the independent reference, including the last observation after the simulated cache setting returned to its initial value. The 2,328-byte stream covers the untouched, sham and capped examples in order.

A single M5 Pro on AC compiled and executed this synthetic fixture under one exclusive supervisor. The four admission checks recorded 95–99% CPU idle and 0% maximum GPU activity. The 13 guard records showed no swap change. Compiler, worker, supervisor, wrapper and independent review returned zero. The Swift 6 build used one compiler job and no optimization. Each simulated record contains seven observations.

The [observation](observed.json) contains the reviewed aggregate. The [offline replay](replay.py) checks its integrity, guard thresholds, claims and known answers. It cannot independently authenticate process identity. The original supervisor record, streams, executable and machine paths remain private. No Qwen reader or allocator measurement was involved.

```sh
python3 -I -B -S replay.py
python3 -I -B -S -m unittest discover -s .
```

## Question

Can a Swift encoder preserve the exact byte order, role order and seven observation positions expected by an independent reader? A dropped final observation could otherwise obscure a failed return to the original allocator setting.

## Offline reference

Run these commands in this directory with Python 3 and its standard library.

```sh
python3 -I -B -S audit.py
python3 -I -B -S test_wire.py -v
```

The first command computes the reference from fixed constants and checks pinned source and frame digests. It never invokes Swift. The second tests malformed lengths, role order, changes to the Swift guards, field mutations, stage order, policy restoration and endianness. The Python reference has 2,328 bytes and SHA-256 `8c7051d0c790f4ceab3044740b341b4b5fcdff8abc0584a726f2b840388fd9d9`.

## Encoder placement

The disabled observation encoder is intended to serialize one frame after a successful active-state audit, checked restoration where applicable and completion of all seven marks. The [Swift fixture](WireFixture.swift) exercises the same guard and serialization body three times. It takes the arm internally and writes a synthetic identifier derived from it. All clock, memory and state fields are artificial. No reader, model, allocator or inference input participates.

The original checks require an arm below three, exactly 32 digest bytes, 84 words, the prescribed stage sequence and a final length of 776 bytes. The fixture also expects rejection of a fourth arm, truncated digest, missing word and reordered stages. [The replay](audit.py) replaces the synthetic identifier expression in the source text with its original spelling and checks the resulting body against the frozen encoder digest. The checked region starts with the arm guard and includes the closing brace. This comparison covers the encoding body only. It cannot verify the calling worker or the provenance of readings.

| Byte offset per frame | Length | Encoding |
|---|---:|---|
| 0 | 8 | ASCII OS144V1 followed by NUL |
| 8 | 56 | Seven little-endian unsigned 64-bit words for role, synthetic identifier, input count, consumed rows, capacity, reserved bytes and active bytes |
| 64 | 32 | Ascending byte values from 0 through 31 |
| 96 | 672 | Seven records of twelve little-endian unsigned 64-bit words |
| 768 | 8 | ASCII END144V1 |

Each mark contains stage, start time, observer entry time, policy field, active, cached and peak allocator bytes, current and peak footprint, current and peak resident bytes, then end time. The fixture assigns the same memory values to all roles. The policy field simulates the following sequence.

| Role | 99 after setup | 0 initial | 1 selected, 2 before reserve, 3 after bulk, 12 after audit | 13 restored |
|---|---:|---:|---:|---:|
| Untouched | Unknown | Unknown | Unknown | Unknown |
| Sham | Unknown | 2 GiB | 2 GiB | 2 GiB |
| Capped | Unknown | 2 GiB | 192 MiB | 2 GiB |

Zero encodes an unobserved policy. The order is untouched, sham, capped. The geometry represents 4,097 input positions, 4,096 consumed rows and 5,632 reserved rows, with 46,080 logical bytes per row. These fields exercise the format only.

## Requirements for a new run

Each new run must independently verify the source and executable, successful compiler and fixture exits, empty compiler output and empty error streams. Pass the unmodified binary fixture output to `audit.verify(raw)`. Reject the first mismatch, including trailing bytes. Retain failures separately. Publish only reviewed aggregate results. Replaying the Python reference alone establishes no observed Swift result.

## Decision

Keep worker activation and memory comparisons disabled. Even a byte-exact fixture cannot establish guard coverage, authentic task measurements, output quality, lower memory use or run eligibility. A future worker must independently verify the source of its single frame, completion handshake, active-state digest and restoration under the original admission and resource checks.
