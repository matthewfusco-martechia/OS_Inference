# Reproduce the source and fixture identities

From this directory, use Python 3.11 or newer with the standard library.

~~~sh
python3 -I -B -S -m unittest discover -s . -p 'test_online.py' -v
python3 -I -B -S -m unittest discover -s . -p 'test_witness.py' -v
~~~

These tests run on CPU. They do not need the SDK, a compiler, hardware access, saved captures or a model. Keep files in their original repository locations with LF line endings.

* [online.py](online.py) regenerates the coordinate bytes through [NativePV](../NativePV/align.py) and [AttentionOwnership](../AttentionOwnership/replay.py). It checks the descriptor layout and renders both PV branches from the [service source](../RelayService/emit.py). The emitter reads the checked [registered Swift source](../../Review/Research/RegisteredSources/M5AttentionNextSource.swift).
* [witness.py](witness.py) exposes `plain()` for the unobserved shader, `material()` for the host and complete two-entry shader, and `fixture()` for the synthetic input from [oracle.py](oracle.py). All return bytes in memory. The complete shader starts with the exact plain source. The observer adds stores to a separate copy of the attention function. The host reuses [buffer and pipeline definitions](../RelayRoles/roles.mm), [common checks](../RelayRoles/fixture.hpp), the [socket protocol](../ReferenceControl/host.mm.in) and the [observer entry point](../AttentionFragments/observer.mm.in).

| Material | Bytes | SHA-256 |
|---|---:|---|
| Coordinates | 299,520 | `25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067` |
| Plain shader | 58,723 | `9360403e5e4b64d3561dd0702db1cda4796dd42e9a93bf7deabfe97c8598267b` |
| Complete shader | 86,796 | `2fd9aeb528c9bab8771579a724c1a90884f87ae72d2b3f89ec86099f20dc2e33` |
| Observer host | 7,372 | `ec71fc0edf68ce67d6ce959354daa241058ba7f22d84270c1c2406f4515e82ac` |
| Dense BF16 inputs | 67,108,864 | `6d38131a084a8a45fdecb9e6da13655e84482d0cded76353f8f77d523f8a85ed` |

The tests check the two SIMD gathers against every left-operand slot, the factor and reciprocal row selection, mask boundaries, host protocol and trace writer coverage. There are 2,816 sampled records and 256 intentionally empty records. Partial-length checks are scalar exercises. The fixed wrapper supplies only aligned query and key lengths. Operation counts describe the source. These checks establish reproducible source and input identities. They cannot establish device outputs, process safety, compiler behavior, stock model parity or speed.
