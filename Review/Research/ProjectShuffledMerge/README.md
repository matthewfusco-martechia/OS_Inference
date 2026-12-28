# Final BF16 decode merge check

The [first screen](../../docs/prefill/project-cycle2/evidence/merge-01/summary.json)
saved 70.69 µs per 40-dispatch batch and won 476/504 pairs. It missed
the 100 µs minimum. With those batch times held fixed, the new kernel needs
another 29.31 µs, about 7.8% of the prior candidate's time. This estimate
does not enter the gate.

## Change and arithmetic

Retain the four-plane, single-barrier transpose. Remove the second
exponential loop in BF16 pass two. Each of 32 SIMD groups contains 32 active
lanes. Round b runs from 0 through 7 in every lane. The group-wide maximum M
is unchanged. Lane l forms `fast::exp(maxs[32*b+l] - M)` for its denominator.
Every lane in group g also needs that same expression with l equal to g
for the numerator. `simd_shuffle(lane_factor, ushort(g))` reads it directly.
Both g and l are in 0…31. No lane exits early. Each of the four channel sums
and the denominator still receive their original eight terms in order. The
two independent updates are interleaved. Their SIMD reduction order, the
division and the BF16 cast stay fixed.

This removes eight source-level exponential evaluations per thread.
Shuffles, register pressure and relaxed-math compiler decisions can affect
timing or numerical identity. Reject any different output word. The shader
identity argument is conditional on the pinned geometry and measured
finite inputs. No claim of equivalence on arbitrary hardware follows.

## Frozen decision

The [overlay](stage.py) pins the [original screen](../ProjectStandardDecode/README.md)
sources and complete generated manifest, then changes the candidate shader
and its host filename and entry name. The comparison arm remains original
stock. Keep the original AC, swap, shape, seed, warmup, alternating order,
guard, finiteness and command completion checks. Use all 63 BF16 decode
positions, lengths 16,385 through 16,447, and all 232,243,200 checked output
words. Additionally require the SHA-256 of the ordered `[n,input,oracle]`
triples from merge-01. These bind the partials, sums, maxima and original
stock outputs at every position. A changed witness fails the screen.

Reuse the original timing evaluator verbatim. Require at least **100 µs**
saved in the mean difference of per-position median GPU times for the
40-dispatch batches, at least 378/504 strict pair wins, positive median
paired savings in both orders and positive average savings after every
single-position omission. Preserve any failed attempt. No reruns, no
threshold changes and no third kernel. A pass warrants only a separate
end-to-end comparison under the original aligned gates. The warm batches
repeat partials in cache and cannot establish actual generation speed.

## Owner procedure

From project-cycle2, use the unchanged a21dc7f control checkout for source
extraction and a new private D. The following CPU checks write no stage.

~~~bash
R="$PWD/Research/ProjectShuffledMerge"
E="$PWD/../project-interactive-check"
D="$PWD/.build/second/shuffle-01"
python3 -I -B -S "$R/test_screen.py" --engine "$E"
python3 -I -B -S "$R/stage.py" --engine "$E"
~~~

Expect manifest SHA-256
`9e83284120b59491757b5caf8f9324123cc7331f377e1fb10793777728da8587`.
Only the owner stages, compiles and runs one attempt on the exclusive AC
queue with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. The run timeout
is 120 seconds. Leave the generated opt-in.diff unused.

~~~bash
set -e
test "$(python3 -I -B -S "$R/stage.py" --engine "$E" --out "$D")" = \
    9e83284120b59491757b5caf8f9324123cc7331f377e1fb10793777728da8587
bash "$LOCK" bash "$D/build.sh"
PIN=$(python3 -I -B -S "$R/screen.py" init "$D")
printf '%s\n' "$PIN"
bash "$LOCK" python3 -I -B -S "$R/screen.py" run "$D" --pin "$PIN"
# Store the returned evidence value as SHA.
python3 -I -B -S "$R/screen.py" replay "$D" --pin "$PIN" --evidence "$SHA"
~~~

Offline replay needs this directory's stage.py and screen.py, the pinned
ProjectStandardDecode stage.py, screen.py and probe.mm, and the three
records in D/records. It requires no native checkout, previous samples,
checkpoint or device. The unit tests additionally inspect the prior sealed
archive. Replay verifies the reported hashes, schedule, clocks and
decision. It cannot attest unobserved GPU operations.
