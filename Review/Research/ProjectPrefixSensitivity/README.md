# Sensitivity of B’s 32K prefix screen

**The original decision remains advance.** B reached its first ID in 4,578.01 ms
on stock and 4,344.52 ms on resident, a 5.10% saving in six wins out of six.
A used unchanged code and was also faster on all six resident runs. Its mean
time fell by 4.735%. A reaches its first ID before the chat trigger and B’s operation.

## What if A tracks host speed?

Within each pair, multiply resident B time by stock A time divided by resident
A time. This supposes B responds to host variation in exactly the same
proportion as A. Compare the sum of these scaled times with the sum of stock B
times. Positive numbers indicate shorter time.

| Subset | Pairs | Observed B saving | B saving after scaling |
|---|---:|---:|---:|
| All | 6 | 5.10% | 0.01% |
| Stock ran first | 3 | 4.07% | 2.75% |
| Resident ran first | 3 | 6.02% | −2.44% |
| Chat triggered at A token 1 | 4 | 5.93% | −1.11% |
| Chat triggered at A token 8 | 2 | 3.34% | 2.41% |

Scaling leaves five favorable pairs, with a median saving of 1.55%. Pair 1
moves to −8.62%. In that pair, stock A took 64.59 s versus 52.99 s on resident.
Dropping any one pair gives a raw range of 3.60% to 5.62% and a scaled range of
−0.76% to 2.26%. Keep all pairs. The correlation of paired resident/stock log
duration ratios for A and B is 0.961, falling to −0.083 without pair 1.
Subtracting the mean log ratios within each trigger group gives 0.956 and
−0.185 respectively. These are descriptive correlations on very few points.

The weighting also matters. Dividing the pooled B time ratio by the pooled A
ratio gives a 0.38% saving. Scaling with the square root of each pair's A ratio
gives 2.66%. None of these assumptions has been calibrated. A reads a full
prompt and B reuses 30,660 rows, runs later and pays its first dispatch.
Their sensitivities can differ. The six pairs repeat one workload. These data
support the registered screen result but do not isolate a kernel effect,
determine host speed or predict gains on other inputs.

## Reproduce

From the integrated checkout, run the following standard-library commands.

```sh
D=docs/prefill/project-cycle2/evidence/b-screen-32704-01
R=Research/ProjectPrefixSensitivity
python3 -I -B -S "$R/sensitivity.py" "$D"
python3 -I -B -S "$R/test_sensitivity.py" "$D"
```

The checker pins the package index, reconstructs both start-to-first-ID
intervals from each event, verifies pairing and repeated prompt, output and
active-state identities, and checks the raw timing rules. It retains the
original eligibility and on-time flags from the pinned report. It neither
launches processes nor modifies the original evidence.
