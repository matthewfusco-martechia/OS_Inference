# Fresh reads by run order

**Decision.** Keep both orders in every new comparison. The incumbent won all eight historical pairs. Its measured advantage at 8K ranged from 13.28% to 25.62% across the two orders. Neither length met the interim goal. A gain measured in just one order could give a misleading estimate.

This offline calculation replays the [sealed AC-02 controls](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json) with the [original verifier](../../Review/Research/ProjectAC/controls.py). All measurements below came from that earlier run. The machine was a 48 GiB M5 Pro on AC, with Qwen3-14B 4-bit and zero reused IDs in fresh processes. The original stock reader and the length-specific research incumbent each start the clock with prepared IDs after loading. Stop at the first greedy ID. Loading, tokenization and UI presentation are outside this interval.

| Input IDs | Original first | Incumbent first | Pooled reduction | Incumbent wait range | Sampled peak, original → incumbent |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 13.28% | 25.62% | 20.02% | 8.038–8.433 s | 9.534 → 9.527 GiB |
| 32,704 | 15.56% | 18.15% | 16.89% | 44.011–46.072 s | 10.699 → 10.950 GiB |

Each order contains two pairs, one dictionary and one logbook. Each document appears again with reversed order. Savings are one minus the sum of incumbent times divided by the corresponding original sum. The pooled calculation uses all four pairs per length. Two pairs per order cannot establish why the estimates differ. The measured 32K increase in sampled peak is about 0.251 GiB. The maximum is a sample and can miss a transient spike.

## Distance from the original target

| Input IDs | Original mean | Incumbent mean | Further cut to 30% | Further cut to 60% |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 10.32047352075 s | 8.25459708325 s | 1.0303 s (12.48%) | 4.1264 s (49.99%) |
| 32,704 | 54.255506469 s | 45.09126231225 s | 7.1124 s (15.77%) | 23.3891 s (51.87%) |

The goals use the original means. The percentages in parentheses use the incumbent means. Exact integer sums determine threshold decisions before rounding. Any new candidate needs a contemporaneous incumbent comparison in both orders and a separate quality review. Keep prefix hits out of this panel.

## What the answers show

Both routes agreed on all timed 64-ID sequences. The diagnostic dictionary runs separately checked the active cache. The repeated runs used two unique tasks per length. At 8K both readers had 15/16 fields and **one of two exact answers**. At 32K both had 4/16 fields and **zero of two exact answers**. The original fixed-length score cannot supply a natural-stop completion rate, correct tasks per minute or a score on unseen problems. The two widths and the separate precision-transfer edits have different questions.

## Replay

Run from the repository root with Python 3.11 or later.

~~~sh
python3 -I -B -S Research/FreshOrders/test_orders.py
python3 -I -B -S Research/FreshOrders/orders.py | shasum -a 256
~~~

Expected SHA-256 is 9aeecc3d8e9348ff38c61ae4aeb62920f6888dfbff1decc1b601c8e69e1d53f9. Six tests cover the pinned replay, order groupings, sub-nanosecond mean thresholds, altered controls, incomplete pairs and changed bytes. This supplement does not launch jobs, open reserved prompts, attest a new device run or authorize a release.
