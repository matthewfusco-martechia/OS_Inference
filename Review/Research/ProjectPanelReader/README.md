# Matrix-plan-01 stops before reader integration

**Do not stage the K64 collective.** [ProjectDeviceMatrixPlan](../ProjectDeviceMatrixPlan/README.md)
required both lengths to pass. The sealed sample passed the isolated numerical
comparisons (84 FP32 products, 1,200 BF16 outputs checked) but lost all six
shape medians per length in each timed scope. Both order strata were slower.
The FFN-only result is exploratory. No full-reader build or launch path is here.

Run the offline check from the research root. Set D to the directory containing
the sealed `records/` folder. The registration and evidence hashes are fixed
in the script. It first calls the pinned primary replay and then independently
recomputes the weighted medians and both order sums from the raw sample file.

~~~sh
D=docs/prefill/project-cycle2/evidence/matrix-plan-01/data
python3 -I -B -S Research/ProjectPanelReader/refusal.py "$D"
python3 -I -B -S Research/ProjectPanelReader/test_refusal.py
~~~

| Fresh IDs | All roles, control → K64 ms | Extra time | FFN extra time | Required cut | Useful TOP/s, control → K64 | Needed for cut |
|---|---:|---:|---:|---:|---:|---:|
| 8,192 | 180.497 → 270.697 | 49.973% | 49.018% | 3.72% | 29.978 → 19.989 | 31.137 |
| 32,704 | 714.439 → 1,049.190 | 46.855% | 48.206% | 4.99% | 30.239 → 20.591 | 31.827 |

Times are synchronized one-layer projection bundle estimates with real weights
and synthetic activations. Omit only the warmup pair. Weight full and tail
medians 3:1 or 15:1 and average layers 0, 19, 38. The raw integer total is
twice the sum over layers. Count two useful operations per multiply-add on
n−1 positions. Gate and up account for 34,816 of 64,512 equivalent
K=5,120 columns, down 17,408, Q and O 10,240, K and V 2,048. Individual role
times cannot be recovered by subtracting separately timed bundles.

The 3% whole-request planning threshold uses the
[prior AC transfer](../ProjectFreshArchitecture/README.md). Even retaining
95% of a hypothetical 32.84 hot TOP/s yields only about 3.16% / 1.85%
modeled savings against the two current controls. Reaching both operator
thresholds at 95% retention would need 33.51 hot TOP/s, or 35.37 at 90%.
These are break-even assumptions for a **different** primitive. They do not
change the frozen gates, identify a hardware limit or establish a measured
reader latency. Retain the existing K16 routes.
