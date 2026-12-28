# B-only attention on a verified history

The [packed projection test](README.md) measures how an empty read transfers to a busy project. This test changes only the **second** agent. The first agent, private chat, decode and release routes stay on the original implementations. A shared hit cannot improve a first read with an empty cache.

B uses 30,660 authorized public rows. The public pages are physically laid out at a 30,720-row head pitch. The next 2,043 rows are private BF16 input, followed by the ordinary last-token step. Preserve the single private cache append. Never read 2,043 new rows from the last public page or from unfilled private capacity. The intervention reads each input using its own layout and avoids forming a six-plane concatenation. Bytes of logical outputs avoided do not establish reduced memory traffic.

Use OS_Inference revision b57e65250a9781a417e0c9c75bb682ded8d4d2d4 in an isolated checkout S. The normal host and original 128K checkpoint are required. Use the variables in the [projection setup](README.md). Keep the M5 stage, its source inputs and its binary fixed across both profiles.

~~~bash
(cd "$S" && python3 -I -B -S Research/ProjectPrefixAttention/stage.py --name prefix-01 --pbench "$PB")
# Check stage 388d72d46ef3948177f1c9534f84ede6799a43e34a42e8d798f0474a7dcc050a
(cd "$S" && bash "$LOCK" bash .build/project/prefix-01/build.sh "$XCODE")
P="$S/.build/project/prefix-01/project-probe"
R=Research/ProjectPathCheck/prefix.py
~~~

Use the [isolated host procedure](SCHEDULING.md#reproduction) starting at the init command, overriding R and P as above and setting N to 32704. The [checker](prefix_verify.py) also exposes the schedule with --profile and --dry-run.

* **Audit first.** Set PROFILE to audit. Compare the BF16 bit patterns of every expanded key and value and every attention output across B's 39 full layers. Total required coverage is 3,020,000,256 words. Check the natural prediction streams and all three active states against independent controls. Require screen_allowed from the sealed replay before starting timed trials. Do not pool audit time with user-visible performance.
* **Time six pairs.** Set PROFILE to screen with new D and OUT. Run all 12 fresh processes. The sender arrives during A's generation at ordinal 1 or 8. Both orderings occur equally often within the two arrival groups. Charge B for first use. Retain the cost of producing the public prefix in whole-workload time. The primary clock runs from B's service start to B's first delivered ID. Also report B's visible and admission-to-visible clocks, the first agent, scheduled chat and the last completion.
* **Decision.** Require exact control streams and state, correct visible chat, authentic interruption and resumption, clean sampling, zero swap-outs and sampled process memory below 12 GiB. The second agent must win at least five of six clean pairs and reduce the ratio of mean waits by at least 3%. Both execution orders and every single-pair omission must improve. Require earlier visible text for B, shorter B service and earlier last output. Reject more than 3% deterioration of A or 10% of intended chat wait. A pass can justify testing other inputs. It cannot qualify the engine for release.
