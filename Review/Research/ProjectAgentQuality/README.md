# Two 32K agent questions

**The wrong answer is present in a fresh, zero-reuse G64 process.** Agent A’s full 32,704-ID prompt has SHA-256 52558da3ef355969ae5cbf86b9425cb0d6677e839a7cc6b01dd4362805ac1e23. This same synthetic question was tested in [precision](../../docs/prefill/project-cycle/evidence/precision/records/plan.json) jobs 10–11 and [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/data/plan.json) jobs 14–15. It is separate from the eight-station dictionary and logbook questions.

| Agent | Expected and observed with BF16 cache or K32/V64 | G64 through first stop | Correct positions with G64 | Correct codes anywhere with G64 |
| --- | --- | --- | ---: | ---: |
| A | 372841 694512 852376 839527 | 372854 852376 839527 | 0/4 | 2/4 |
| B | 372841 694512 852376 275943 | 372841 694512 852376 275943 | 4/4 | 4/4 |

These are **two prompts on one shared project** with three common public facts and two different private tickets. Every repeat is an integrity check. Quality counts each prompt once. On A, G64 changes the fifth digit of the early code and omits the middle code. The late and private codes are present one slot early. Stopping later cannot repair the earlier substitution. The first differing ID is an output observation and does not locate a causal layer or prove a retrieval mechanism.

## Evidence strength

- The [published manifest](../../docs/prefill/project-verification/manifest.json) supplies prompt digests, field order and answer keys. The checker reads digit and space IDs before the first stop and recomputes positions and whole-answer accuracy. No generated text or post-stop content supplies extra credit. The expected digits are synthetic.
- The stock G64 answers in precision jobs 11 and 13 equal all 64 IDs in K32-02 controls 15 and 5. Fresh K32 jobs 14 and 4 give 8/8 positions, as do BF16 jobs 10 and 12. All 64 K32 IDs on A match BF16. On B all three agree through stop at ID 28, counting from one. K32 first differs from G64 at zero-based position 31 and from BF16 at 32.
- Separate G64 forced and natural roots come from [stop-32704](../../docs/prefill/project-cycle/evidence/stop-32704/registry.json). A ends naturally after 21 IDs and B after 28, including the stop. Their active histories contain 32,724 and 32,731 rows. Forced histories contain 32,767 rows. Digests are compared only at the corresponding length. A matching stream alone cannot establish matching KV.
- Selected v6/v7/v9 controls, agents, restart and v7 reversed roles include 11 actual hits on A’s 30,660-row prefix. All 11 forced streams and active hashes equal fresh A, across shared, live and restored paths. The stop, combined smoke, sender, handoff and prefix studies always run A first in the paired schedules. A has **zero prefix hits in all 44 checked natural records**, including controls. B has 40 natural hits. Both agents’ natural streams and digests match their respective standalone controls in all checked records. A retired slot after a deferral is checked as absent. The 44 records are not 44 independent questions.
- The [stopped fast-K32 study](../../docs/prefill/project-cycle2/evidence/fast-k32-01/index.json) supplies only its completed fresh A/B reference and native audit pairs. Both match K32-02 IDs and their own paired prefill and final plane digests. The study stopped on a later dictionary attempt. This supplies no shared K32 result or timing qualification. The sealed K32-02 and precision result files were redacted. Their public bytes are checked against package hashes and their original result associations against trace receipts.

## Protecting these tasks

Keep the original replay as a regression check, including A's failure. Require a distinct K32 profile and fresh per-profile active hashes before testing reuse. Bind the full forced A/B streams to K32-02 and natural streams through each first stop. Require correct private markers, no leakage, and separate forced and natural cache equality under sharing, interruption, rejection and retry. A producer-first trial still needs a complementary A-as-receiver trial to establish natural A reuse. Recheck capacity and residency independently. The two BF16 jobs sampled about 14.23 GiB each. The K32 jobs sampled about 10.78 GiB in standalone processes. Neither value establishes the shared reader’s peak or its speed.

## Reproduction

From the repository root with Python 3.10 or later, run the following commands. All reads are from fixed public files. No external tokenizer, raw prompts, models or devices are needed.

~~~sh
python3 -I -B -S Research/ProjectAgentQuality/join.py
python3 -I -B -S Research/ProjectAgentQuality/test_join.py -v
~~~

[report.json](report.json) is the deterministic stdout of the first command. The join checks only named public slices. It does not replace the original studies’ full verification, authorize new inputs or support deployment claims.
