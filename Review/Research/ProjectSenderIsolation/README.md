# Foreground failure while B waits

The original interactive host inspected a completed independent submission before dispatching B. Its helper accepted only a served chat or a never-claimed deferral. A correctly cancelled, denied, failed or claimed-and-deferred chat caused an exception before B could run. The same inbox could immediately admit B after the old host returned.

Run from the coordinator checkout with Swift 6 and both sibling worktrees available.

~~~bash
python3 -I -B -S Research/ProjectSenderIsolation/check.py
~~~

The check pins the three relevant files from each native revision. It interprets the actual inbox, detached producer and unchanged direct dispatch, disposition and scheduling methods. A synthetic 8192-ID agent flow supplies distinct suffixes around 6144 common rows. The fixture calls the real grant, prompt-poll, terminal-poll, delivery and publication APIs. It waits for the separate producer only to force a particular ordering. A second thread exercises receipt cancellation, grant revocation or consumer failure after four foreground deliveries. The test never times a model.

| Source | Expected behavior |
| --- | --- |
| project-before-commit at a61274113d180e1e5567b6edd9ad4be4ddcefcc8 | Eight cases. Five early failures skip B. After recording that exit the fixture runs B separately to verify the inbox remains usable. |
| project-sender-fault at 56630cc93be24618996fee4819be20b2f85f1706 | Eleven cases. Both agents publish once after each local chat loss. A legitimate unclaimed deferral permits one fresh direct attempt. A revoked grant before that attempt cannot publish. An invalid audit or agent-lane error prevents a successful report. |

The fixed host preserves the terminal chat status without replaying a claimed request. It audits both agent results and checks that the fresh trial has no slot-2 publication. A lost chat still fails the three-response trial. The error reports its status without any response IDs. Only an ordinary success may enter timing evidence.

The fixture substitutes in-memory publication markers for KV tensors and a synthetic active-state audit. The refusal case controls the disposition after claim. The B-arrival case delays the producer signal until B has opened. These checks establish control flow, grant handling and callback suppression at selected boundaries. They cannot establish actual model parity, resource admission, arbitrary race coverage, wall-clock latency or integration with an app. No registered device files or evidence are changed.
