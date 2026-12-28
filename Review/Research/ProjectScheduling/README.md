# Project session queue experiment

This portable C++17 policy models one serial execution lane. It calls the existing
OSC KV budget planner for every turn. It has no engine bindings or GPU work.

Run from the repository root.

    mkdir -p .build/project
    c++ -std=c++17 -Wall -Wextra -Werror -pedantic \
      -I Sources/OscillaEngine/include -I Research/ProjectScheduling \
      Sources/OscillaEngine/ProjectBudget.cpp Research/ProjectScheduling/ProjectQueue.cpp \
      tests/project/ProjectQueueTests.cpp -o .build/project/project-queue-tests
    .build/project/project-queue-tests --trace

## Admission and service

The host serializes events and supplies verified, nonzero scope identifiers for
owner, project, model and execution binding, and grant epoch. It must reauthorize
the caller on every request, supply only authorized public token IDs and revoke
expired grants. These synthetic identifiers confer no authentication. Scope and
ticket references stay local to one queue. A private branch belongs to one
scope and slot. Sharing requires an exact match through complete public chunks
of the same width. An edit leaves the old immutable mapping charged.

The two frozen ProjectPlan layouts reserve the last prompt ID for logits.

| Prompt IDs | Width | Last prefill chunk | Maximum public rows | Cold prefill steps |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,048 | 2,047 | 6,144 | 4 |
| 32,704 | 2,044 | 2,043 | 30,660 | 16 |

One step covers a completed chunk, a full 64-ID decode or a private chat.
The host acknowledges the matching scope and step serial only after all writes
drain. In-flight cancellation preserves the charge until then. A cancelled
replacement keeps its old branch. A failed device step drops tentative work,
including an interrupted turn. Release a retained branch by committed ticket.
Revoking the scope removes its queued work and frees the mapping and branches
after any outstanding step drains.

At most eight agent requests and sixteen chat tickets can be outstanding.
Only one agent turn per slot may wait or run. A zero ID indicates rejection.
Waiting tickets consume no KV. A memory-blocked head permits one fitting
younger turn, then requires a release or cancellation. Check blocked() between
turns for the current byte requirement. No history is automatically evicted.

Chat gets first service. A runnable background step follows each chat, even a
cancelled one. During prefill only one same-scope chat may use each completed
chunk boundary. A waiting foreign chat can be passed once, then gets priority
at the next eligible turn boundary. A cold turn therefore needs at most 5 or
17 background steps under sustained arrivals. This progress bound assumes
each step drains and the host continues dispatching. Capacity waits can be
indefinite. Decode is atomic in this simulation.

## Example trace

At the 2.5 GiB ceiling, ticket 1 holds an independent 32K history. Ticket 2
requests another. The smaller 8K ticket 3 can pass once. Ticket 4 waits.
Ticket 5 spends the full 2,560-row chat reserve and releases it on drain.

    waiting ticket 2 held 1509949440 required 3137863680
    bypassed once by 3 held 1911029760 required 3538944000
    chat ticket 5 charged 2028994560
    released 1 then committed 2 and 4 held 2312110080

All values are planned bytes for compressed KV, with 16 KiB pages in the
tests. The normal ceiling is 2,684,354,560 bytes. The explicit provisioned
comparison uses 4,294,967,296. A background turn protects 117,964,800 bytes
for one chat of up to 2,048 input and 256 output IDs. Chat KV is transient.
An adapter must actually drop that private allocation on drain or account for
retained chats separately. Multiple simultaneously live readers would also
need to charge any pre-existing allocations before admission.

The tests exercise synthetic queue events and planned byte counts. They do
not allocate real KV, execute a model, authenticate users, sample process
memory, or measure throughput, wait percentiles or cancellation latency.
Weights, scratch, allocator slack, queued prompts and actual device scheduling
remain outside the estimates. The component is separate from every runtime
and does not implement continuous batching.
