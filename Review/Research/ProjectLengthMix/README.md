# Which pairs can use the same project?

**Check actual prompt lengths before reserving a second history.** The matched benchmark holds each prompt at exactly 8,192 or 32,704 IDs. A different private question can change how even the first part of the project is read. Reusing a prefix with the wrong width would violate the current exact-replay rule.

## Workload

Keep the original synthetic project and its authorized cap. Freeze [16 questions](questions.json) before measuring their lengths. Each agent gets its own ticket. In one variant the ticket follows the project directly. In the other, keep the original private notes up to the ticket. Append the new question and the original answer template without padding. The user-facing example is a project with identical public records and independent private requests. The questions are a length test. No model generates answers here.

For each layout, consider the 240 ordered pairs of different questions. Also compare the 16 cases in which both agents ask the same question and 16 cases where the first request has the exact original length. Public project IDs must match the original in all cases. No answer, ticket or private note can enter shared storage. The repeated use of each question makes these counts dependent. They measure sensitivity to these lengths and cannot estimate the prevalence of compatible prompts in Oscilla.

## Independent checks

The CPU reference derives the full interval with a fixed number of chunks and a fixed width. It compares each shared prefix, clips it at the smaller authorized boundary and calculates KV page charges. The two inputs beyond these checks are the declared public cap and the synthetic account. The C++ test uses the unchanged matcher and allocation planner from `888664c`. It simulates only publication of a completed prefix. It never writes KV data or runs the model.

The C++ side also tries an unpublished mapping, another owner, zero permission, a first-token edit and a false width on mismatches. All must miss. The cost calculation starts with a 41-ID chat in memory, one 64-ID completion per agent and room for another chat up to 2,048 IDs with 256 outputs. Agent A builds the mapping, then B requests a slot, then B attempts to replace its own answer. A deferred attempt holds no new state. The second replacement cost is a planning bound. The ceiling is 2,560 MiB of KV. This does not estimate process memory or response time.

## Reproduce on CPU

Use Python with the pinned tokenizer package. Set TOKENIZER to the Qwen3 tokenizer file and PATCH to a checkout of the proposed project patch. The offline bundle can run the Python calculation without the optional native comparison.

~~~bash
D=Research/ProjectLengthMix
python3 -I -B -S "$D/test_mix.py"
"$PYTHON" -I -B "$D/mix.py" --tokenizer "$TOKENIZER" > mix.json
"$PYTHON" -I -B "$D/mix.py" --tokenizer "$TOKENIZER" --verify-cpp "$PATCH" > native-mix.json
cmp mix.json native-mix.json
~~~

The full CPU comparison exercises 1,090 original requests. For each, the matched token count and three byte totals must agree. The test uses an anonymous virtual mapping to construct a prefix descriptor. It never reads or writes model data.

## Decision

Begin with two already submitted tasks that have the same model, permission, matching public IDs and compatible compute boundaries. A compatible pair can use shared storage if the budget admits the second agent. When a pair cannot fit, defer or run sequentially in an isolated reader after safe release. Preserve the current private history until its owner releases it. Never change a question, add padding, expose a private tail or silently evict a branch to make a match.

The next experiment should compare scheduling by compatible widths within a fixed set of independently ready background jobs. Preserve chat priority and the oldest waiting task’s service budget. Compare end-to-end time, admissions, answers and queue wait against ordinary FIFO on the same arrivals. An alternative fixed-width reader changes chunk arithmetic. Keep it isolated unless every required prediction and cache check passes.
