# A contiguous K/V layout for 32K resident attention

The candidate changes where the single history converter writes BF16
values and where the resident attention kernel reads them. The goal is to
make adjacent matrix fragments cheaper to fetch. The experiment targets
fresh 32,704-token Qwen3-14B research requests on the 48 GiB M5 Pro.
Neither the 8K engine nor a production selector changes.

## Operation and expected cost

The converter still expands affine4 history once per active layer and
chunk, and reads current K and V directly from the original BF16 tensors.
Each complete 32-token slab gets eight KV heads. A head has eight
contiguous 32 × 16 K panels and four 32 × 32 V panels. The K matrix
operation consumes two vertically adjacent fragments. The V operation
consumes two horizontally adjacent fragments. Their row strides shrink
from 1,024 to 16 and 32 elements, respectively. A partial final slab keeps
the original token-major layout and masked loads. Packed cache pitch,
causal boundaries, reduction order, softmax, outputs and activation fusion
remain fixed. No command, padding, second conversion or intermediate
buffer is added.

This rearrangement can make the converter's stores less contiguous.
Any improvement in later reads must pay for that cost. The isolated test
times conversion and attention together. A change in logical stride does
not establish a reduction in physical memory traffic.

Compute a planning bound from a [verified final-token profile](final-token.md).
The budget script excludes the first chunk, which stays on the original
implementation, and sums the 585 affected conversion and attention pairs.
It reports the interval union separately because command times overlap.
The optimistic ceiling would delete both operations entirely. A practical
estimate instead subtracts the additional conversion time from the
possible saving on historical attention. The break-even fraction is
`added conversion time / historical attention time`.

```sh
python3 -I -B -S "$SRC/project_panel_budget.py" "$TAIL_OUT" --pin "$TAIL_PIN"
python3 -I -B -S "$SRC/project_panel_test.py"
```

## Compare operations before timing the full request

Use the private pbench setup from the [profiling recipe](README.md).
The parent is the installed m5attnl resident-fused build and its diagnostic
counterpart. The stager verifies the parent source plans and binaries.
It writes new destinations only and refuses to reuse a prior stage. The
expected stage digest is
`16302023e5557933ca10f71bbe4e6c87b9e0a351f933cba8ff3f21a2a512c680`.

```sh
python3 -I -B -S "$SRC/project_panel_stage.py"
bash panelprobe/build.sh
```

Run the probe on the idle M5 Pro within the existing serial queue. Both
queue flags must be active. Select a fresh file for the JSONL records.

```sh
panelprobe/bench full > "$PROBE"
python3 -I -B -S "$SRC/project_panel_probe.py" "$PROBE"
```

The 18 shapes include all 15 historical long chunks and three short
shapes as extra boundary checks. The probe uses seeded BF16 inputs,
quantized synthetic history and the same physical cache pitches as the
engine. The unused packed rows differ from the live inputs. It restores
the panel outputs through independent reshapes and transposes. Every
restored K/V word and every token-major K/V word is compared with the
MLX reference. The audit checks 602,869,760 dense values per method and
188,426,240 attention values per pass. Both methods must also reject
invalid shapes, cache states, scale or input types.

Each shape has one warmup per method and eight counterbalanced pairs.
Every timed call starts with the same packed state. Timing includes
conversion, dispatch, attention and stream completion. Finite outputs
must agree bit for bit with the untimed causal MLX reference. Inspect
`lengths.32704.vs_resident.panels` for the relevant comparison. The
8K cases have no authority to change short-prompt routing.

## Compare the engine

After reviewing the complete probe, use another fresh private output
directory. Registration records the probe digest and binary, generated
source receipt, runner hashes, control and candidate binaries and settings.
Replay requires the full exact audit.

```sh
for b in m5panels m5panelsdiag; do bash "build$b.sh" "$b" || exit; done
PIN=$(python3 -I -B -S "$SRC/project_panel_run.py" "$OUT" --init --probe "$PROBE")
```

Record the plan hash before launch. Execute each index from 0 through 8
in the serial queue with an idle check between attempts. Replay after the
last launch.

```sh
"$PY" -I -B "$SRC/project_panel_run.py" "$OUT" --pin "$PIN" --index "$I"
python3 -I -B -S "$SRC/project_panel_run.py" "$OUT" --pin "$PIN"
```

| Jobs | Document | Order |
| --- | --- | --- |
| 0–2 | Dictionary cache audit | Current, panel, unset-mode panel fallback |
| 3–5 | Dictionary timing | Original MLX, current, panel |
| 6–8 | Logbook timing | Panel, current, original MLX |

The installed and candidate settings are both resident-fused with strict
scheduling. The candidate appends `panels` to the successful M5UNIFIED
marker. The fallback runs the same candidate diagnostic without a selected
mode. Cache audits must match the original active byte count and digest.
The frozen scorer and all 64 forced predictions per task remain unchanged.
The screen rejects clock interruptions, power changes, unverified samples,
nonzero reuse or swap-outs and any change in the compared predictions.
A faster result on both tasks with a sampled candidate peak under 12 GiB
qualifies for a separate repeat. The two-document screen cannot establish
general model quality or justify integration on its own.
