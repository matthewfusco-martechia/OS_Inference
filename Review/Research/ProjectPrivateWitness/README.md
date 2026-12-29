# Private chat retained across creator cancellation

This is an isolated M5 Pro source fixture for a single synthetic owner. It combines the real no-copy public prefix path of [PrefixJoint](../ProjectPrefixJoint/README.md) with the two-slot cancellation rules of [CreatorOwner](../ProjectCreatorOwner/README.md) and the private plane observer of [TensorCustody](../ProjectTensorCustody/README.md). It has no model, decode path, interactive user, external task input, persistence or admission authority. **The credit is always zero.**

## Offline review

Run from the review root with Python 3.10 or newer.

~~~sh
python3 -I -B -S Research/ProjectPrivateWitness/test_receipt.py
~~~

This needs only `receipt.py` and `test_receipt.py`. The eight tests reconstruct synthetic records and reject omissions, extra attempts, swaps, changes to every individual event, skipped callbacks, mutation-control substitution, early credit and invalid memory observations. They perform no native compilation.

The optional dry source checks require the pinned original project-combined tree. They render in memory. The three source tests check both inventories, the public and private guards, and altered prerequisites.

~~~sh
python3 -I -B -S Research/ProjectPrivateWitness/stage.py --sources ../project-combined
python3 -I -B -S Research/ProjectPrivateWitness/test_sources.py ../project-combined
~~~

| Material | SHA-256 |
| --- | --- |
| G64 source inventory | `fa766d5537c03541bfaee6e0e18b6027f7075a72e73576f1371e120d43f3e420` |
| K32/V64 source inventory | `f82808064ef4eb25791e9a54d8850452fc9246da9f40e9185cf0d2494b606ab9` |
| Stager | `323bd5be2162f91417d005b703ac21b444444ae63a0dbf53098c4b43b32bdedd` |
| Receipt checker | `cf62d0882bf52dfdb0e042718742c76ae0e541368ce6e173cb0a5ac5d7bbf50e` |

## Test sequence

1. Start one original-width CREATE for a synthetic 32,704-token request. Fill and seal a fresh public candidate with 30,660 active rows in 15 chunks on a 30,720-row mapping. Keep all 240 public MLX and Metal aliases. The creator's 2,560-row private tail is a reservation only.
2. Pause the creator, consume the separately authorized private chat grant for slot 2, and allocate 240 genuine MLX-owned buffers. Use a 160-token private prompt shape with limit 64 and seven synthetic predictions. Active length is 166. The child uses no public rows. The holder must bind each exact descriptor, allocator owner, extent, stride and span before the private Metal wrappers are created.
3. Metal fills the active rows only. Each head of each plane has a known byte value. A completed blit to independent storage checks every active and padding byte. Materialize the Swift handles and publish the child. Make 240 additional private MLX views of the identical addresses. Compute separate SHA-256 digests through the branch and the alias family. The portable checker derives the reference from plane number, head and layout. It excludes every inactive row. The device checks all 346 spare rows per head for zero separately.
4. Refuse the child ticket as a creator cancellation, accept the creator's own ticket once and refuse its duplicate. The child remains authorized. Its active bytes must match after cancellation. Release the public views in the assigned order with both callbacks, one unmap, one registry take, stale and duplicate cursor challenges, and a withheld first acknowledgment. The cursor tracks the later child serial 2 while the released mapping belongs to creator serial 1.
5. The four retain cases require a second independent private GPU copy with no changes, matching both digests before acknowledgment, and matching both again after reconciliation. Only then may the trusted owner detach the chat. The original synthetic creator obligations are reconciled separately. The entire private allocation remains charged.
6. The two mutation controls use the same Metal-first path. Before the second acknowledgment, the private blit deliberately changes four **synthetic** active bytes in plane 239, head 7, row 165 to 255. The tensor identities must still pass. Both digests must match the independently predicted altered result. The observed difference forces invalidation, a stopped bridge and no acknowledgment. There is no detach receipt or retry.
7. In each case one alias of each family is deliberately held back after releasing the first 239. Each callback carries an owner token for the original plane. Metal supplies the returned span. MLX runs a payload closure holding its bound span, whose address was separately checked through the view. The callbacks never call the actor. Count both callback and final token destruction. Keep one original materialized array after the private alias families disappear. On clean detach `ArraysPending` must persist until it is dropped. On a veto the holder stays quarantined through teardown. Require all 240 original allocator Data weak observers to expire and zero lost public witnesses.

Each attempt is a fresh process. The artifact schedule is fixed via `receipt.CASES`, with two retain orders per layout followed by one mutation per layout. The ordinary alias order applies to both the public and the private families.

| Per child | G64 | K32/V64 |
| --- | ---: | ---: |
| Public mapping, MiB | 1,350 | 1,425 |
| Reserved foreground before child, MiB | 112.5 | 118.75 |
| Child active bytes | 7,649,280 | 8,074,240 |
| Child backing and terminal pending charge after clean detach, MiB | 22.5 | 23.75 |
| Terminal pending charge after mutation veto, MiB | 1,485 | 1,567.5 |

The foreground reserve is available to the child. The mutation debit already includes the private allocation. Measured quantities must remain separate from the synthetic issuer's arithmetic. The fixture reuses the 2,560 MiB KV ceiling and symbolic 16 KiB model bucket. The model-free task cap is strictly below 4 GiB for each of resident high water, footprint high water, Darwin wait4 RSS and observed Metal allocation. These indicators overlap. A sampled GPU maximum cannot rule out a missed process spike.

## Coordinator interface

The coordinator owns registration, locks, launch and independently sealed replay. Require independently pinned, currently valid PrefixDevice and PrefixJoint results on the same host before use. Preserve the existing Release product pins and validate the reviewed MLX sources alongside them. Use the original power, swap and exclusive queue guards throughout. Stop the series on any incomplete attempt, unexpected output, crash, timeout, failed veto or resource violation. Never retry a failed row under the same registration.

* `python3 -I -B -S Research/ProjectPrivateWitness/stage.py --check` performs only a coordinator-run native syntax and Swift type check. It requires the existing compiler environment and reviewed native sources.
* `stage.compile_one(slot, layout, typecheck=False)` builds only the standalone witness in a fresh empty canonical directory. The coordinator must protect the operation and verify `stage.products()` before and after. Pin both returned inventories and distinct executable digests. No package fetching, engine build or model access is needed.
* Invoke `private-witness ORDER MODE` once per registered child with exactly the order and mode from `receipt.CASES`. The retained orders are `mlx_first` and `metal_first`. Only `metal_first` supports `mutate`. The isolated process requires `OS_PRIVATE_WITNESS=1`, `OS_CORE_QUEUE=1`, `OS_LOCAL_M5_QUEUE=1`, `OS_REQUIRE_POWER=1` and no `OSCILLA_MODEL_DIR`. Those indicators cannot confer permission or establish lock ownership.
* Pass successful, stderr-free stdout bytes and the recorded lifetime Darwin peak RSS bytes to `receipt.parse_stdout(layout, order, mode, raw, peak)`. Preserve the returned lines and memory dictionary. After independent host replay, call `receipt.verify(rows)` with exactly six dictionaries containing only `layout`, `order`, `mode`, `lines` and `memory`. This function checks the ordered payload. The external caller must bind each row to the real process, its control inputs, host, binary, clocks, power, evidence digest and parent registrations.

## What remains unproved

Even a successful physical series would demonstrate one synthetic cancellation ordering, controlled writes and observed alias lifetimes on one host. Swift materialization prevents wrapper replacement. It cannot prevent writes from privileged aliases between checks. The mutation case tests this distinction deliberately. Weak observer expiration shows that the original Data owners no longer have strong references. It cannot certify the allocator returned pages to the OS, the Metal pool released its backing, or no other raw aliases exist. All private credit remains withheld. The real reader would also require trusted authorization, exclusive mutation capability, independent active-state checks, audit of every error path, verified scratch capacity and fresh model parity. No user-facing behavior or performance conclusion follows from these fixtures.
