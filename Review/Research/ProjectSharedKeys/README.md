# Two agents and a private chat with K32 keys

Can the 32K project reader preserve [two correct standalone answers](../ProjectAgentQuality/README.md) when the second agent reuses history and a chat interrupts the first? This is a separate synthetic host. The public engine, weight format, original G64 project reader and existing cache files are unchanged.

## Changes in the isolated build

* The 40 layers and eight KV heads store four-bit codes. Each key scale and additive offset covers 32 channels. Values and weights keep groups of 64. One head needs 64, 8, 8, 64, 4 and 4 bytes in its six planes. The implementation uses 48,640 bytes per token across the model.
* The stager regenerates the exact [standalone K32 Metal code](../ProjectSelective/stage.py). Both project-aware attention functions use the new key indexing for mapped and private rows. A separate execution identifier binds permissions to this configuration. Only the 14 named 32K commands are accepted. The host checks the original synthetic fixture registry and model. No restart or user input path is enabled.
* In the [writer](Append.swift.in), the absolute position advances across the full prompt. The private write position subtracts the authorized shared length. Previously published rows remain read-only. Attention reconstructs historical K and V with separate scales. The 2,044-token balanced boundaries and live BF16 rows stay fixed for the two long agents.
* For the 160-token chat, the prior short route quantized even the live prompt. The experimental route uses BF16 for that initial attention and switches to K32/V64 for native decode. An observed difference on that chat could have either cause. Compare every loaded chat to the fresh K32 chat and require the original natural answer. Only the forced predictions after its stop may differ from G64.

## Memory and qualification

The [independent ledger](ledger.py) computes the planned cache budget for every command. The 30,660 eligible public rows occupy 30,720 allocated rows or 1,425 MiB. A private agent tail and the chat reserve each need 118.75 MiB. The private ticket needs 23.75 MiB. With sharing, the three retained slots occupy 1,686.25 MiB, and the largest admission including reserve is 1,805 MiB. Without sharing, simultaneous admission would need 3,158.75 or 3,182.5 MiB. Both exceed 2,560 MiB. Require explicit release of A before B can run on those commands.

These are allocation calculations. The active cache digest excludes pitch padding and the last predicted ID. A drained speculative write inside the private pitch is outside the logical active history. The tests verify logical isolation and authorization. They cannot prove physical erasure or predict peak process memory.

The [independent collector](../ProjectSharedKeysCheck/README.md) must verify six fresh controls first, then all eight loaded processes in order. The 30 completed turns cover 1,017 IDs. Check four additional cancelled callbacks. A builds the prefix here. Its natural-stop performance as the second agent still needs a separate control. This experiment uses already seen inputs and cannot qualify a release or change the original retrieval score.

## Reproduce

Run these checks from the research root. The optional native test uses the matching combined source tree, its pinned C++ fixtures and a mock backend. It tests prefix import and export, rejection of G64 or exchanged plane extents, branch isolation and allocation. It never opens a checkpoint.

~~~sh
R=Research/ProjectSharedKeys
python3 -I -B -S "$R/test_stage.py"
python3 -I -B -S "$R/test_ledger.py"
python3 -I -B -S "$R/ledger.py"
python3 -I -B -S "$R/test_stage.py" --combined ../project-combined --native
python3 -I -B -S "$R/stage.py" --combined ../project-combined
~~~

The generator requires the combined source inventory from revision `17f588fd5390862e688b91859d83eeaf2ef7096e`. Its stage SHA-256 is `cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1`. With an approved device slot, choose a new private subdirectory of `.build`, pass it as `--out`, verify the printed digest and run its `build.sh` with the pinned Release dependency directory under the shared lock. Recheck the full source inventory with `--out` and `--check` before registration. Keep build products and private logs out of the review archive.
