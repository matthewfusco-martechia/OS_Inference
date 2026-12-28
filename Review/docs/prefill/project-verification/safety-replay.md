# Rechecking project sessions after the lease change

Run `bash tests/project/check_safety.sh` on a development Mac. The test uses synthetic host metadata and the real KV admission planner. It checks scope bytes, changed inputs, revocation, cancellation and deferral. It never opens model weights or a Keychain item.

The default 2,560 MiB KV limit still applies. In the 32,704-token case, a partial hit on one 2,044-token chunk can retain a 30,720-row mapping. Generating 64 tokens takes a 31,232-row private allocation. With the 2,560-row chat reserve, the planner needs 2,835 MiB. Defer the turn. A separate fresh retry can fit after a full reset and a successful authorization check. A model change requires discarding the reader. Keep reset and forget available for cleanup.

## Hardware evidence

Preserve all historical evidence under its original executable digest. Follow the [pilot instructions](README.md) with new build and result directories. Run separate reports for each probe build, including serial and parallel fingerprint variants. Never combine earlier controls with a new probe.

Before timing, set `OSCILLA_MODEL_DIR` to the registered checkpoint and `probe` to the new executable. Run outside active measurements. Keep the sidecar and its printed pin separately, outside the sealed evidence directory.

```bash
sidecar=.build/project/v6-registration.json
pin=$(python3 -I -B -S scripts/project/registration.py register "$sidecar" --binary "$probe")
echo "$pin"
```

After the campaign, use `dir` for its phase directory root. Supply each completed phase to link its original five-file plan to the probe.

```bash
python3 -I -B -S scripts/project/registration.py verify "$sidecar" --binary "$probe" --pin "$pin" \
    --phase "$dir/8192-controls" "$dir/32704-controls"
python3 -I -B -S scripts/project/registration.py replay "$sidecar" --pin "$pin" \
    --phase "$dir/8192-controls" "$dir/32704-controls"
```

Registration and live verification read all ten checkpoint inputs. Offline replay checks the external pin, the ten expected digests in lease order and any supplied phase plans. It does not open the executable or checkpoint. These checks cannot attest to the contents of the running process. Continue to verify the results separately.

* At both 8,192 and 32,704 tokens, repeat `controls`, `restart`, `repeat`, `miss` and `edits` for storage claims. Saving and loading now require a live checkpoint lease. Extra checks before token delivery can affect timings. The miss phase exercises absent and damaged entries and a width mismatch.
* Repeat `cancel` and `isolation` to check branch preservation and rejected cross-project access. For a complete campaign also repeat `agents`, `reverse`, `short`, `chat-forward` and `chat-reverse`. A partial campaign covers only the measured cases.
* The ordinary CLI is unchanged. Its acceptance gates remain separate. The pilot does not qualify a production host. That host must supply an authorization lease for live checks, serialize opt-out with active requests and publication, revoke all readers, enforce immutable model inputs and retry failed deletion.
