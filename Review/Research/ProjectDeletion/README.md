# Recovering a pending project opt-out

Run the standalone CPU tests from the repository root.

    python3 -I -B -S Research/ProjectDeletion/test_ledger.py -v

The tests create disposable SQLite databases. One stores a synthetic scope,
generation and state. A separate inventory stores rows named archive and key.
Four child processes exit abruptly before or after each simulated removal.
Another checks that a second process cannot accept deletion while a reader
is active. No model, engine, user files or key service are involved.

## Host sequence

1. Install the ledger once in a trusted directory. Reconnect with a verified
   16-byte scope. Never initialize a missing ledger as a recovery shortcut.
   The first opt-in requires explicit confirmation. Run the entire protected
   operation inside `authorized`, including publication. Never return a live
   reader from that callback.
2. Stop admissions and drain or cancel outstanding work. Call
   `request_delete(target)`. Acceptance requires a committed pending row.
   A busy or failed write is an error. Keep admission closed and retry.
3. Reconnect and check `pending()` for each known scope. Pass that exact
   target to `retry`. Both removal callbacks must check the generation
   atomically with removal. Each can confirm removal or verified absence.
   An inaccessible parent, a mismatched object or an unknown result must
   fail. A retry starts with the archive even if an earlier attempt removed it.
4. Only after both confirmations does the ledger commit the off state.
   Repeated deletion of that generation skips both callbacks. The scope and
   generation remain as a tombstone. A new opt-in must explicitly confirm
   the generation returned by `disabled()` and creates the next generation.
   A stale retry cannot touch the replacement.

## Limits

All cooperating operations use SQLite `BEGIN IMMEDIATE` with a rollback
journal, `synchronous=EXTRA` and zero busy timeout. This serializes unrelated
scopes too. External effects can repeat across a crash. Callbacks must be
idempotent. A crash before intent commits can leave the previous state enabled.

The host must authenticate scope and consent, maintain a trusted durable
ledger and object bindings, revoke readers, reconcile ambiguous commits and
schedule retries. The prototype assumes a stable local filesystem and no
ledger rollback, loss or substitution. It does not test power loss, physical
erasure, real storage leases, key services or integration with a running host.
