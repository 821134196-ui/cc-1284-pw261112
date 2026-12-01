# Archive Volume Manager

A small, dependency-free Python archive volume that stores files as
content-addressed blobs and lets multiple frozen batches reference the same
physical block. Retention is counted from each batch's freeze instant; a
shared block is released only when its **last** holder's retention ends.

## Files

| Path | Purpose |
| --- | --- |
| `archive_volume/volume.py` | The manager (storage, journal, plans, budget). |
| `tests/test_volume.py` | 23 unit tests with real temp files + simulated crashes. |
| `tools/validate_real_files.py` | End-to-end run with a real `SIGKILL` mid-cleanup. |

No third-party packages; Python 3.11+ standard library only.

## Run

```sh
python3 -m unittest tests.test_volume -v      # 23 tests
python3 tools/validate_real_files.py          # real files + real process death
python3 archive_volume/volume.py --root /tmp/vol --batch B1 --path a.bin --file some/file
```

## Concepts

**Blob** — file named by its SHA-256. Identical content stored by two batches
takes one block. Blobs are live only while the journal lists a holder for
them; anything else is garbage, not budget.

**Batch** — `frozen_at + retention + extension = expires_at`. Freezing a new
batch never resets an old batch's clock. `extend_retention` pushes every
holding the batch owns later, and a previously computed release plan is
simply recomputed (the plan is a pure function of current state).

**Holding** — `(batch, path, blob, put_at, defer_until)`. A batch may hold
several paths; a path may be held by several batches. Per-path
`defer_until` extends one holding past its batch expiry.

**Release instant of a blob** = `max` of `max(batch.expires_at,
defer_until)` over all its holders. A shared block is attributed exactly once,
at that instant — never at the earliest batch's expiry.

## Writes

All writes are copy-on-write in the journal, then files:

- `put(batch, path, data)` — new blob bound to path; an existing binding for
  that batch+path is replaced. Other batches' bytes are untouched.
- `rename(batch, old, new)` — moves one batch's binding, blob unchanged.
- `defer(batch, path, until)` — per-holding deferred retention.

Writes to an expired batch are rejected (`BatchExpired`).

## Disk budget and release plan

`release_plan(deadline)` returns `ReleaseEvent`s ordered by time, each listing
the blobs freed at that instant and cumulative bytes. `budget(limit, deadline)`
reports `fits_now`, `fits_by_deadline`, `must_shed_bytes`, and
`frees_enough_by_deadline`. Shared blocks appear once, at their last-holder
release.

## Crash safety

The journal is an append-only log of CRC32-framed records: a `tx` intent record
followed by a `snapshot` commit record holding the full new state.

Recovery:

1. replay to the last committed snapshot; a `tx` without its commit is
   discarded whole; a torn trailing record is truncated;
2. sweep blob files with no holding.

Blob file deletion **always follows** the journal commit. A power loss after
the commit but before unlinking leaves orphans that recovery sweeps; a power
loss before the commit discards the transaction and leaves the old binding
intact. There is never a dangling reference.

## What the tests prove

- `SharingTests` — one physical block for two batches; an expired batch does
  **not** free a block a new batch still holds; a new batch reusing an old
  block keeps reading it after the old batch's cleanup.
- `WriteShapeTests` — overwrite/rename isolate other batches; deferred
  retention outlives batch expiry.
- `PlanAndBudgetTests` — ordered plan; shared block grouped at last expiry;
  extension moves the plan; budget shortfall verdict.
- `CrashTests` — simulated power loss after reclaim commit (orphan sweep),
  mid-unlink, before commit (rollback), during a put (old binding kept),
  torn journal tail; plus one combined extend+reuse+crash scenario.
- `tools/validate_real_files.py` — the same combined scenario driven by a
  real subprocess that is `kill -9`'d after the reclaim commit, restoring
  six files byte-for-byte against the original sources.
