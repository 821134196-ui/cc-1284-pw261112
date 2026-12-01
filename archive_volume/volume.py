"""Archive volume manager.

Storage model
=============
A *volume* is a directory holding content-addressed *blobs* plus a crash-safe
journal.  A blob's file name is the SHA-256 of its bytes, so identical content
committed by more than one batch occupies exactly one blob.  The journal is
the only source of truth: a blob is live only while some *holding* in the
journal points at it.  Blob files with no holding are garbage, not budget.

References
==========
A holding is ``(batch, path, blob, put_at, defer_until)``.  A batch may hold
many paths; a path may be held by many batches (that is what makes reuse of
old blocks possible).  A batch's retention clock starts at its ``frozen_at``
and never restarts.  For a blob shared by batches A and B the moment its last
reference may be released is::

    max(max(A.expires_at, A_defer), max(B.expires_at, B_defer))

and it is *reclaimable at time t* iff every holding on it has
``holding_release_ns <= t``.  A shared blob can therefore never be reported
as free just because the oldest referrer expired -- the unexpired referrer
still owns it.

Operations
==========
* ``freeze_batch(id, retention)`` -- start the retention clock.
* ``put(batch, path, data)`` -- bind a new blob to a path (overwrite if the
  batch already had one).  Copy-on-write: a new blob is created and the batch's
  binding moves to it atomically, so bytes under any other batch's holding
  are never mutated.
* ``rename(batch, old, new)`` -- move a batch's binding; the blob is unchanged.
* ``defer(batch, path, until)`` -- per-path deferred retention that outlives
  the batch expiry for that single holding.
* ``extend_retention(batch, extra)`` -- raises the batch expiry; every holding
  the batch owns gains that time.  Any earlier release plan is stale; the plan
  is a pure function of current state, so recomputing it is the whole answer.
* ``reclaim_due(at)`` -- delete blobs whose holders have all expired by ``at``
  via one journaled transaction, then delete files.  A crash between the
  journal commit and file deletion leaves orphans, never dangling references;
  recovery sweeps the orphans.

Disk budget and release plan
============================
``release_plan(deadline)`` returns events ordered by when a blob becomes
reclaimable.  Each blob appears once, at its last holder's release instant,
with its size attributed there -- shared blocks are counted once and never
snuck into an earlier batch's free space.  ``budget(limit, deadline)``
answers whether current usage fits the limit and whether reclaiming by the
deadline frees enough.

Crash safety
============
The journal is an append-only sequence of checksummed records: a ``tx``
intent record followed by a ``snapshot`` commit record.  Recovery replays to
the last committed snapshot; any tx without its commit is discarded whole and
a torn trailing record is truncated.  Recovery then sweeps blob files with
no holding.  Blob deletion therefore always follows the journal update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
NS_PER_SECOND = 1_000_000_000
NS_PER_DAY = 86_400 * NS_PER_SECOND

JOURNAL_NAME = "journal.log"
BLOBS_DIR = "blobs"
TMP_DIR = ".tmp"

_REC_HEADER = 12  # magic(4) + body length(4) + crc32(4)
_REC_MAGIC = b"VLOG"


def now_ns() -> int:
    return time.time_ns()


# ---------------------------------------------------------------------------
# data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    batch_id: str
    frozen_at_ns: int
    retention_ns: int
    extension_ns: int = 0

    @property
    def expires_at_ns(self) -> int:
        return self.frozen_at_ns + self.retention_ns + self.extension_ns


@dataclass(frozen=True)
class Holding:
    batch_id: str
    path: str
    blob: str
    put_at_ns: int
    defer_until_ns: int = 0


@dataclass(frozen=True)
class BlobMeta:
    sha: str
    size: int
    stored_at_ns: int


@dataclass
class State:
    batches: dict[str, Batch] = field(default_factory=dict)
    holdings: list[Holding] = field(default_factory=list)
    blobs: dict[str, BlobMeta] = field(default_factory=dict)

    # -- serialization -----------------------------------------------------

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "batches": {k: asdict(v) for k, v in self.batches.items()},
                "holdings": [asdict(h) for h in self.holdings],
                "blobs": {k: asdict(v) for k, v in self.blobs.items()},
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode()

    @classmethod
    def from_json(cls, raw: bytes) -> "State":
        d = json.loads(raw)
        return cls(
            batches={k: Batch(**v) for k, v in d["batches"].items()},
            holdings=[Holding(**h) for h in d["holdings"]],
            blobs={k: BlobMeta(**v) for k, v in d["blobs"].items()},
        )

    def copy(self) -> "State":
        return State.from_json(self.to_json())

    # -- queries -----------------------------------------------------------

    def holders(self, sha: str) -> list[Holding]:
        return [h for h in self.holdings if h.blob == sha]

    def live_blobs(self) -> set[str]:
        return {h.blob for h in self.holdings}


# ---------------------------------------------------------------------------
# journal
# ---------------------------------------------------------------------------


class JournalCorrupt(Exception):
    pass


def _encode_record(seq: int, kind: str, payload: dict) -> bytes:
    body = json.dumps(
        {"seq": seq, "kind": kind, "payload": payload},
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return (
        _REC_MAGIC
        + len(body).to_bytes(4, "big")
        + zlib.crc32(body).to_bytes(4, "big")
        + body
    )


@dataclass
class _Record:
    seq: int
    kind: str  # "tx" (intent) or "snapshot" (commit)
    payload: dict


class Journal:
    """Append-only, checksummed, crash-tolerant journal.

    A trailing partial/corrupt record is treated as a torn write, truncated,
    and reported through ``load()`` so recovery can normalize the log.
    """

    def __init__(self, path: Path):
        self.path = path
        self._seq = 0

    @property
    def seq(self) -> int:
        return self._seq

    def load(self) -> tuple[list[_Record], bool]:
        if not self.path.exists():
            return [], False
        data = self.path.read_bytes()
        recs: list[_Record] = []
        pos = 0
        good_end = 0
        n = len(data)
        while pos < n:
            if n - pos < _REC_HEADER:
                break
            if data[pos : pos + 4] != _REC_MAGIC:
                break
            length = int.from_bytes(data[pos + 4 : pos + 8], "big")
            crc = int.from_bytes(data[pos + 8 : pos + 12], "big")
            end = pos + _REC_HEADER + length
            if end > n:
                break
            body = data[pos + _REC_HEADER : end]
            if zlib.crc32(body) != crc:
                break
            rec = json.loads(body)
            if rec["seq"] < self._seq:
                raise JournalCorrupt(f"non-monotonic seq at offset {pos}")
            self._seq = rec["seq"]
            recs.append(_Record(rec["seq"], rec["kind"], rec["payload"]))
            pos = end
            good_end = pos
        repaired = good_end != n
        if repaired:
            with open(self.path, "r+b") as f:
                f.truncate(good_end)
                os.fsync(f.fileno())
        return recs, repaired

    def append(self, kind: str, payload: dict) -> None:
        rec = _encode_record(self._seq + 1, kind, payload)
        with open(self.path, "ab") as f:
            f.write(rec)
            f.flush()
            os.fsync(f.fileno())
        self._seq += 1

    def rewrite(self, records: Iterable[tuple[str, dict]]) -> None:
        """Atomically replace the log with freshly-numbered records."""
        tmp = self.path.with_name(f".{self.path.name}.compact-{uuid.uuid4().hex}")
        buf = bytearray()
        seq = 0
        for kind, payload in records:
            seq += 1
            buf += _encode_record(seq, kind, payload)
        with open(tmp, "wb") as f:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        fd = os.open(str(self.path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        self._seq = seq


# ---------------------------------------------------------------------------
# plan / budget result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReleaseEvent:
    at_ns: int
    blobs: tuple[str, ...]
    freed_bytes: int
    cumulative_freed_bytes: int


@dataclass(frozen=True)
class ReleasePlan:
    now_ns: int
    deadline_ns: int
    events: tuple[ReleaseEvent, ...]
    # per-blob release attribution, so callers can answer "when does this
    # block become free?" and assert sharing behavior
    blob_release_ns: dict[str, int]
    blob_bytes: dict[str, int]

    @property
    def freed_by_deadline_bytes(self) -> int:
        return self.events[-1].cumulative_freed_bytes if self.events else 0

    def release_at(self, sha: str) -> Optional[int]:
        return self.blob_release_ns.get(sha)

    def freed_bytes_for(self, sha: str) -> int:
        return self.blob_bytes.get(sha, 0)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class VolumeError(Exception):
    pass


class BatchExpired(VolumeError):
    pass


class MissingBlob(VolumeError):
    pass


# ---------------------------------------------------------------------------
# volume
# ---------------------------------------------------------------------------


class Volume:
    """A crash-safe archive volume.

    ``failpoint`` is an optional callable invoked at named checkpoints; tests
    use it to raise an exception and then reopen the volume to simulate a
    power loss at that exact point.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        clock: Callable[[], int] = now_ns,
        failpoint: Callable[[str], None] | None = None,
    ):
        self.root = Path(root)
        self.clock = clock
        self._failpoint = failpoint
        self.journal = Journal(self.root / JOURNAL_NAME)
        self.state = State()
        self.recovery_report: dict = {}
        self._open()

    # -- paths -------------------------------------------------------------

    @property
    def blobs_dir(self) -> Path:
        return self.root / BLOBS_DIR

    @property
    def journal_path(self) -> Path:
        return self.journal.path

    def blob_file(self, sha: str) -> Path:
        return self.blobs_dir / sha

    # -- boot / recovery ---------------------------------------------------

    def _open(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(exist_ok=True)
        (self.root / TMP_DIR).mkdir(exist_ok=True)
        for stray in (self.root / TMP_DIR).glob("*"):
            try:
                stray.unlink()
            except OSError:
                pass
        self.recovery_report = self._recover()

    def _recover(self) -> dict:
        recs, torn = self.journal.load()
        state_raw: bytes | None = None
        pending = 0
        for rec in recs:
            if rec.kind == "tx":
                pending += 1
            elif rec.kind == "snapshot":
                snap = rec.payload.get("snapshot")
                if snap is None:
                    raise JournalCorrupt("snapshot record without state")
                state_raw = snap.encode()
                pending = 0
        discarded = pending
        self.state = State.from_json(state_raw) if state_raw is not None else State()

        # phase 2: sweep blob files that no holding references
        live = self.state.live_blobs()
        orphans = 0
        for bl in sorted(self.blobs_dir.iterdir()):
            if bl.is_file() and bl.name not in live:
                bl.unlink()
                orphans += 1

        # prune metadata for blobs whose file is gone (defensive)
        removed_meta = 0
        for sha in list(self.state.blobs):
            if not self.blob_file(sha).exists():
                del self.state.blobs[sha]
                removed_meta += 1

        repaired = torn or discarded or orphans or removed_meta
        if repaired:
            # normalize: one committed snapshot is the new base state.  This
            # also discards dangling tx records from the crash.
            self.journal.rewrite(
                [("snapshot", {"op": "recover", "snapshot": self.state.to_json().decode()})]
            )
        return {
            "records": len(recs),
            "torn_tail_repaired": torn,
            "discarded_transactions": discarded,
            "orphans_swept": orphans,
            "missing_blob_meta_dropped": removed_meta,
            "normalized": repaired,
        }

    # -- journaled transactions -------------------------------------------

    def _checkpoint(self, name: str) -> None:
        if self._failpoint is not None:
            self._failpoint(name)

    def _commit_copy(self, mutator: Callable[[State], None], op: str) -> None:
        """Mutate a copy and publish it with one tx-intent + commit pair."""
        working = self.state.copy()
        mutator(working)
        self.journal.append("tx", {"op": op})
        self._checkpoint("tx:intent")
        self.journal.append(
            "snapshot", {"op": op, "snapshot": working.to_json().decode()}
        )
        self._checkpoint("tx:committed")
        self.state = working

    # -- batch lifecycle ---------------------------------------------------

    def freeze_batch(
        self,
        batch_id: str,
        retention_ns: int,
        *,
        frozen_at_ns: int | None = None,
    ) -> Batch:
        if retention_ns < 0:
            raise VolumeError("retention must be >= 0")

        def mutate(s: State) -> None:
            if batch_id in s.batches:
                raise VolumeError(f"batch {batch_id!r} already exists")
            s.batches[batch_id] = Batch(
                batch_id=batch_id,
                frozen_at_ns=self.clock() if frozen_at_ns is None else frozen_at_ns,
                retention_ns=retention_ns,
            )

        self._commit_copy(mutate, "freeze_batch")
        return self.state.batches[batch_id]

    def get_batch(self, batch_id: str) -> Batch:
        try:
            return self.state.batches[batch_id]
        except KeyError:
            raise VolumeError(f"unknown batch {batch_id!r}")

    def extend_retention(self, batch_id: str, extra_ns: int) -> Batch:
        if extra_ns < 0:
            raise VolumeError("extension must be >= 0")

        def mutate(s: State) -> None:
            b = s.batches.get(batch_id)
            if b is None:
                raise VolumeError(f"unknown batch {batch_id!r}")
            s.batches[batch_id] = Batch(
                b.batch_id, b.frozen_at_ns, b.retention_ns, b.extension_ns + extra_ns
            )

        self._commit_copy(mutate, "extend_retention")
        return self.state.batches[batch_id]

    def defer(self, batch_id: str, path: str, until_ns: int) -> Holding:
        """Deferred retention for one holding; effective even past batch expiry."""
        if until_ns < 0:
            raise VolumeError("defer time must be >= 0")

        def mutate(s: State) -> None:
            found = None
            for i, h in enumerate(s.holdings):
                if h.batch_id == batch_id and h.path == path:
                    found = i
            if found is None:
                raise VolumeError(f"{batch_id!r} has no holding on {path!r}")
            h = s.holdings[found]
            s.holdings[found] = Holding(
                h.batch_id, h.path, h.blob, h.put_at_ns,
                max(h.defer_until_ns, until_ns),
            )

        self._commit_copy(mutate, "defer")
        return next(
            h for h in self.state.holdings
            if h.batch_id == batch_id and h.path == path
        )

    def expired(self, batch_id: str, at_ns: int | None = None) -> bool:
        at = self.clock() if at_ns is None else at_ns
        return self.get_batch(batch_id).expires_at_ns <= at

    # -- reference math ----------------------------------------------------

    def holding_release_ns(self, h: Holding, s: State | None = None) -> int:
        s = self.state if s is None else s
        batch = s.batches.get(h.batch_id)
        if batch is None:
            raise VolumeError(f"holding references unknown batch {h.batch_id!r}")
        return max(batch.expires_at_ns, h.defer_until_ns)

    def blob_release_ns(self, sha: str, s: State | None = None) -> int:
        """Instant at which the blob's last reference may be released.

        Returns -1 for a blob with no holdings (already garbage, free now).
        """
        s = self.state if s is None else s
        hs = s.holders(sha)
        if not hs:
            return -1
        return max(self.holding_release_ns(h, s) for h in hs)

    # -- writes ------------------------------------------------------------

    def _write_blob(self, data: bytes) -> tuple[str, int, bool]:
        sha = hashlib.sha256(data).hexdigest()
        path = self.blob_file(sha)
        if path.exists():
            return sha, len(data), False
        tmp = self.root / TMP_DIR / f".blob-{uuid.uuid4().hex}"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(str(self.blobs_dir), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return sha, len(data), True

    def _bind(
        self,
        batch_id: str,
        path: str,
        sha: str,
        size: int,
        *,
        rename_from: str | None,
        op: str,
        defer_until_ns: int = 0,
    ) -> None:
        at = self.clock()

        def mutate(s: State) -> None:
            if batch_id not in s.batches:
                raise VolumeError(f"unknown batch {batch_id!r}")
            if rename_from is not None:
                src = [
                    h for h in s.holdings
                    if h.batch_id == batch_id and h.path == rename_from
                ]
                if not src:
                    raise VolumeError(
                        f"{batch_id!r} has no holding on {rename_from!r}"
                    )
                s.holdings = [
                    h for h in s.holdings
                    if not (h.batch_id == batch_id and h.path == rename_from)
                ]
            # overwrite: drop this batch's previous binding for the target path
            s.holdings = [
                h for h in s.holdings
                if not (h.batch_id == batch_id and h.path == path)
            ]
            s.holdings.append(
                Holding(
                    batch_id=batch_id,
                    path=path,
                    blob=sha,
                    put_at_ns=at,
                    defer_until_ns=defer_until_ns,
                )
            )
            if sha not in s.blobs:
                s.blobs[sha] = BlobMeta(sha=sha, size=size, stored_at_ns=at)

        self._commit_copy(mutate, op)

    def put(
        self,
        batch_id: str,
        path: str,
        data: bytes | bytearray | memoryview,
        *,
        defer_until_ns: int = 0,
    ) -> str:
        """Bind ``path`` in ``batch`` to a new blob.  Returns the blob sha."""
        self._assert_writable(batch_id)
        sha, size, _new = self._write_blob(bytes(data))
        self._checkpoint("put:blob_written")
        self._bind(
            batch_id, path, sha, size,
            rename_from=None, op="put", defer_until_ns=defer_until_ns,
        )
        return sha

    def put_file(
        self,
        batch_id: str,
        path: str,
        src: str | os.PathLike,
        *,
        defer_until_ns: int = 0,
    ) -> str:
        with open(src, "rb") as f:
            data = f.read()
        return self.put(batch_id, path, data, defer_until_ns=defer_until_ns)

    def rename(self, batch_id: str, old_path: str, new_path: str) -> str:
        """Move a batch's binding; no blob bytes are touched."""
        self._assert_writable(batch_id)
        hs = [
            h for h in self.state.holdings
            if h.batch_id == batch_id and h.path == old_path
        ]
        if not hs:
            raise VolumeError(f"{batch_id!r} has no holding on {old_path!r}")
        src = hs[-1]
        meta = self.state.blobs[src.blob]
        self._bind(
            batch_id, new_path, src.blob, meta.size,
            rename_from=old_path, op="rename", defer_until_ns=src.defer_until_ns,
        )
        return src.blob

    def _assert_writable(self, batch_id: str) -> None:
        if batch_id not in self.state.batches:
            raise VolumeError(f"unknown batch {batch_id!r}")
        if self.expired(batch_id):
            raise BatchExpired(f"batch {batch_id!r} has expired")

    # -- reads -------------------------------------------------------------

    def _resolve(self, path: str, batch_id: str | None = None) -> Holding:
        hs = [
            h for h in self.state.holdings
            if h.path == path and (batch_id is None or h.batch_id == batch_id)
        ]
        if not hs:
            raise VolumeError(f"no file at {path!r}")
        return hs[-1]  # latest binding wins for an unqualified read

    def read(self, path: str, batch_id: str | None = None) -> bytes:
        h = self._resolve(path, batch_id)
        blob = self.blob_file(h.blob)
        if not blob.exists():
            raise MissingBlob(f"blob {h.blob} for {path!r} is missing")
        with open(blob, "rb") as f:
            return f.read()

    def extract_to(
        self,
        path: str,
        dest: str | os.PathLike,
        batch_id: str | None = None,
    ) -> str:
        data = self.read(path, batch_id)
        with open(dest, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return hashlib.sha256(data).hexdigest()

    def paths(self, batch_id: str | None = None) -> list[str]:
        seen = []
        for h in self.state.holdings:
            if batch_id is None or h.batch_id == batch_id:
                if h.path not in seen:
                    seen.append(h.path)
        return seen

    # -- disk budget / release plan ---------------------------------------

    def _blob_size(self, sha: str, meta: BlobMeta | None = None) -> int:
        p = self.blob_file(sha)
        try:
            return p.stat().st_size
        except OSError:
            return meta.size if meta is not None else 0

    def physical_usage_bytes(self) -> int:
        total = 0
        for p in self.blobs_dir.iterdir():
            if p.is_file():
                total += p.stat().st_size
        return total

    def release_plan(
        self, deadline_ns: int, *, now_ns: int | None = None
    ) -> ReleasePlan:
        """Ordered reclaim events up to ``deadline_ns``.

        A blob is attributed to the maximum release instant over all its
        holders (or to ``now`` if it has no holders).  Shared blobs therefore
        appear once, at the last holder's release, never at an early batch's
        expiry.
        """
        now = self.clock() if now_ns is None else now_ns
        per_blob: dict[str, int] = {}
        sizes: dict[str, int] = {}
        for sha, meta in self.state.blobs.items():
            rel = self.blob_release_ns(sha)
            at = now if rel is None or rel < 0 else rel
            at = max(at, now)
            if at > deadline_ns:
                continue
            per_blob[sha] = at
            sizes[sha] = self._blob_size(sha, meta)
        grouped: dict[int, list[str]] = {}
        for sha, at in per_blob.items():
            grouped.setdefault(at, []).append(sha)
        events = []
        cumulative = 0
        for at in sorted(grouped):
            shas = tuple(sorted(grouped[at]))
            freed = sum(sizes[s] for s in shas)
            cumulative += freed
            events.append(ReleaseEvent(at, shas, freed, cumulative))
        return ReleasePlan(
            now_ns=now,
            deadline_ns=deadline_ns,
            events=tuple(events),
            blob_release_ns=per_blob,
            blob_bytes=sizes,
        )

    def budget(
        self,
        limit_bytes: int,
        deadline_ns: int,
        *,
        required_bytes: int | None = None,
        now_ns: int | None = None,
    ) -> dict:
        """Disk-budget verdict using the release plan.

        ``physical_usage_bytes`` counts every blob file on disk (including
        orphans awaiting a sweep); ``freed`` is what the plan releases by
        ``deadline``.  ``required_bytes`` is the amount that must be freed
        (e.g. to accept an incoming write).
        """
        if limit_bytes < 0:
            raise VolumeError("limit must be >= 0")
        now = self.clock() if now_ns is None else now_ns
        physical = self.physical_usage_bytes()
        plan = self.release_plan(deadline_ns, now_ns=now)
        freed = plan.freed_by_deadline_bytes
        projected = max(0, physical - freed)
        must_shed = max(0, physical - limit_bytes)
        need = must_shed if required_bytes is None else required_bytes
        return {
            "now_ns": now,
            "deadline_ns": deadline_ns,
            "limit_bytes": limit_bytes,
            "physical_bytes": physical,
            "freed_by_deadline_bytes": freed,
            "projected_bytes": projected,
            "must_shed_bytes": must_shed,
            "required_bytes": need,
            "fits_now": physical <= limit_bytes,
            "fits_by_deadline": projected <= limit_bytes,
            "frees_enough_by_deadline": freed >= need,
            "plan": plan,
        }

    # -- reclamation -------------------------------------------------------

    def _due_blobs(self, at_ns: int, s: State | None = None) -> list[str]:
        s = self.state if s is None else s
        due = []
        for sha in s.blobs:
            rel = self.blob_release_ns(sha, s)
            if rel < 0 or rel <= at_ns:
                due.append(sha)
        return sorted(due)

    def reclaim_due(self, at_ns: int | None = None) -> dict:
        """Release blobs whose last holder expired by ``at_ns``.

        Journal commit first (holdings and metadata removed), then unlink.
        A crash after the commit leaves orphan files for recovery to sweep.
        """
        at = self.clock() if at_ns is None else at_ns
        due = self._due_blobs(at)
        if not due:
            return {"at_ns": at, "released": [], "freed_bytes": 0}
        freed = sum(
            self._blob_size(sha, self.state.blobs.get(sha)) for sha in due
        )

        def mutate(s: State) -> None:
            dead = set(due)
            s.holdings = [h for h in s.holdings if h.blob not in dead]
            for sha in dead:
                s.blobs.pop(sha, None)

        self._commit_copy(mutate, "reclaim")
        self._checkpoint("reclaim:committed")
        unlinked = 0
        for sha in due:
            self._checkpoint(f"reclaim:before_unlink:{sha}")
            p = self.blob_file(sha)
            if p.exists():
                p.unlink()
                unlinked += 1
        self._checkpoint("reclaim:unlinked")
        fd = os.open(str(self.blobs_dir), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return {"at_ns": at, "released": due, "freed_bytes": freed, "unlinked": unlinked}

    # -- introspection -----------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "batches": {
                bid: {
                    "frozen_at_ns": b.frozen_at_ns,
                    "retention_ns": b.retention_ns,
                    "extension_ns": b.extension_ns,
                    "expires_at_ns": b.expires_at_ns,
                }
                for bid, b in self.state.batches.items()
            },
            "holdings": [asdict(h) for h in self.state.holdings],
            "blobs": {
                sha: {
                    "size": m.size,
                    "release_at_ns": self.blob_release_ns(sha),
                }
                for sha, m in self.state.blobs.items()
            },
            "physical_usage_bytes": self.physical_usage_bytes(),
        }


# ---------------------------------------------------------------------------
# tiny CLI for manual validation against real files
# ---------------------------------------------------------------------------


def _cmd_demo(args) -> int:
    vol = Volume(args.root)
    for batch_id, path, src in zip(args.batch, args.path, args.file):
        vol.freeze_batch(batch_id, args.retention_days * NS_PER_DAY)
        vol.put_file(batch_id, path, src)
    plan = vol.release_plan(now_ns() + args.deadline_days * NS_PER_DAY)
    for ev in plan.events:
        print(f"{ev.at_ns}: free {ev.freed_bytes} bytes ({len(ev.blobs)} blobs)")
    print(f"physical={vol.physical_usage_bytes()} bytes")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="archive volume manager")
    p.add_argument("--root", required=True)
    p.add_argument("--batch", action="append", default=[])
    p.add_argument("--path", action="append", default=[])
    p.add_argument("--file", action="append", default=[])
    p.add_argument("--retention-days", type=int, default=30)
    p.add_argument("--deadline-days", type=int, default=30)
    p.set_defaults(func=_cmd_demo)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
