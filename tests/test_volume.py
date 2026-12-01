"""Tests for the archive volume manager.

Everything here uses real files in a temporary directory.  "Power loss" is
simulated with a failpoint that raises out of a Volume operation; the test
then reopens the same volume root with a fresh Volume and checks what
survives.  The clock is injected so retention arithmetic is exact.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from archive_volume.volume import (  # noqa: E402
    NS_PER_DAY,
    Volume,
    VolumeError,
    BatchExpired,
    MissingBlob,
)

T0 = 1_700_000_000 * 1_000_000_000  # arbitrary epoch, ns


class FakeClock:
    def __init__(self, t0: int = T0):
        self.t = t0

    def __call__(self) -> int:
        return self.t

    def advance_days(self, days: float) -> None:
        self.t += int(days * NS_PER_DAY)


class Crash(Exception):
    pass


class Tripper:
    """Failpoint callable that raises once a named checkpoint matches."""

    def __init__(self, *needles: str):
        self.needles = needles
        self.tripped: str | None = None

    def __call__(self, name: str) -> None:
        if self.tripped is None and any(n in name for n in self.needles):
            self.tripped = name
            raise Crash(name)


class VolumeTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "vol"
        self.clock = FakeClock()
        self.vol = self._open()

    def tearDown(self):
        self._tmp.cleanup()

    def _open(self, failpoint=None) -> Volume:
        return Volume(self.root, clock=self.clock, failpoint=failpoint)

    def _simulate_crash(self, failpoint, action):
        """Run `action` until it raises from a failpoint, then reopen."""
        self.vol._failpoint = failpoint
        with self.assertRaises(Crash):
            action()
        self.vol = self._open()
        return self.vol

    # -- real small files -------------------------------------------------

    def write_file(self, relpath: str, content: bytes) -> Path:
        p = Path(self._tmp.name) / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        return p

    def assert_file_bytes(self, path: str, expected: bytes, batch_id=None):
        self.assertEqual(self.vol.read(path, batch_id), expected)


class BatchClockTests(VolumeTestCase):
    def test_retention_counts_from_freeze(self):
        b = self.vol.freeze_batch("A", 10 * NS_PER_DAY)
        self.assertEqual(b.frozen_at_ns, self.clock.t)
        self.assertEqual(b.expires_at_ns, self.clock.t + 10 * NS_PER_DAY)
        self.assertFalse(self.vol.expired("A"))
        self.clock.advance_days(10)
        self.assertTrue(self.vol.expired("A"))

    def test_freeze_a_later_batch_does_not_reset_old_clock(self):
        a = self.vol.freeze_batch("A", 5 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.clock.advance_days(3)
        b = self.vol.freeze_batch("B", 30 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.assertEqual(a.expires_at_ns, T0 + 5 * NS_PER_DAY)
        self.assertEqual(b.expires_at_ns, T0 + 33 * NS_PER_DAY)

    def test_expired_batch_rejects_writes(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY)
        self.vol.put("A", "f", b"x")
        self.clock.advance_days(2)
        with self.assertRaises(BatchExpired):
            self.vol.put("A", "f", b"y")


class SharingTests(VolumeTestCase):
    def test_two_batches_share_one_physical_blob(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY)
        self.vol.freeze_batch("B", 30 * NS_PER_DAY)
        data = b"shared-content"
        sha = self.vol.put("A", "a.bin", data)
        sha_b = self.vol.put("B", "b.bin", data)
        self.assertEqual(sha, sha_b)
        self.assertEqual(len(list(self.vol.blobs_dir.iterdir())), 1)
        self.assertEqual(self.vol.physical_usage_bytes(), len(data))
        self.assert_file_bytes("a.bin", data, "A")
        self.assert_file_bytes("b.bin", data, "B")

    def test_shared_blob_is_not_single_batch_free_space(self):
        """Old batch expires; the reused block is still held by a new batch.

        The release plan must not report the shared block as free at the old
        batch's expiry, and reclaim must not delete it.
        """
        self.vol.freeze_batch("OLD", 1 * NS_PER_DAY, frozen_at_ns=T0)
        data = b"payload" * 10
        self.vol.put("OLD", "old.bin", data)
        self.clock.advance_days(5)
        self.vol.freeze_batch("NEW", 20 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.vol.put("NEW", "new.bin", data)
        sha = hashlib.sha256(data).hexdigest()

        plan = self.vol.release_plan(
            deadline_ns=self.clock.t + 30 * NS_PER_DAY
        )
        self.assertEqual(plan.release_at(sha), T0 + 25 * NS_PER_DAY)
        self.assertEqual(plan.freed_bytes_for(sha), len(data))

        # A plan ending before NEW's expiry must not count this blob at all.
        early = self.vol.release_plan(deadline_ns=T0 + 2 * NS_PER_DAY)
        self.assertNotIn(sha, early.blob_release_ns)
        self.assertEqual(early.freed_by_deadline_bytes, 0)

        out = self.vol.reclaim_due(at_ns=T0 + 2 * NS_PER_DAY)
        self.assertEqual(out["released"], [])
        self.assert_file_bytes("new.bin", data, "NEW")
        self.assertEqual(self.vol.physical_usage_bytes(), len(data))

    def test_reclaim_only_after_last_holder_expires(self):
        self.vol.freeze_batch("OLD", 1 * NS_PER_DAY, frozen_at_ns=T0)
        data = b"shared"
        sha = self.vol.put("OLD", "old.bin", data)
        self.clock.advance_days(5)
        self.vol.freeze_batch("NEW", 20 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.vol.put("NEW", "new.bin", data)

        self.clock.advance_days(21)  # NEW expired too
        out = self.vol.reclaim_due()
        self.assertIn(sha, out["released"])
        self.assertEqual(out["freed_bytes"], len(data))
        self.assertEqual(self.vol.physical_usage_bytes(), 0)
        with self.assertRaises(VolumeError):
            self.vol.read("old.bin", "OLD")
        with self.assertRaises(VolumeError):
            self.vol.read("new.bin", "NEW")

    def test_new_batch_reuse_survives_old_batch_reclaim(self):
        self.vol.freeze_batch("A", 2 * NS_PER_DAY, frozen_at_ns=T0)
        data = b"reuse-me" * 20
        sha = self.vol.put("A", "gen1.bin", data)

        self.clock.advance_days(3)  # A expired, but data is still on disk
        self.vol.freeze_batch("B", 40 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.vol.put("B", "gen2.bin", data)
        self.assertEqual(
            hashlib.sha256(data).hexdigest(), sha,
            "new batch must reuse the same physical block",
        )

        out = self.vol.reclaim_due()
        self.assertNotIn(sha, out["released"])
        self.assert_file_bytes("gen2.bin", data, "B")
        self.assertEqual(len(list(self.vol.blobs_dir.iterdir())), 1)


class WriteShapeTests(VolumeTestCase):
    def test_overwrite_does_not_touch_other_batches_bytes(self):
        self.vol.freeze_batch("READER", 30 * NS_PER_DAY)
        self.vol.freeze_batch("WRITER", 30 * NS_PER_DAY)
        original = b"version-1"
        self.vol.put("READER", "doc.txt", original)
        self.vol.put("WRITER", "doc.txt", original)
        sha1 = self.vol.put("WRITER", "doc.txt", b"version-2")
        # reader still sees the frozen version
        self.assert_file_bytes("doc.txt", original, "READER")
        self.assert_file_bytes("doc.txt", b"version-2", "WRITER")
        self.assertNotEqual(sha1, hashlib.sha256(original).hexdigest())
        self.assertEqual(self.vol.physical_usage_bytes(),
                         len(original) + len(b"version-2"))

    def test_rename_moves_only_that_batches_binding(self):
        self.vol.freeze_batch("A", 30 * NS_PER_DAY)
        self.vol.freeze_batch("B", 30 * NS_PER_DAY)
        data = b"rename-me"
        sha = self.vol.put("A", "old/name.bin", data)
        self.vol.put("B", "old/name.bin", data)
        self.vol.rename("A", "old/name.bin", "new/name.bin")
        self.assertEqual(self.vol.read("new/name.bin", "A"), data)
        with self.assertRaises(VolumeError):
            self.vol.read("old/name.bin", "A")
        # B's binding at the old name is untouched
        self.assertEqual(self.vol.read("old/name.bin", "B"), data)
        self.assertEqual(sha, hashlib.sha256(data).hexdigest())
        self.assertEqual(self.vol.physical_usage_bytes(), len(data))

    def test_deferred_retention_outlives_batch_expiry(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY)
        data = b"deferred"
        self.vol.put("A", "f.bin", data, defer_until_ns=T0 + 10 * NS_PER_DAY)
        h = next(h for h in self.vol.state.holdings if h.path == "f.bin")
        self.assertEqual(h.defer_until_ns, T0 + 10 * NS_PER_DAY)

        self.clock.advance_days(2)  # batch expired, defer still active
        out = self.vol.reclaim_due()
        self.assertEqual(out["released"], [])
        self.assert_file_bytes("f.bin", data, "A")

        self.clock.advance_days(9)  # now past deferred expiry
        out = self.vol.reclaim_due()
        self.assertEqual(len(out["released"]), 1)

    def test_defer_can_only_target_existing_holding(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY)
        with self.assertRaises(VolumeError):
            self.vol.defer("A", "missing", T0 + NS_PER_DAY)


class PlanAndBudgetTests(VolumeTestCase):
    def test_release_plan_is_ordered_by_expiry(self):
        self.vol.freeze_batch("EARLY", 2 * NS_PER_DAY, frozen_at_ns=T0)
        early_sha = self.vol.put("EARLY", "e.bin", b"early" * 30)
        self.clock.advance_days(4)
        self.vol.freeze_batch("LATE", 15 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        late_sha = self.vol.put("LATE", "l.bin", b"late" * 30)

        plan = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        times = [ev.at_ns for ev in plan.events]
        self.assertEqual(times, sorted(times))
        # EARLY already expired at plan time (now = T0+4d), so it is
        # attributed to "now"; LATE becomes free at T0+19d.
        self.assertEqual(times[0], self.clock.t)
        self.assertEqual(times[1], T0 + 19 * NS_PER_DAY)
        self.assertEqual(plan.events[0].blobs, (early_sha,))
        self.assertEqual(plan.events[0].freed_bytes, 150)
        self.assertEqual(plan.events[1].cumulative_freed_bytes, 270)

    def test_shared_blob_grouped_at_last_expiry_not_earliest(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY, frozen_at_ns=T0)
        data = b"x" * 100
        self.vol.put("A", "a", data)
        self.clock.advance_days(1)
        self.vol.freeze_batch("B", 9 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        self.vol.put("B", "b", data)
        plan = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        self.assertEqual(plan.events[0].at_ns, T0 + 10 * NS_PER_DAY)
        self.assertEqual(plan.events[0].freed_bytes, 100)

    def test_retention_extension_recomputes_the_plan(self):
        self.vol.freeze_batch("A", 5 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.put("A", "f.bin", b"data" * 100)
        before = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        self.assertEqual(before.events[0].at_ns, T0 + 5 * NS_PER_DAY)

        self.vol.extend_retention("A", 20 * NS_PER_DAY)
        after = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        self.assertEqual(after.events[0].at_ns, T0 + 25 * NS_PER_DAY)

        # A deadline that worked before must now free nothing.
        early = self.vol.release_plan(T0 + 10 * NS_PER_DAY)
        self.assertEqual(early.freed_by_deadline_bytes, 0)
        out = self.vol.reclaim_due(at_ns=T0 + 10 * NS_PER_DAY)
        self.assertEqual(out["released"], [])
        self.assert_file_bytes("f.bin", b"data" * 100, "A")

    def test_budget_reports_shortfall_and_plan(self):
        self.vol.freeze_batch("A", 1 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.freeze_batch("B", 20 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.put("A", "a.bin", b"a" * 100)
        self.vol.put("B", "b.bin", b"b" * 200)
        self.assertEqual(self.vol.physical_usage_bytes(), 300)

        v = self.vol.budget(
            limit_bytes=120,
            deadline_ns=T0 + 2 * NS_PER_DAY,
            required_bytes=100,
        )
        self.assertFalse(v["fits_now"])
        self.assertEqual(v["must_shed_bytes"], 180)
        self.assertEqual(v["freed_by_deadline_bytes"], 100)
        self.assertEqual(v["projected_bytes"], 200)
        self.assertFalse(v["fits_by_deadline"])
        self.assertTrue(v["frees_enough_by_deadline"])

        # Move the deadline past B's expiry: the shared-none scenario frees all.
        v2 = self.vol.budget(limit_bytes=120, deadline_ns=T0 + 30 * NS_PER_DAY)
        self.assertTrue(v2["fits_by_deadline"])
        self.assertEqual(v2["freed_by_deadline_bytes"], 300)


class CrashTests(VolumeTestCase):
    def test_crash_after_reclaim_commit_sweeps_orphans_and_keeps_live_files(self):
        self.vol.freeze_batch("DEAD", 1 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.freeze_batch("LIVE", 60 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.put("DEAD", "dead1.bin", b"dead-one" * 8)
        self.vol.put("DEAD", "dead2.bin", b"dead-two" * 8)
        live_src = self.write_file("live-src.bin", b"live-payload" * 20)
        live_bytes = live_src.read_bytes()
        self.vol.put_file("LIVE", "live.bin", live_src)

        self.clock.advance_days(3)  # DEAD expired, LIVE still retained
        tripper = Tripper("reclaim:committed")
        self._simulate_crash(
            tripper, lambda: self.vol.reclaim_due(self.clock.t)
        )
        report = self.vol.recovery_report
        self.assertTrue(report["discarded_transactions"] == 0)
        self.assertEqual(report["orphans_swept"], 2)

        # the live file is still recoverable, byte-for-byte
        dest = Path(self._tmp.name) / "recovered-live.bin"
        digest = self.vol.extract_to("live.bin", dest, "LIVE")
        self.assertEqual(digest, hashlib.sha256(live_bytes).hexdigest())
        self.assertEqual(dest.read_bytes(), live_bytes)
        self.assertEqual(self.vol.physical_usage_bytes(), len(live_bytes))
        with self.assertRaises(VolumeError):
            self.vol.read("dead1.bin", "DEAD")

    def test_crash_mid_unlink_leaves_only_swept_orphans(self):
        self.vol.freeze_batch("DEAD", 1 * NS_PER_DAY, frozen_at_ns=T0)
        self.vol.freeze_batch("LIVE", 60 * NS_PER_DAY, frozen_at_ns=T0)
        s1 = self.vol.put("DEAD", "d1", b"one" * 40)
        s2 = self.vol.put("DEAD", "d2", b"two" * 40)
        live = b"survive" * 40
        self.vol.put("LIVE", "keep", live)
        self.clock.advance_days(2)

        # crash at the second blob's unlink: first blob file already deleted,
        # journal commit already durable
        needle = "reclaim:before_unlink:" + max(s1, s2)
        self._simulate_crash(
            Tripper(needle), lambda: self.vol.reclaim_due(self.clock.t)
        )
        self.assertGreaterEqual(self.vol.recovery_report["orphans_swept"], 1)
        self.assertEqual(self.vol.read("keep", "LIVE"), live)
        self.assertFalse((self.vol.blob_file(s1)).exists())
        self.assertFalse((self.vol.blob_file(s2)).exists())
        self.assertEqual(self.vol.physical_usage_bytes(), len(live))

    def test_crash_before_reclaim_commit_discards_transaction(self):
        self.vol.freeze_batch("DEAD", 1 * NS_PER_DAY, frozen_at_ns=T0)
        payload = b"rollback" * 40
        self.vol.put("DEAD", "f", payload)
        self.clock.advance_days(2)

        self._simulate_crash(
            Tripper("tx:intent"), lambda: self.vol.reclaim_due(self.clock.t)
        )
        self.assertEqual(self.vol.recovery_report["discarded_transactions"], 1)
        self.assertEqual(self.vol.read("f", "DEAD"), payload)
        self.assertEqual(self.vol.physical_usage_bytes(), len(payload))

        # and the next clean reclaim still works
        out = self.vol.reclaim_due()
        self.assertEqual(out["released"], [hashlib.sha256(payload).hexdigest()])

    def test_crash_during_overwrite_put_keeps_previous_binding(self):
        self.vol.freeze_batch("B", 30 * NS_PER_DAY)
        old = self.write_file("v1.bin", b"old-version" * 30)
        old_bytes = old.read_bytes()
        self.vol.put_file("B", "doc.bin", old)
        new_bytes = b"new-version" * 30

        with self.assertRaises(Crash):
            self.vol._failpoint = Tripper("put:blob_written")
            self.vol.put("B", "doc.bin", new_bytes)
        self.vol = self._open()

        self.assertTrue(self.vol.recovery_report["torn_tail_repaired"] in (True, False))
        self.assertEqual(self.vol.recovery_report["orphans_swept"], 1)
        self.assertEqual(self.vol.read("doc.bin", "B"), old_bytes)
        self.assertEqual(self.vol.physical_usage_bytes(), len(old_bytes))

    def test_torn_journal_tail_is_truncated(self):
        self.vol.freeze_batch("A", 30 * NS_PER_DAY)
        payload = b"stable" * 20
        self.vol.put("A", "f", payload)
        with open(self.vol.journal_path, "ab") as f:
            f.write(b"\x00\x00torn-garbage")  # partial write of a next record
        self.vol = self._open()
        self.assertTrue(self.vol.recovery_report["torn_tail_repaired"])
        self.assertEqual(self.vol.read("f", "A"), payload)

    def test_combined_crash_extend_and_reuse_recovers_files(self):
        """The scenario the brief calls out, end to end, with real files.

        - A old batch holds content X; B is a *new* batch that reuses X.
        - A's retention is extended after its original expiry would have been.
        - A cleanup runs (reclaiming an unrelated expired batch) and the
        process "loses power" after the reclaim commit.
        - On reboot all still-retained files must be byte-identical.
        """
        self.vol.freeze_batch("A", 3 * NS_PER_DAY, frozen_at_ns=T0)
        x_src = self.write_file("x.bin", b"x-content" * 64)
        x_bytes = x_src.read_bytes()
        x_sha = self.vol.put_file("A", "archive/x.bin", x_src)

        self.vol.freeze_batch("TMP", 1 * NS_PER_DAY, frozen_at_ns=T0)
        tmp_payload = b"scratch" * 100
        self.vol.put("TMP", "scratch.bin", tmp_payload)

        self.clock.advance_days(1)
        self.vol.freeze_batch("B", 10 * NS_PER_DAY, frozen_at_ns=self.clock.t)
        b_sha = self.vol.put_file("B", "restore/x.bin", x_src)
        self.assertEqual(x_sha, b_sha)  # new batch reused the old block

        # without the extension A expires at T0+3d; extend it by 4d -> T0+7d
        self.vol.extend_retention("A", 4 * NS_PER_DAY)
        self.assertEqual(self.vol.get_batch("A").expires_at_ns, T0 + 7 * NS_PER_DAY)
        before = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        self.assertEqual(before.release_at(x_sha), T0 + 11 * NS_PER_DAY)
        # the scratch blob (TMP, expired at T0+1d) is the only early release
        self.assertEqual(before.events[0].blobs,
                         (hashlib.sha256(tmp_payload).hexdigest(),))

        self.clock.advance_days(2)  # T0+3d: A's *original* expiry would hit
        tripper = Tripper("reclaim:committed")
        self._simulate_crash(
            tripper, lambda: self.vol.reclaim_due(self.clock.t)
        )
        self.assertEqual(self.vol.recovery_report["orphans_swept"], 1)

        dest_a = Path(self._tmp.name) / "restored-a.bin"
        dest_b = Path(self._tmp.name) / "restored-b.bin"
        da = self.vol.extract_to("archive/x.bin", dest_a, "A")
        db = self.vol.extract_to("restore/x.bin", dest_b, "B")
        self.assertEqual(da, hashlib.sha256(x_bytes).hexdigest())
        self.assertEqual(db, da)
        self.assertEqual(dest_a.read_bytes(), x_bytes)
        self.assertEqual(dest_b.read_bytes(), x_bytes)
        self.assertEqual(self.vol.physical_usage_bytes(), len(x_bytes))
        self.assertFalse(
            self.vol.blob_file(hashlib.sha256(tmp_payload).hexdigest()).exists()
        )

        # extension still in force after recovery
        plan_after = self.vol.release_plan(T0 + 30 * NS_PER_DAY)
        self.assertEqual(plan_after.release_at(x_sha), T0 + 11 * NS_PER_DAY)


class RecoveryNormalizationTests(VolumeTestCase):
    def test_reopen_without_crash_is_clean(self):
        self.vol.freeze_batch("A", 5 * NS_PER_DAY)
        self.vol.put("A", "f", b"ok")
        self.vol = self._open()
        self.assertEqual(self.vol.recovery_report["orphans_swept"], 0)
        self.assertFalse(self.vol.recovery_report["normalized"])
        self.assertEqual(self.vol.read("f", "A"), b"ok")

    def test_missing_blob_file_reports_error(self):
        self.vol.freeze_batch("A", 5 * NS_PER_DAY)
        sha = self.vol.put("A", "f", b"gone")
        self.vol.blob_file(sha).unlink()
        with self.assertRaises(MissingBlob):
            self.vol.read("f", "A")


if __name__ == "__main__":
    unittest.main(verbosity=2)
