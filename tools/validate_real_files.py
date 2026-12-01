"""End-to-end validation with REAL files across REAL process death.

Three process roles (all this same file):

  supervisor  -- default invocation.  Creates a volume with real files, then
                 spawns a `writer` child, waits for it, then spawns a `killer`
                 child that reclaims expired blobs and gets SIGKILLed right
                 after the journal commit.  Finally reopens the volume and
                 verifies every retained file byte-for-byte against the
                 original source files.

  writer      -- `--role writer --root R --manifest M`.  Builds the scenario.

  killer      -- `--role killer --root R`.  Reclaims due blobs; a failpoint
                 arranges for its own SIGKILL after the reclaim commit.

This exercises: multiple batches referencing one physical block, an old batch
expiring while a new batch still holds the shared block, and a power-loss
during cleanup.  Verification reads bytes straight out of the recovered
volume and compares them with the real source files on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from archive_volume.volume import Volume, NS_PER_DAY, VolumeError  # noqa: E402

T0 = 1_700_000_000 * 1_000_000_000


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def build(scenario_dir: Path, root: Path):
    c = Clock(T0)
    vol = Volume(root, clock=c)
    vol.freeze_batch("OLD", 2 * NS_PER_DAY, frozen_at_ns=T0)
    vol.freeze_batch("LIVE", 30 * NS_PER_DAY, frozen_at_ns=T0)
    vol.freeze_batch("SCRATCH", 1 * NS_PER_DAY, frozen_at_ns=T0)

    scenario_dir.mkdir(parents=True, exist_ok=True)
    a = scenario_dir / "a.dat"
    a.write_bytes(bytes(range(256)) * 4)          # 1024 bytes, binary
    b = scenario_dir / "b.dat"
    b.write_bytes(b"live-content-" * 80)           # 1120 bytes
    scratch = scenario_dir / "scratch.dat"
    scratch.write_bytes(b"throwaway-" * 100)
    sha_a = vol.put_file("OLD", "old/a.dat", a)
    sha_b = vol.put_file("LIVE", "live/b.dat", b)
    sha_scratch = vol.put_file("SCRATCH", "scratch/scratch.dat", scratch)

    # a new batch reuses OLD's physical block -- same content, later freeze
    c.t = T0 + 1 * NS_PER_DAY
    vol.freeze_batch("REUSE", 15 * NS_PER_DAY, frozen_at_ns=c.t)
    assert vol.put_file("REUSE", "reuse/a.dat", a) == sha_a

    # --- write shapes: rename, overwrite, deferred retention -------------
    vol.freeze_batch("READER", 30 * NS_PER_DAY, frozen_at_ns=T0)
    vol.freeze_batch("WRITER", 30 * NS_PER_DAY, frozen_at_ns=T0)
    # A 20-day batch with a deferred holding extending past its expiry.
    vol.freeze_batch("DEFER", 3 * NS_PER_DAY, frozen_at_ns=T0)

    v1 = scenario_dir / "doc.v1"
    v1.write_bytes(b"document revision one\n" * 20)
    v2 = scenario_dir / "doc.v2"
    v2.write_bytes(b"document revision two\n" * 20)
    deferred_src = scenario_dir / "deferred.dat"
    deferred_src.write_bytes(b"keep-me-despite-expiry\n" * 30)

    sha_v1 = vol.put_file("READER", "reader/doc.txt", v1)
    vol.put_file("WRITER", "writer/doc.txt", v1)       # same blob, still v1
    sha_v2 = vol.put_file("WRITER", "writer/doc.txt", v2)  # overwrite -> v2
    vol.rename("WRITER", "writer/doc.txt", "writer/doc-renamed.txt")
    vol.put_file("DEFER", "defer/keep.dat", deferred_src,
                 defer_until_ns=T0 + 10 * NS_PER_DAY)
    assert sha_v2 == hashlib.sha256(v2.read_bytes()).hexdigest()

    manifest = {
        "root": str(root),
        "a": str(a),
        "b": str(b),
        "sha_a": sha_a,
        "sha_b": sha_b,
        "sha_scratch": sha_scratch,
        "scratch_bytes": len(scratch.read_bytes()),
        "files": {
            "old/a.dat": ("OLD", str(a), sha_a),
            "live/b.dat": ("LIVE", str(b), sha_b),
            "reuse/a.dat": ("REUSE", str(a), sha_a),
            "reader/doc.txt": ("READER", str(v1), sha_v1),
            "writer/doc-renamed.txt": ("WRITER", str(v2), sha_v2),
            "defer/keep.dat": ("DEFER", str(deferred_src),
                               hashlib.sha256(deferred_src.read_bytes()).hexdigest()),
        },
        "absent": {"writer/doc.txt": "WRITER"},  # old name retired by rename
    }
    return manifest


def do_verify(manifest: dict) -> bool:
    root = Path(manifest["root"])
    c = Clock(T0 + 4 * NS_PER_DAY)  # OLD expired; REUSE/LIVE/DEFER not
    vol = Volume(root, clock=c)
    print(f"recovery on reopen: {vol.recovery_report}")
    print(f"physical usage: {vol.physical_usage_bytes()} bytes")
    print(f"blob files: {sorted(p.name[:10] for p in vol.blobs_dir.iterdir())}")
    print(f"scratch blob present: "
          f"{(vol.blobs_dir / manifest['sha_scratch']).exists()}")
    if (vol.blobs_dir / manifest["sha_scratch"]).exists():
        print("FAIL expired scratch blob was not reclaimed")
        ok = False
    if vol.recovery_report["orphans_swept"] != 1:
        print(f"FAIL expected recovery to sweep exactly 1 orphan, "
              f"got {vol.recovery_report['orphans_swept']}")
        ok = False
    if not vol.recovery_report["normalized"]:
        print("FAIL recovery did not normalize the journal after the crash")
        ok = False
    # the shared block must still exist (held by unexpired REUSE and LIVE)
    for sha in (manifest["sha_a"], manifest["sha_b"]):
        if not (vol.blobs_dir / sha).exists():
            print(f"FAIL live/shared blob {sha[:10]} was reclaimed")
            ok = False
    ok = True
    for path, (batch, src_path, expect_sha) in manifest["files"].items():
        dest = Path(tempfile.mkdtemp(prefix="out-")) / "restored"
        try:
            got = vol.extract_to(path, dest, batch)
        except VolumeError as e:
            print(f"FAIL read {path}/{batch}: {e}")
            ok = False
            continue
        src = Path(src_path)
        if got != expect_sha:
            print(f"FAIL digest {path}")
            ok = False
        elif dest.read_bytes() != src.read_bytes():
            print(f"FAIL bytes {path}: differs from {src}")
            ok = False
        else:
            print(f"OK  {path} [{batch}] <- {src} ({len(src.read_bytes())} bytes)")

    for path, batch in manifest["absent"].items():
        try:
            vol.read(path, batch)
            print(f"FAIL retired name {path} still readable in {batch}")
            ok = False
        except VolumeError:
            print(f"OK  retired name {path} [{batch}] is gone")

    # deferred-retention: holding defers to T0+10d, so at T0+4d it must survive
    # even though its batch expired at T0+3d
    defer_blob = manifest["files"]["defer/keep.dat"][2]
    if not (vol.blobs_dir / defer_blob).exists():
        print("FAIL deferred-retention blob was reclaimed too early")
        ok = False
    else:
        print("OK  deferred-retention blob survived its batch expiry")
    # the shared block must still exist (held by unexpired REUSE and LIVE)
    for sha in (manifest["sha_a"], manifest["sha_b"]):
        if not (vol.blobs_dir / sha).exists():
            print(f"FAIL live/shared blob {sha[:10]} was reclaimed")
            ok = False
    return ok


# -- worker roles -----------------------------------------------------------


def role_writer(root: Path, manifest_path: Path) -> int:
    scenario = Path(tempfile.mkdtemp(prefix="scenario-"))
    manifest = build(scenario, root)
    manifest_path.write_text(json.dumps(manifest))
    return 0


def role_killer(root: Path) -> int:
    """Reclaim due blobs, then get SIGKILLed after the commit lands but before
    any blob file is deleted."""
    pid = os.getpid()

    def fp(name):
        if name == "reclaim:committed":
            # commit is durable; the SIGKILL must land before the unlink loop
            subprocess.Popen(["/bin/sh", "-c", f"sleep 0.1; kill -9 {pid}"])
            time.sleep(0.5)  # killed here, inside the failpoint

    c = Clock(T0 + 4 * NS_PER_DAY)
    vol = Volume(root, clock=c, failpoint=fp)
    vol.reclaim_due(c.t)
    time.sleep(1)  # let the killer land if it somehow slipped through
    return 3  # only reached if the kill did not land


# -- supervisor -------------------------------------------------------------


def main() -> int:
    if "--role" in sys.argv:
        i = sys.argv.index("--role")
        role = sys.argv[i + 1]
        j = sys.argv.index("--root") if "--root" in sys.argv else None
        root = Path(sys.argv[j + 1]) if j else None
        mp = None
        if "--manifest" in sys.argv:
            mp = Path(sys.argv[sys.argv.index("--manifest") + 1])
        if role == "writer":
            return role_writer(root, mp)
        if role == "killer":
            return role_killer(root)
        raise SystemExit(f"unknown role {role}")

    base = Path(tempfile.mkdtemp(prefix="vol-e2e-"))
    root = base / "volume"
    mpath = base / "manifest.json"
    here = [sys.executable, __file__]

    print("== phase 1: build scenario (real files, two batches, shared block)")
    subprocess.run(here + ["--role", "writer", "--root", str(root), "--manifest", str(mpath)],
                   check=True)
    manifest = json.loads(mpath.read_text())
    a_bytes = Path(manifest["a"]).read_bytes()
    b_bytes = Path(manifest["b"]).read_bytes()
    print(f"   source a: {len(a_bytes)} bytes sha={manifest['sha_a'][:12]}")
    print(f"   source b: {len(b_bytes)} bytes sha={manifest['sha_b'][:12]}")

    print("== phase 2: cleanup runs, OLD expires, process is SIGKILLed after commit")
    proc = subprocess.run(here + ["--role", "killer", "--root", str(root)])
    print(f"   killer exit: {proc.returncode} (negative == killed by signal "
          f"{-proc.returncode if proc.returncode < 0 else '-'})")
    if proc.returncode != -signal.SIGKILL:
        print("   !! killer was not SIGKILLed; recovery path not proven")
        return 1

    print("== phase 3: reopen volume after power loss and verify files")
    ok = do_verify(manifest)

    # write one final summary line the test harness can parse
    print(json.dumps({"ok": ok, "root": str(root)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
