#!/usr/bin/env python3
"""Manage the RAM (tmpfs) working copy of model weights.

The authoritative snapshot stays on disk (MODEL_ROOT); this tool copies one
locked revision into MODEL_RAM_DIR so engine cold starts read weights from
memory. Copies are staged outside the final revision directory and renamed
into place only after every file matches the source size, so a partially
copied snapshot is never served. Standard library only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MARKER_NAME = "download-complete.json"
COPY_BUFFER_BYTES = 16 * 1024 * 1024


def fail(message: str) -> None:
    print(f"model-ram: {message}", file=sys.stderr)
    raise SystemExit(1)


def snapshot_dir(root: Path, model_id: str, revision: str) -> Path:
    return root / model_id.rsplit("/", 1)[-1] / revision


def scan_tree(root: Path) -> dict[str, int]:
    if not root.is_dir():
        return {}
    return {
        str(path.relative_to(root)): path.stat().st_size
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def read_marker(snapshot: Path) -> dict | None:
    marker = snapshot / MARKER_NAME
    if not marker.is_file():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def source_ready(snapshot: Path, model_id: str, revision: str) -> dict:
    marker = read_marker(snapshot)
    if marker is None:
        fail(
            f"source snapshot has no {MARKER_NAME}: {snapshot}\n"
            "run scripts/download-model.sh first"
        )
    if marker.get("model_id") != model_id or marker.get("revision") != revision:
        fail(f"source marker does not match {model_id}@{revision}: {snapshot}")
    return marker


def copy_matches(source: Path, dest: Path) -> bool:
    if read_marker(dest) is None:
        return False
    source_files = scan_tree(source)
    dest_files = scan_tree(dest)
    return bool(source_files) and source_files == dest_files


def tmpfs_free_bytes(path: Path) -> int | None:
    """Free bytes on the tmpfs mount backing path, or None if not tmpfs."""
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        result = subprocess.run(
            ["findmnt", "-n", "-o", "FSTYPE,AVAIL", "-T", str(target)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    fields = result.stdout.split()
    if result.returncode != 0 or len(fields) != 2 or fields[0] != "tmpfs":
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def copy_file(source: Path, dest: Path) -> None:
    with source.open("rb") as reader, dest.open("wb") as writer:
        while True:
            chunk = reader.read(COPY_BUFFER_BYTES)
            if not chunk:
                break
            writer.write(chunk)
    shutil.copystat(source, dest)


def do_copy(args: argparse.Namespace) -> int:
    source = snapshot_dir(Path(args.model_root), args.model_id, args.revision)
    dest = snapshot_dir(Path(args.ram_root), args.model_id, args.revision)
    source_ready(source, args.model_id, args.revision)
    if copy_matches(source, dest):
        print(f"model-ram: RAM copy already up to date: {dest}")
        return 0

    ram_root = Path(args.ram_root)
    ram_root.mkdir(parents=True, exist_ok=True)
    with (ram_root / ".model-ram.lock").open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if copy_matches(source, dest):
            print(f"model-ram: RAM copy already up to date: {dest}")
            return 0
        return copy_locked(source, dest, args)


def copy_locked(source: Path, dest: Path, args: argparse.Namespace) -> int:
    source_files = scan_tree(source)
    total_bytes = sum(source_files.values())
    free_bytes = tmpfs_free_bytes(Path(args.ram_root))
    if free_bytes is None:
        print(
            f"model-ram: warning: {args.ram_root} is not on tmpfs; "
            "the copy may not stay in RAM",
            file=sys.stderr,
        )
    else:
        existing = sum(scan_tree(dest).values()) if dest.is_dir() else 0
        needed = total_bytes + max(total_bytes // 20, 256 * 1024 * 1024)
        if free_bytes + existing < needed:
            fail(
                f"tmpfs has {free_bytes / 2**30:.1f} GiB free, need about "
                f"{needed / 2**30:.1f} GiB for {args.model_id}@{args.revision[:12]}"
            )

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    started = time.monotonic()
    copied_bytes = 0
    try:
        for index, (relative, size) in enumerate(source_files.items(), start=1):
            staged_file = staging / relative
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            copy_file(source / relative, staged_file)
            copied_bytes += size
            elapsed = max(time.monotonic() - started, 1e-6)
            print(
                f"[{index}/{len(source_files)}] {relative} "
                f"({size / 2**20:.1f} MiB) "
                f"total {copied_bytes / 2**30:.1f}/{total_bytes / 2**30:.1f} GiB "
                f"at {copied_bytes / elapsed / 2**20:.0f} MiB/s",
                flush=True,
            )
        if scan_tree(staging) != source_files:
            fail("staged copy does not match the source file list/sizes")
        if dest.exists():
            superseded = dest.parent / f".{dest.name}.old-{os.getpid()}"
            dest.rename(superseded)
            staging.rename(dest)
            shutil.rmtree(superseded, ignore_errors=True)
        else:
            staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    elapsed = time.monotonic() - started
    print(
        f"model-ram: copied {total_bytes / 2**30:.1f} GiB in {elapsed:.1f}s "
        f"({total_bytes / max(elapsed, 1e-6) / 2**20:.0f} MiB/s) -> {dest}"
    )
    return 0


def resident_bytes(snapshot: Path) -> tuple[int, int]:
    """(total, resident) bytes of the snapshot resident in page cache.

    Uses fincore (util-linux), which does not fault pages in. A hand-rolled
    mmap+mincore probe gives false negatives on this host's 6.8 kernel and
    pins whatever it touches into the probing process's RSS, so it must not
    be used here.
    """
    files = scan_tree(snapshot)
    total = sum(files.values())
    paths = [str(snapshot / relative) for relative, size in files.items() if size]
    resident = 0
    for start in range(0, len(paths), 64):
        result = subprocess.run(
            ["fincore", "-b", "-n", "-o", "RES,PAGES,SIZE,FILE",
             *paths[start:start + 64]],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        for line in result.stdout.splitlines():
            fields = line.split(None, 1)
            if fields and fields[0].isdigit():
                resident += int(fields[0])
    return total, min(resident, total)


def do_status(args: argparse.Namespace) -> int:
    source = snapshot_dir(Path(args.model_root), args.model_id, args.revision)
    dest = snapshot_dir(Path(args.ram_root), args.model_id, args.revision)
    marker = read_marker(dest)
    status: dict[str, object] = {
        "model_id": args.model_id,
        "revision": args.revision,
        "disk_snapshot": str(source),
        "ram_snapshot": str(dest),
        "ram_copy_present": marker is not None,
        "ram_copy_matches_disk": copy_matches(source, dest),
    }
    if marker is not None:
        files = scan_tree(dest)
        status["file_count"] = len(files)
        status["total_bytes"] = sum(files.values())
        try:
            total, resident = resident_bytes(dest)
            status["resident_bytes"] = resident
            status["resident_ratio"] = round(resident / total, 4) if total else None
        except (OSError, subprocess.SubprocessError):
            status["resident_bytes"] = None
            status["resident_ratio"] = None
    free_bytes = tmpfs_free_bytes(Path(args.ram_root))
    if free_bytes is not None:
        status["tmpfs_free_bytes"] = free_bytes
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0


def do_drop(args: argparse.Namespace) -> int:
    dest = snapshot_dir(Path(args.ram_root), args.model_id, args.revision)
    if not dest.exists():
        print(f"model-ram: nothing to drop: {dest}")
        return 0
    ram_root = Path(args.ram_root)
    with (ram_root / ".model-ram.lock").open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if dest.exists():
            shutil.rmtree(dest)
    print(f"model-ram: dropped RAM copy: {dest}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("copy", "copy the disk snapshot into the RAM directory"),
        ("status", "report RAM copy presence and residency as JSON"),
        ("drop", "delete the RAM copy of this revision"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--model-root", required=True)
        command.add_argument("--ram-root", required=True)
        command.add_argument("--model-id", required=True)
        command.add_argument("--revision", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    handlers = {"copy": do_copy, "status": do_status, "drop": do_drop}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
