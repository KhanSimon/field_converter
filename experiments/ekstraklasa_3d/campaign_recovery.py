"""Publish immutable results with recoverable cross-node leases on BeeGFS."""

import errno
import json
import os
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .common import write_atomic

TRANSIENT_IO = {
    errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ENOTCONN, errno.ECONNRESET,
    errno.EHOSTDOWN, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ENETUNREACH,
    errno.EROFS, errno.EAGAIN, errno.ENOSPC, errno.EDQUOT, errno.EBUSY,
}
TERMINAL = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}


def retry_io(operation, *args, timeout_s=120, **kwargs):
    deadline = time.monotonic() + timeout_s
    delay = .25
    while True:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            remaining = deadline - time.monotonic()
            if error.errno not in TRANSIENT_IO or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(2 * delay, 10)


def exists(path):
    try:
        retry_io(path.stat)
        return True
    except FileNotFoundError:
        return False


def process_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[19] if fields[0] != "Z" else None


def owner_identity():
    return {
        "job": os.environ.get("SLURM_JOB_ID"),
        "restart": int(os.environ.get("SLURM_RESTART_COUNT", "0")),
        "node": socket.gethostname(), "pid": os.getpid(),
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "start": process_start(os.getpid()),
    }


def slurm_state(*args):
    try:
        return subprocess.run(args, text=True, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def retired(owner, current):
    if owner["node"] == current["node"]:
        return owner["boot"] != current["boot"] or process_start(owner["pid"]) != owner["start"]
    job = owner["job"]
    if not job or not str(job).isdigit():
        return False
    if job == current["job"] and current["restart"] > owner["restart"]:
        return True
    status = slurm_state("scontrol", "show", "job", "-o", str(job))
    if status is None:
        return False
    if status.returncode == 0:
        fields = dict(part.split("=", 1) for part in status.stdout.split() if "=" in part)
        state = fields.get("JobState", "").rstrip("+")
        return int(fields.get("Restarts", 0)) > owner["restart"] or state in TERMINAL
    if "invalid job id" not in status.stderr.lower():
        return False
    accounting = slurm_state("sacct", "-nX", "-P", "-j", str(job), "--format=JobID,JobIDRaw,State")
    if accounting is None or accounting.returncode:
        return False
    records = [line.split("|") for line in accounting.stdout.splitlines()]
    states = [state.split()[0].rstrip("+") for label, raw, state in records if str(job) in (label, raw) and state]
    return bool(states) and all(state in TERMINAL for state in states)


def link_once(source, target):
    try:
        retry_io(os.link, source, target)
        return True
    except FileExistsError:
        # A storage error can be returned after the link has been installed.
        return os.path.samestat(retry_io(source.stat), retry_io(target.stat))


@contextmanager
def claim(path, timeout_s=180, *, acquire_at=None):
    """Wait for a live owner or acquire the next immutable lease generation."""
    path = Path(path)
    if exists(path):
        yield False
        return
    key = Path(acquire_at) if acquire_at is not None else path
    retry_io(key.parent.mkdir, parents=True, exist_ok=True)
    identity = owner_identity()
    fd, name = retry_io(tempfile.mkstemp, prefix=f".{key.stem}.owner.", dir=key.parent)
    candidate = Path(name)
    generation = 0
    deadline = time.monotonic() + timeout_s
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(identity, stream)
            stream.flush()
            retry_io(os.fsync, stream.fileno())
        while True:
            if exists(path):
                yield False
                return
            lease = key.with_name(f".{key.stem}.lease.{generation:04d}")
            released = lease.with_name(f"{lease.name}.released")
            if link_once(candidate, lease):
                retry_io(candidate.unlink, missing_ok=True)
                try:
                    yield not exists(path)
                finally:
                    if not exists(path):
                        link_once(lease, released)
                return
            owner = json.loads(retry_io(lease.read_text))
            if exists(released) or retired(owner, identity):
                generation += 1
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{path}: generation {generation} still held by {owner}")
            time.sleep(min(2, remaining))
    finally:
        retry_io(candidate.unlink, missing_ok=True)


def write_packet(path, **arrays):
    """Sync the compressed packet, then publish it without replacing a result."""
    def store(temporary):
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())

    def publish():
        if exists(path):
            return
        try:
            write_atomic(path, store, replace=False)
        except FileExistsError:
            pass

    retry_io(publish)
