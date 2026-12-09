"""Verify contention and recovery from SIGKILL across two Slurm nodes."""

import errno
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

from experiments.ekstraklasa_3d.campaign_recovery import claim, exists, owner_identity, retry_io, write_packet
from experiments.ekstraklasa_3d.common import read_npz, write_json


def hold(directory):
    with claim(directory / "result.npz") as computes:
        assert computes
        write_json(directory / "owner.json", owner_identity())
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if exists(directory / "contended"):
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(.25)
        raise TimeoutError("The second node did not report contention")


def challenge(directory):
    import json

    identity = owner_identity()
    owner = json.loads((directory / "owner.json").read_text())
    assert owner["node"] != identity["node"]
    path = directory / "result.npz"
    try:
        with claim(path, timeout_s=6) as computes:
            raise AssertionError(f"Acquired the lease from an active owner: {computes}")
    except TimeoutError:
        (directory / "contended").touch()
    failures = 0
    with claim(path, timeout_s=100) as computes:
        assert computes
        observed = np.array([2026, 12, 3])

        def sometimes_unavailable():
            nonlocal failures
            if failures < 2:
                failures += 1
                raise OSError(errno.ESTALE, "simulated temporary storage unavailability")
            write_packet(path, result=observed)

        retry_io(sometimes_unavailable)
    with claim(path) as computes:
        assert not computes
        write_packet(path, result=np.array([-1]))
    np.testing.assert_array_equal(read_npz(path)["result"], observed)
    assert exists(directory / ".result.lease.0000") and exists(directory / ".result.lease.0001")
    assert not exists(directory / ".result.lease.0000.released")
    write_json(directory / "result.json", {
        "passed": True, "owner": owner, "successor": identity, "active_owner_protected": True,
        "recovered_sigkill": True, "completed_packet_reused": True, "transient_failures_simulated": failures,
    })


if __name__ == "__main__":
    {"hold": hold, "challenge": challenge}[sys.argv[1]](Path(sys.argv[2]))
