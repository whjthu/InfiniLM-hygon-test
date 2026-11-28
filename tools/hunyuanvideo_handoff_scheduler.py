"""Bounded, fail-closed Slurm reads for the single-node HunyuanVideo handoff."""

from hashlib import sha256
import subprocess
import time


class SchedulerReadUnavailable(RuntimeError):
    pass


def read_lines(argv, *, witness=None, run=subprocess.run, sleep=time.sleep):
    """Retry transient reads while keeping partial or warning-bearing views unusable."""
    for attempt in range(1, 4):
        failure = None
        try:
            result = run(argv, capture_output=True, timeout=3)
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or b""
            stderr = error.stderr or b""
            code = None
            failure = "timeout"
        else:
            stdout, stderr, code = result.stdout, result.stderr, result.returncode
            if code:
                failure = "returncode"
            elif len(stdout) >= 2 << 20:
                failure = "stdout_limit"
            elif stderr:
                failure = "stderr"
        if witness is not None:
            witness({"command": argv[0], "attempt": attempt, "returncode": code,
                     "failure": failure, "stdout_bytes": len(stdout), "stderr_bytes": len(stderr),
                     "stderr_SHA256": sha256(stderr).hexdigest()})
        if failure is None:
            return stdout.decode("utf-8").splitlines()
        if attempt < 3:
            sleep(attempt * 0.3)
    raise SchedulerReadUnavailable(f"{argv[0]} did not yield a clean result")
