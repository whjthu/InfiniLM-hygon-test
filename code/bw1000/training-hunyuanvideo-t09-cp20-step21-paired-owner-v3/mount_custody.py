"""Bind the login host's weight file to the verified NFS export."""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_pair(host, compute):
    fields = ("stable_fields", "filesystem_type", "filesystem_id", "source_SHA256", "mount_root_SHA256")
    require(host["st_dev"] == 54 and compute["st_dev"] == 49
            and host["filesystem_type"] == "nfs"
            and all(host[key] == compute[key] for key in fields)
            and host["weight_body_bytes_read"] == compute["weight_body_bytes_read"] == 0,
            "EXACT_OBSERVED_T09_NFS_CUSTODY")


def projection(path):
    path = Path(path)
    require(path.is_absolute() and path.resolve(strict=True) == path and not path.is_symlink(),
            "CANONICAL_T09_NFS_WEIGHT")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        first = os.fstat(fd)
        fs = os.fstatvfs(fd)
        ids = [line.split()[1] for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
               if line.startswith("mnt_id:")]
        require(len(ids) == 1 and ids[0].isdigit(), "EXACT_WEIGHT_FD_MOUNT_ID")
        with Path("/proc/self/mountinfo").open(encoding="utf-8") as stream:
            rows = [line for line in stream if line.split(" ", 1)[0] == ids[0]]
        require(len(rows) == 1, "EXACT_WEIGHT_MOUNT_ROW")
        head, tail = rows[0].split(" - ", 1)
        cols, fields = head.split(), tail.split()
        stable = lambda s: [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        last = os.fstat(fd)
        current = path.lstat()
        require(stat.S_ISREG(first.st_mode) and first.st_dev == last.st_dev == current.st_dev
                and stable(first) == stable(last) == stable(current)
                and cols[2] == f"{os.major(first.st_dev)}:{os.minor(first.st_dev)}",
                "EXACT_STABLE_WEIGHT_FD")
        return dict(st_dev=first.st_dev, stable_fields=stable(first), filesystem_type=fields[0],
                    filesystem_id=fs.f_fsid, source_SHA256=sha256(fields[1].encode()).hexdigest(),
                    mount_root_SHA256=sha256(cols[3].encode()).hexdigest(),
                    mount_readonly="ro" in cols[5].split(","), weight_body_bytes_read=0)
    finally:
        os.close(fd)


def verify_current_host(weight):
    binding = json.loads(Path(__file__).with_name("NFS_CUSTODY.json").read_bytes())
    actual = projection(weight)
    verify_pair(actual, binding["compute"])
    require(actual == binding["host"], "LIVE_T09_HOST_NFS_MOUNT_CHANGED")
