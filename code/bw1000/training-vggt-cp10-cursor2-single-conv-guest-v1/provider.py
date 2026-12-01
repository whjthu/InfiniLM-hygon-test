"""Bounded provider/mount witness for one real VGGT convolution."""
from hashlib import sha256
import os
from pathlib import Path
import re
import stat


def digest(raw):
    return sha256(raw).hexdigest()


def bounded(path, limit):
    with Path(path).open("rb") as source:
        value = source.read(limit + 1)
    if len(value) > limit:
        raise ValueError("BOUNDED_CONV_PROVIDER_WITNESS")
    return value


def mount_rows(raw):
    def unescape(value):
        return re.sub(r"\\([0-7]{3})", lambda group: chr(int(group[1], 8)), value)

    rows = []
    for line in raw.decode().splitlines():
        left, right = line.split(" - ", 1)
        fields, backing = left.split(), right.split()
        rows.append(dict(id=int(fields[0]), mountpoint=Path(unescape(fields[4])),
                         filesystem=backing[0], options=[item for item in fields[5].split(",") if "=" not in item],
                         root_SHA256=digest(unescape(fields[3]).encode()),
                         source_SHA256=digest(backing[1].encode()),
                         super_flags=[item for item in backing[2].split(",") if "=" not in item],
                         super_options_SHA256=digest(backing[2].encode())))
    return rows


def mount_of(path, rows):
    resolved = path.resolve(strict=True)
    matches = [row for row in rows if resolved.is_relative_to(row["mountpoint"])]
    depth = max(len(row["mountpoint"].parts) for row in matches)
    relevant = [row for row in matches if len(row["mountpoint"].parts) == depth]
    return dict(path_SHA256=digest(str(resolved).encode()),
                statvfs_readonly=bool(os.statvfs(resolved).f_flag & os.ST_RDONLY),
                mount_candidates=[dict({key: value for key, value in row.items() if key != "mountpoint"},
                                       mountpoint_SHA256=digest(str(row["mountpoint"]).encode())) for row in relevant])


def environment_mount(value, rows):
    if value is None:
        return {"configured": False}
    path = Path(value)
    if not path.is_absolute():
        return dict(configured=True, absolute=False, value_SHA256=digest(value.encode()))
    existing = path
    while not existing.exists() and not existing.is_symlink() and existing != existing.parent:
        existing = existing.parent
    return dict(configured=True, absolute=True, exact_path_exists=existing == path, value_SHA256=digest(value.encode()),
                observed_mount=mount_of(existing, rows))


def shared_libraries(raw, rows):
    libraries = {}
    for line in raw.decode().splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6 or not columns[5].startswith("/"):
            continue
        real, removed = columns[5].removesuffix(" (deleted)"), columns[5].endswith(" (deleted)")
        path = Path(real)
        if not re.fullmatch(r"lib(?:MIOpen|amdhip64|hiprtc|torch_hip|torch_cpu|rocblas|hsa-runtime64)(?:\.so.*)", path.name):
            continue
        major, minor = (int(item, 16) for item in columns[3].split(":"))
        inode = int(columns[4])
        key = (real, major, minor, inode)
        if key in libraries:
            continue
        item = dict(name=path.name, path_SHA256=digest(real.encode()), mapped_device=[major, minor],
                    mapped_inode=inode, marked_deleted=removed, same_mapped_file=False)
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW), "rb") as handle:
                value = os.fstat(handle.fileno())
                item["same_mapped_file"] = (stat.S_ISREG(value.st_mode) and inode == value.st_ino
                    and (major, minor) == (os.major(value.st_dev), os.minor(value.st_dev)))
                item["bytes"] = value.st_size
                item["mount"] = mount_of(path, rows)
        except OSError as exc:
            item["observation_errno"] = exc.errno
        libraries[key] = item
        if len(libraries) > 24:
            raise ValueError("BOUNDED_CONV_LIBRARY_IDENTITIES")
    return sorted(libraries.values(), key=lambda item: (item["name"], item["path_SHA256"]))


def capture():
    maps = bounded("/proc/self/maps", 4 << 20)
    raw_mount = bounded("/proc/self/mountinfo", 2 << 20)
    rows = mount_rows(raw_mount)
    home = os.environ.get("HOME")
    selected = {key: os.environ.get(key) for key in (
        "HOME", "TMPDIR", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "MIOPEN_CACHE_DIR")}
    selected["HOME_dot_config_miopen"] = str(Path(home) / ".config/miopen") if home else None
    selected["HOME_miopen_lockfiles"] = str(Path(home) / ".config/miopen/miopen-lockfiles") if home else None
    selected["HOME_dot_cache_miopen"] = str(Path(home) / ".cache/miopen") if home else None
    selected["system_miopen_db"] = "/opt/dtk/share/miopen/db"
    return dict(maps_SHA256=digest(maps), mountinfo_SHA256=digest(raw_mount),
                libraries=shared_libraries(maps, rows),
                locations={key: environment_mount(value, rows) for key, value in selected.items()})
