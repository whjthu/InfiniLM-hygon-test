"""Verify frozen TUM RGB-D archives and plan timestamp-aligned pairs without extracting images."""

from argparse import ArgumentParser
from bisect import bisect_left
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import struct
import tarfile

from plan_vggt_tum_public_dev_trajectories import parse_trajectory


LIMIT = 0.020
PAIR_GAP = (0.100, 0.500)
WINDOWS = 12


class HashingArchive:
    def __init__(self, stream):
        self.stream = stream
        self.hash = sha256()
        self.bytes = 0

    def read(self, count):
        raw = self.stream.read(count)
        self.hash.update(raw)
        self.bytes += len(raw)
        return raw


def index(raw, kind, members):
    values = []
    for line in raw.decode("utf-8").splitlines():
        tokens = line.partition("#")[0].split()
        if not tokens:
            continue
        if len(tokens) != 2 or not re.fullmatch(rf"{kind}/[0-9]+\.[0-9]+\.png", tokens[1]):
            raise ValueError(f"Invalid {kind} index row")
        stamp, path = Decimal(tokens[0]), tokens[1]
        if (path not in members or stamp != Decimal(PurePosixPath(path).stem) or stamp <= 0
                or (values and stamp <= values[-1][0])):
            raise ValueError(f"Invalid or repeated {kind} timestamp")
        values.append((stamp, path))
    if len(values) < 2:
        raise ValueError(f"Incomplete {kind} index")
    return [(float(stamp), path) for stamp, path in values]


def read_archive(path, entry):
    root = "rgbd_dataset_" + entry["sequence"]
    texts = {}
    members = set()
    headers = {}
    with path.open("rb") as stream:
        wrapped = HashingArchive(stream)
        with tarfile.open(fileobj=wrapped, mode="r|gz", bufsize=1 << 20) as archive:
            for member in archive:
                rel = PurePosixPath(member.name)
                if not rel.parts or rel.parts[0] != root or ".." in rel.parts:
                    raise ValueError("Unexpected archive recording or member path")
                if not member.isfile():
                    continue
                name = PurePosixPath(*rel.parts[1:]).as_posix()
                if name in members:
                    raise ValueError("Duplicate regular member")
                members.add(name)
                if name in {"rgb.txt", "depth.txt", "groundtruth.txt"}:
                    if not 0 < member.size <= 16 << 20:
                        raise ValueError("TUM index size is invalid")
                    texts[name] = archive.extractfile(member).read()
                elif rel.parent.name in {"rgb", "depth"} and rel.suffix == ".png" and rel.parent.name not in headers:
                    with archive.extractfile(member) as frame:
                        picture = frame.read(29)
                    if len(picture) != 29 or picture[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
                        raise ValueError("Invalid TUM media header")
                    w, h, bits, color = struct.unpack(">IIBB", picture[16:26])
                    expected = (8, 2) if rel.parent.name == "rgb" else (16, 0)
                    if (w, h) != (640, 480) or (bits, color) != expected:
                        raise ValueError("Expected RGB or metric-depth PNG layout")
                    headers[rel.parent.name] = [w, h, bits, color]
        while wrapped.read(1 << 20):
            pass
    if (wrapped.bytes != entry["bytes"] or wrapped.hash.hexdigest() != entry["sha256"]
            or set(texts) != {"rgb.txt", "depth.txt", "groundtruth.txt"}
            or set(headers) != {"rgb", "depth"}):
        raise ValueError("Compressed archive identity or required streams differ")
    return texts, members, headers


def nearest(rows, times, query):
    at = bisect_left(times, query)
    choices = range(max(at - 1, 0), min(at + 1, len(rows)))
    return rows[min(choices, key=lambda k: abs(times[k] - query))]


def aligned_windows(rgb, depth, poses, windows=WINDOWS):
    if type(windows) is not int or not 1 <= windows <= 96:
        raise ValueError("Expected an integer between 1 and 96 time windows")
    depth_times, pose_times = [r[0] for r in depth], [r[0] for r in poses]
    start_time = max(depth_times[0], pose_times[0])
    end_time = min(depth_times[-1], pose_times[-1])
    aligned = []
    for rgb_time, file in rgb:
        if not start_time <= rgb_time <= end_time:
            continue
        depth_row = nearest(depth, depth_times, rgb_time)
        pose_row = nearest(poses, pose_times, rgb_time)
        depth_error = abs(depth_row[0] - rgb_time)
        pose_error = abs(pose_row[0] - rgb_time)
        if max(depth_error, pose_error) <= LIMIT:
            aligned.append((rgb_time, file, depth_row[1], pose_row, depth_error, pose_error))
    if not aligned:
        return [], 0
    width = (aligned[-1][0] - aligned[0][0]) / windows
    pairs = []
    used_depth = set()
    for win in range(windows):
        start = aligned[0][0] + win * width
        block = [x for x in aligned if start <= x[0] < start + width]
        for offset, left in enumerate(block):
            if left[2] in used_depth:
                continue
            for right in block[offset + 1:]:
                gap = right[0] - left[0]
                if gap > PAIR_GAP[1]:
                    break
                translation = math.dist(left[3][1:4], right[3][1:4])
                if gap >= PAIR_GAP[0] and left[2] != right[2] and right[2] not in used_depth and translation >= 0.005:
                    pairs.append((left, right))
                    used_depth.update((left[2], right[2]))
                    break
            if left[2] in used_depth:
                break
    return pairs, len(aligned)


def verify(project, entry):
    path = project / entry["file"]
    if path.is_symlink() or path.stat().st_size != entry["bytes"]:
        raise ValueError("Archive size or location differs")
    texts, members, headers = read_archive(path, entry)
    rgb, depth = (index(texts[f"{kind}.txt"], kind, members) for kind in ("rgb", "depth"))
    poses, pose_counters = parse_trajectory(texts["groundtruth.txt"])
    pairs, valid = aligned_windows(rgb, depth, poses, entry.get("windows", WINDOWS))
    if not pairs:
        raise ValueError("No qualified timestamp-aligned pair")
    return dict(sequence=entry["sequence"], compressed_bytes=entry["bytes"], archive_sha256=entry["sha256"],
                streams={"rgb": len(rgb), "depth": len(depth), "pose": len(poses)},
                index_sha256={key: sha256(value).hexdigest() for key, value in texts.items()},
                media_headers=headers, pose_counters=pose_counters, aligned_frames=valid,
                accepted_pairs=len(pairs), pairs=pairs,
                max_candidate_time_error_seconds=max(max(frame[4:]) for pair in pairs for frame in pair),
                calibration=f"freiburg{entry['sequence'][8]}", depth_units_per_metre=5000, model_steps=0)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("project", "claim", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    claim = json.loads(args.claim.read_bytes())
    rank = int(os.environ["SLURM_PROCID"])
    candidates = [e for e in claim["assets"] if e["role"] == "new"]
    if (os.environ["SLURM_JOB_ID"] != claim["parent"] or int(os.environ["SLURM_NTASKS"]) != len(candidates)
            or not os.environ["SLURM_STEP_ID"].isdecimal() or not 0 <= rank < len(candidates)
            or candidates[rank]["sequence"] in claim["existing_sequences"]):
        raise ValueError("Unexpected Slurm or recording scope")
    report = verify(args.project, candidates[rank])
    report["slurm"] = claim["parent"] + "." + os.environ["SLURM_STEP_ID"]
    with (args.output / f"rank-{rank:02d}.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}), flush=True)


if __name__ == "__main__":
    main()
