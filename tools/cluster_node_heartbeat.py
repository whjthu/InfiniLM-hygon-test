"""Publish and consume one bounded, read-only DCU heartbeat per Slurm node."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import tempfile
from time import monotonic, sleep


ROOT = ".workbench-heartbeats-v1"
NODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,62}")
PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def sample(pci_root):
    cards = []
    for item in sorted(pci_root.iterdir()):
        if not PCI.fullmatch(item.name):
            continue
        counter = item / "gpu_busy_percent"
        if not counter.is_file():
            continue
        try:
            value = int(counter.read_text(encoding="ascii"))
        except (OSError, ValueError):
            value = None
        cards.append([item.name, value if value is not None and 0 <= value <= 100 else None])
    return cards


def write_snapshot(file, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=file.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, file)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def heartbeat(shared, parent, node, step, *, interval, once, pci_root=Path("/sys/bus/pci/devices")):
    if not parent.isdecimal() or not NODE.fullmatch(node) or not step.isdecimal():
        raise ValueError("Invalid Slurm process identity")
    directory = shared / ROOT / parent
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = directory / (node + ".json")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    while True:
        start = monotonic()
        try:
            cards = sample(pci_root)
        except OSError:
            cards = []
        write_snapshot(destination, dict(schema=1, node=node, parent=parent, step=step, boot_id=boot,
                                          interval=interval, observed=datetime.now(timezone.utc).isoformat(), cards=cards))
        if once:
            return
        sleep(max(0.0, interval - (monotonic() - start)))


def read_node(path, parent, node, live_steps, now):
    try:
        with path.open("rb") as stream:
            raw = stream.read(8193)
        if len(raw) > 8192:
            raise ValueError("heartbeat too large")
        row = json.loads(raw)
        observed = datetime.fromisoformat(row["observed"])
        age = (now - observed).total_seconds()
        interval = row["interval"]
        if (row["schema"] != 1 or (row["parent"], row["node"]) != (parent, node)
                or not isinstance(row["step"], str) or parent + "." + row["step"] not in live_steps
                or type(interval) is not int or not 10 <= interval <= 300
                or not -10 <= age <= max(3 * interval, 60)):
            return {"status": "STALE", "at": observed.isoformat()}
        cards = row["cards"]
        if (not isinstance(cards, list) or len(cards) > 16 or len({pci for pci, _ in cards}) != len(cards)
                or any(not PCI.fullmatch(pci) or value is not None and (type(value) is not int or not 0 <= value <= 100)
                       for pci, value in cards)):
            raise ValueError("invalid heartbeat card samples")
        return {"status": "FRESH", "at": observed.isoformat(), "cards": cards}
    except FileNotFoundError:
        return {"status": "MISSING"}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "UNREADABLE"}


def observe(shared, parents, now):
    return {node: read_node(shared / ROOT / parent / (node + ".json"), parent, node,
                            set(row.get("heartbeat_steps", [])), now)
            for parent, row in parents.items() for node in row["members"] if NODE.fullmatch(node)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 10 <= args.interval <= 300:
        parser.error("Expected an interval between ten and three hundred seconds")
    node = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".", 1)[0]
    heartbeat(args.shared.resolve(strict=True), os.environ["SLURM_JOB_ID"], node,
              os.environ["SLURM_STEP_ID"], interval=args.interval, once=args.once)


if __name__ == "__main__":
    main()
