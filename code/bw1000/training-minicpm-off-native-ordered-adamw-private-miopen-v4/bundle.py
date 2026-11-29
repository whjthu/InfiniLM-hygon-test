"""Render only the narrow MIOpen subtree bind over the frozen fresh v3 workflow."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "training-minicpm-off-native-ordered-adamw-private-cache-v3"
BASE = "7b975eb43380ecafddd8449d0d543bb7271036c2997b81010572112ac9916109"
MANIFEST = "a33d526edb150cc284619a1f997e52ad3988fa023236119baa7c59014261ab09"
QUAL = HERE.parent / "shared-miopen-private-home-qualification-v3"
MEMBERS = {"private_lock.py": "4000679a1586b06b0009c1ad422797168de2f4f7c11708689932ccd4664c2ddb",
           "mount_observation.py": "28673f5b5b5d986c1a890ea69bb0a051340151dff23ea2ae7047038cfd8f811a",
           "host.py": "373bd403c6b0b895de31a0670dc244b7f0c371b6c4b26284d90eca38e10e2fcb",
           "inside.py": "8b13dd9fe8184807426b01d9fa9f318abbde14227b6582462c8cf3a1b987a29b"}
OLD_LABEL = "training-minicpm-off-order2-cache-"
NEW_LABEL = "training-minicpm-off-order2-miopen-"
DEST = "/public/home/aclsylqidf/.config/miopen"
HELPERS = ("miopen_route.py", "mount_observation.py", "private_lock.py")


def h(raw):
    return sha256(raw).hexdigest()


def patch(raw, changes):
    source = raw.decode()
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Frozen source anchor differs: " + old[:70])
        source = source.replace(old, new)
    return source.encode()


def baseline():
    path = V3 / "bundle.py"
    raw = path.read_bytes()
    if h(raw) != BASE:
        raise ValueError("Frozen v3 builder changed")
    scope = {"__name__": "frozen_v3", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), scope)
    files = scope["render"]()
    if h(files.pop("SOURCE_FILES.json")) != MANIFEST:
        raise ValueError("Frozen v3 target manifest changed")
    return files


def render():
    files = baseline()
    source = {name: (QUAL / name).read_bytes() for name in MEMBERS}
    if any(h(source[name]) != digest for name, digest in MEMBERS.items()):
        raise ValueError("Frozen private lock / mount source changed")
    for name in ("render_worker.py", "ordered_optimizer.py", "cache_route.py"):
        files[name] = patch(files[name], ((OLD_LABEL, NEW_LABEL),))
    files["stage.py"] = patch(files["stage.py"], (
        ('"ordered_optimizer.py", "cache_route.py")', '"ordered_optimizer.py", "cache_route.py", '
         '"miopen_route.py", "mount_observation.py", "private_lock.py")'),
        ('''        (scratch / directory).mkdir(mode=0o700)''',
         '''        (scratch / directory).mkdir(mode=0o700)
    (scratch / "miopen").mkdir(mode=0o700)
    (scratch / "miopen/miopen-lockfiles").mkdir(mode=0o700)'''),
    ))
    files["render_worker.py"] = patch(files["render_worker.py"], (
        ('"c6dab1cb20894c45a2bf140a15fb0f2f"}', '"c6dab1cb20894c45a2bf140a15fb0f2f", "60e42ea424e64f73b7f6c14cccffbc54"}'),
        ("'ordered_optimizer.py','cache_route.py')", "'ordered_optimizer.py','cache_route.py',"
         "'miopen_route.py','mount_observation.py','private_lock.py')"),
        ("'ordered_optimizer.py','cache_route.py'}}", "'ordered_optimizer.py','cache_route.py',"
         "'miopen_route.py','mount_observation.py','private_lock.py'}}"),
    ))
    files["render_owner.py"] = patch(files["render_owner.py"], (
        ('''    own=Path(__file__).resolve()''', f'''    for name in {HELPERS!r}:
        helper=RUN/'src'/name
        raw=small(helper,stage['overlay'][name]['SHA256'])
        need(len(raw)==stage['overlay'][name]['bytes'],'OFF_EXACT_PRIVATE_MIOPEN_HELPER')
    for directory,children in ((RUN/'native-scratch/miopen',{{'miopen-lockfiles'}}),
                               (RUN/'native-scratch/miopen/miopen-lockfiles',set())):
        info=directory.lstat()
        need(directory.resolve(strict=True)==directory and directory.is_dir() and info.st_uid==os.getuid()
             and info.st_mode & 0o7777==0o700 and {{item.name for item in directory.iterdir()}}==children,
             'OFF_EXACT_PRIVATE_MIOPEN_NEW_STAGE')
    need(not (RUN/'native-miopen-mount.json').exists(),'OFF_MIOPEN_SCOPE_NOT_CONSUMED')
    own=Path(__file__).resolve()'''),
        ('''             (RUN/'native-scratch/var-tmp', '/var/tmp', 'rw'), (RUN, RUN, 'rw'),''',
         f'''             (RUN/'native-scratch/var-tmp', '/var/tmp', 'rw'), (RUN, RUN, 'rw'),
             (RUN/'native-scratch/miopen', {DEST!r}, 'rw'),'''),
        ('''             + shlex.quote(str(RUN)) + ' ' + shlex.quote(REQUEST) + '; '
             'LEFT=$(python3''',
         '''             + shlex.quote(str(RUN)) + ' ' + shlex.quote(REQUEST) + '; '
             'python3 -I -S -B ' + shlex.quote(str(RUN/'src/miopen_route.py')) + ' native '
             + shlex.quote(str(RUN)) + ' ' + shlex.quote(REQUEST) + ' '
             + shlex.quote(str(RUN/'view/training800.jsonl')) + '; '
             'LEFT=$(python3'''),
    ))
    for name in HELPERS[1:]:
        files[name] = source[name]
    for name in ("miopen_route.py", "qualify.py", "HANDOFF.md"):
        files[name] = (HERE / name).read_bytes()
    for name, raw in files.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    mf = {name: {"bytes": len(raw), "SHA256": h(raw)} for name, raw in files.items()}
    return {**files, "SOURCE_FILES.json": (json.dumps({"files": mf}, sort_keys=True, separators=(",", ":")) + "\n").encode()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = render()
    args.output.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(data)
    print(h(files["SOURCE_FILES.json"]))


if __name__ == "__main__":
    main()
