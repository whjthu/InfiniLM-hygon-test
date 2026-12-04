"""Prepare a distinct same-node transport variant, preserving the existing InternVL training process."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

LAUNCH_SHA = "c202cc9b177b84f1dd580988548d6346e37d714e2b5f341e4b84b12289241dc9"
CONTROLLER_SHA = "fd4a11dfb94a90bd4a238a30a3d0de19bcd2757518762cb7b8864e2398e6d9d7"
ORIGINAL_STAGE = "internvl-table-path-paired-8dcu-qualified-v1"
NEW_STAGE = "internvl-table-path-paired-8dcu-loopback-v1"
ORIGINAL_SUITE = "internvl-table-pair-native-cpu-v1-d23378967055"
NEW_SUITE = "internvl-table-pair-loopback8-v1"
ORIGINAL_LABEL = "vlm-internvl-table-path-4524-"
NEW_LABEL = "vlm-internvl-table-path-loopback8-"


def read_pinned(source, digest):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected frozen source for {source.name}")
    return raw.decode()


def replace_once(body, old, new):
    if body.count(old) != 1:
        raise ValueError(f"Frozen source does not contain exactly one anchor: {old}")
    return body.replace(old, new)


def derive(original):
    body = read_pinned(original, LAUNCH_SHA)
    body = replace_once(body, '"MASTER_ADDR": roster[0], "MASTER_PORT": port,',
                        '"MASTER_ADDR": "127.0.0.1" if nodes == 1 else roster[0], "MASTER_PORT": port,')
    body = replace_once(body, ORIGINAL_LABEL, NEW_LABEL)
    raw = body.encode()
    compile(raw, str(original), "exec")
    return raw


def derive_controller(original, launch_digest):
    body = read_pinned(original, CONTROLLER_SHA)
    body = replace_once(body, f'"incoming/{ORIGINAL_STAGE}"', f'"incoming/{NEW_STAGE}"')
    body = replace_once(body, f'"results/{ORIGINAL_SUITE}"', f'"results/{NEW_SUITE}"')
    body = replace_once(body, '"paired-two-steps-native-once"', '"paired-two-steps-loopback-native-once"')
    body = replace_once(body, ORIGINAL_LABEL, NEW_LABEL)
    body = replace_once(body, LAUNCH_SHA, launch_digest)
    body = replace_once(body, 'argv=commands[arm]["training_argv"]',
                        f'''argv = [v.replace("/{ORIGINAL_STAGE}/", "/{NEW_STAGE}/")
                    .replace("/{ORIGINAL_SUITE}/", "/{NEW_SUITE}/")
                    for v in commands[arm]["training_argv"]]''')
    raw = body.encode()
    compile(raw, str(original), "exec")
    return raw


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-controller", type=Path)
    parser.add_argument("--controller-output", type=Path)
    args = parser.parse_args()
    if bool(args.original_controller) != bool(args.controller_output):
        parser.error("Specify both the original controller and its independent output")
    launch = derive(args.original)
    launch_digest = sha256(launch).hexdigest()
    controller = derive_controller(args.original_controller, launch_digest) if args.original_controller else None
    with args.output.open("xb") as stream:
        stream.write(launch)
    print(launch_digest)
    if controller is not None:
        with args.controller_output.open("xb") as stream:
            stream.write(controller)
        print(sha256(controller).hexdigest())
