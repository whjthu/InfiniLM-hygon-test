"""Place the native Qwen process's MIOpen state on its private shared run directory."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from render_writable_dataset_cache import NATIVE_ENTRY, rewrite_member


PREVIOUS = "b6b211b30861b869498d43c77cc0cc25865c5f9df570b7e6da3bb62a32c20ad9"
BEFORE = '        env["MASTER_ADDR"]="127.0.0.1"\n'
PRIVATE_HOME = '''        home = root / "miopen-home"
        home.mkdir(mode=0o700)
        config = home / ".config"
        cache_home = home / ".cache"
        data_home = home / ".local" / "share"
        user_db = config / "miopen" / "user-db"
        kernel_cache = cache_home / "miopen"
        for directory in (user_db, kernel_cache, data_home):
            directory.mkdir(mode=0o700, parents=True)
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(config),
                   XDG_CACHE_HOME=str(cache_home), XDG_DATA_HOME=str(data_home),
                   MIOPEN_USER_DB_PATH=str(user_db), MIOPEN_CUSTOM_CACHE_DIR=str(kernel_cache))
'''


def render(raw):
    return rewrite_member(raw, PREVIOUS, NATIVE_ENTRY, BEFORE, PRIVATE_HOME + BEFORE)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    packet, manifest = render(args.source.read_bytes())
    with args.destination.open("xb") as out:
        out.write(packet)
    print(json.dumps(dict(packet_SHA256=sha256(packet).hexdigest(), source_manifest_SHA256=manifest), sort_keys=True))
