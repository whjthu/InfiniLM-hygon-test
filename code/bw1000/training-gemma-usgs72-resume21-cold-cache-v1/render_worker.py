"""Render only a minimal new Gemma worker derivative from the immutable v2 source."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "training-gemma-usgs72-resume21-owner-v2/owner.py"
SOURCE_SHA = "604efd071abccb5db5e37290bab5141b0e9f7bf95d8ccf6e8ff48a5c573065f3"


def patch_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("EXACT_V2_OWNER_PATCH_ANCHOR")
    return source.replace(old, new, 1)


def render():
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA or len(raw) != 38233:
        raise ValueError("EXACT_IMMUTABLE_V2_OWNER_SOURCE")
    text = raw.decode()
    text = patch_once(text, '{"247fa3682a11", "66e39b4b1aeb", PREDECESSOR_REQUEST[:12]}',
                      '{"247fa3682a11", "66e39b4b1aeb", "8e44410c8bd4", PREDECESSOR_REQUEST[:12]}')
    text = patch_once(text, '    check()\n    os.execve(sys.executable, [sys.executable, "-B", *plan["command"]], env)',
                      '''    from private_cache import configure
    env, cache_receipt = configure(scratch, env)
    put(arm / "private-cache-entry.json", dict(request=args.request, step=step, **cache_receipt))
    check()
    os.execve(sys.executable, [sys.executable, "-B", *plan["command"]], env)''')
    body = text.encode()
    compile(body, "owner.py", "exec")
    return {"owner.py": body, "private_cache.py": (HERE / "private_cache.py").read_bytes()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = render()
    args.output.mkdir(mode=0o700)
    facts = {}
    for name, body in files.items():
        with (args.output / name).open("xb") as stream:
            stream.write(body)
        facts[name] = dict(bytes=len(body), SHA256=sha256(body).hexdigest())
    raw = (json.dumps(facts, sort_keys=True, indent=2) + "\n").encode()
    with (args.output / "SOURCE_FILES.json").open("xb") as stream:
        stream.write(raw)
    print(json.dumps(dict(files=facts, source_manifest_SHA256=sha256(raw).hexdigest(),
                          training_ready=False, GPU_GO=False), sort_keys=True))


if __name__ == "__main__":
    main()
