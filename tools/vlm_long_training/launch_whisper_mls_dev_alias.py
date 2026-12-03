"""Retain the approved inference inputs while repairing the exact model bind alias."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from audio_release_preflight import pinned, under
from launch_whisper_mls_dev import command as original_command


def repaired_command(project, original, repair, preflight=None):
    target = project / repair["output"]
    scope = json.loads(json.dumps(original))
    scope["label"] = repair["label"]
    scope["output"] = repair["output"]
    original_target = str(project / original["output"])
    scope["prediction_argv"] = [
        str(target) + item[len(original_target):] if item.startswith(original_target + "/") else item
        for item in original["prediction_argv"]
    ]
    argv = original_command(project, scope, preflight)
    alias = Path(original["model"]["root"])
    actual = alias.resolve(strict=True)
    mount_index = argv.index("--bind") + 1
    binds = argv[mount_index].split(",")
    entry = f"{actual}:{actual}:ro"
    if binds.count(entry) != 1 or not actual.is_dir():
        raise ValueError("Missing the exact original model directory binding")
    binds[binds.index(entry)] = f"{actual}:{alias}:ro"
    argv[mount_index] = ",".join(binds)
    if preflight is not None:
        # Use the same staged prediction source, model-assets binding, and input view.
        script = scope["prediction_argv"][2]
        probe = (
            "import json, os, sys, torch; from pathlib import Path; "
            "from transformers import WhisperProcessor; "
            "sys.path.insert(0,str(Path(sys.argv[1]).parent)); "
            "from whisper_mls_portuguese_dev import read_view; "
            "from whisper_mls_portuguese import configure_prefix,pcm_bytes; "
            "from whisper_audio_preflight import inspect_model; "
            "from audio_release_preflight import pinned; "
            "spec=json.loads(pinned(Path(sys.argv[2]),sys.argv[3]).read_bytes()); "
            "base=Path(spec['model_root']).resolve(strict=True); "
            "assert str(base)==sys.argv[4] and torch.cuda.device_count()==0; "
            "entries=[r.split() for r in Path('/proc/self/mountinfo').read_text().splitlines()]; "
            "assert any(row[4]==str(base) and 'ro' in row[5].split(',') for row in entries); "
            "assert all((base/name).stat().st_size==item['bytes'] for name,item in spec['model_assets'].items()); "
            "model=inspect_model(base); "
            "processor=WhisperProcessor.from_pretrained(base,local_files_only=True); "
            "view=read_view(Path(sys.argv[5]),sys.argv[6]); "
            "pcm,decoder=pcm_bytes(Path(sys.argv[7]),next(iter(view.values()))); "
            "print(json.dumps(dict(qualified_alias=str(base),readonly=True,gpus=0,weight_header=model,"
            "view_rows=len(view),pcm_bytes=len(pcm),decoder=decoder,prefix=configure_prefix(processor))))"
        )
        # Preserve reference guards, original health environment and the replacement-only bind.
        command_prefix = argv[-1].split(" /usr/bin/python3 -B -c ", 1)[0]
        if command_prefix == argv[-1] or "test ! -e" not in command_prefix:
            raise ValueError("The original prediction isolation guard differs")
        model_binding = project / original["model"]["binding"]
        new_payload = ["/usr/bin/python3", "-B", "-c", probe, script, str(model_binding),
                       original["model"]["binding_sha256"], str(alias), str(project / original["basis"]["view"]),
                       original["basis"]["view_sha256"], str(project)]
        argv[-1] = command_prefix + " " + shlex.join(new_payload)
    return argv


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("repair", type=Path)
    p.add_argument("--repair-sha", required=True)
    p.add_argument("--preflight-dir", type=Path)
    args = p.parse_args()
    project = args.project.resolve(strict=True)
    repair = json.loads(pinned(args.repair, args.repair_sha).read_bytes())
    original = json.loads(pinned(args.original, repair["original_plan_sha256"]).read_bytes())
    launch_pin=repair["alias_launcher_sha256"] if "alias_launcher_sha256" in repair else None
    if launch_pin is not None and sha256(Path(__file__).read_bytes()).hexdigest()!=launch_pin:
        raise ValueError("The exact repair launcher bytes differ")
    if args.preflight_dir is None:
        print(json.dumps(repaired_command(project, original, repair)))
        return
    parent = under(project, args.preflight_dir.parent)
    preflight = parent / args.preflight_dir.name
    argv = repaired_command(project, original, repair, preflight)
    preflight.mkdir(mode=0o700)
    (preflight / "cache").mkdir(mode=0o700)
    with (preflight / "native.log").open("xb") as out, (preflight / "native.err").open("xb") as err:
        run = subprocess.run(argv, stdout=out, stderr=err, timeout=320)
    print(json.dumps({"returncode":run.returncode,"output":str(preflight)}))
    raise SystemExit(run.returncode)


if __name__ == "__main__":
    main()
