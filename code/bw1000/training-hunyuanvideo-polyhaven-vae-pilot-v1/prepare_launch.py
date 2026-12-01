"""Freeze the two-clip VAE launch against the existing n14 hardware gate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from uuid import uuid4


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / "code/bw1000/training-hunyuanvideo-abo-vae-encode-v1"
LOCAL = ROOT / "local-only"
LABEL = "training-hunyuanvideo-polyhaven-two-native-vae-v1"
RECIPE = "PH_RGB9_NCTHW_BF16_TWO_NATIVE_POSTERIOR_MODE_FP32_SCALED_V1"
MEDIA = "75ae5bec7654417eb13ec514daeed7dc"
MEDIA_PLAN_SHA = "335c32eae431370118473a5ad4c65241269a5cd0bbbd290cefd88aaf9e484030"
MEDIA_PACKAGE_SHA = "87e112e68ad1142bc097366d8b361de1e19260bba6110b617f2563172680db58"
PREDECESSOR = "1103606.6738"
PREDECESSOR_NAME = "training80-dcu-standby-d7608abdde9f-f13r3n14"
TARGET_OBSERVATION = "24149352964c43d69dccca3b10562393"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(data):
    return dict(bytes=len(data), SHA256=sha256(data).hexdigest())


def exact(path, digest):
    data = path.read_bytes()
    need(pin(data)["SHA256"] == digest, f"Original source changed: {path.name}")
    return data.decode("utf8")


def replace(source, old, new):
    need(source.count(old) == 1, "Original source anchor not unique: " + old[:64])
    return source.replace(old, new, 1)


def render_placement():
    src = exact(ORIGINAL / "encode_placement.py", "aa82ef66a78a353ad63941869603178d57b980910b22bee269ad49b65f665e7d")
    src = replace(src, 'LABEL = "training-hunyuanvideo-abo-vae-native-encode-v1"', f"LABEL = {LABEL!r}")
    start = src.index('    sys.path.insert(0, str(INSPECT / "src"))', src.index("def device("))
    stop = src.index("\n\nif __name__", start)
    return (src[:start] + '''\
    sys.path.insert(0, str(root / "src"))
    import worker

    original_load, original_encode = worker.load_native_vae, worker.native_encode
    gate = json.loads((root / "gpu-gate.json").read_bytes())
    launch = json.loads((root / "intent.json").read_bytes())
    require("torch" not in sys.modules and os.statvfs(LIB).f_flag & os.ST_RDONLY, "COLD_READONLY_LIBRARY")
    require(all(not os.environ.get(k) for k in ("LD_PRELOAD", "LD_AUDIT", "LD_PROFILE")), "NATURAL_LOADER")
    fd = miopen_wall.open_exact(LIB)
    try:
        provider = miopen_wall.digest(fd, launch["deadline"])
        require(miopen_wall.key(provider) == gate["provider"]["provider_dev_inode"]
                and gate["provider"]["provider"] == miopen_wall.PIN, "EXACT_HOST_AND_CONTAINER_MIOPEN")
        before = miopen_wall.maps_pin()
        identity = [os.major(provider.st_dev), os.minor(provider.st_dev), provider.st_ino]
        assigned = []

        def check_mapping():
            os.lseek(fd, 0, os.SEEK_SET)
            observed = miopen_wall.digest(fd, launch["deadline"])
            require(miopen_wall.stamp(observed) == miopen_wall.stamp(provider), "STABLE_NATIVE_MIOPEN_FD")
            miopen_wall.verify_mapping(before, miopen_wall.maps_pin(), identity)

        def load(asset, report):
            import torch
            miopen_wall.verify_mapping(before, miopen_wall.maps_pin(), identity)
            require(torch.cuda.device_count() == 1, "EXACT_ONE_VISIBLE_DEVICE")
            pci = runtime_pci()
            require(pci in gate["pci"], "ASSIGNED_DEVICE_IN_ORIGINAL_EIGHT_PCI")
            require(not assigned, "EXACT_ONE_VAE_LOAD")
            assigned.append(pci)
            result = original_load(asset, report)
            check_mapping()
            return result

        def encode(frames, vae, torch, arch, source, report):
            require(len(assigned) == 1, "ASSIGNED_DEVICE_BEFORE_ENCODE")
            payload, runtime = original_encode(frames, vae, torch, arch, source, report)
            check_mapping()
            runtime.update(actual_pci=assigned[0], mapped_MIOpen=miopen_wall.PIN, actual_qualified_mapping=True,
                           torch_allocated_peak_bytes=torch.cuda.max_memory_allocated(0),
                           torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(0))
            return payload, runtime

        worker.load_native_vae = load
        worker.native_encode = encode
        sys.argv = [str(root / "src/worker.py"), *args]
        return worker.main()
    finally:
        os.close(fd)
''' + src[stop:]).encode()


def render_controller(members):
    src = exact(ORIGINAL / "encode_controller.py", "10e39d25d87b08fd1e8e90783f0fb7cd01f896afd09fdd552eb40be472ea7167")
    src = replace(src, 'LABEL = "training-hunyuanvideo-abo-vae-native-encode-v1"', f"LABEL = {LABEL!r}")
    src = replace(src, 'PREDECESSOR = ["1103606.4128", "training80-dcu-standby-0a0b4accabc5-f13r3n14"]',
                  f"PREDECESSOR = {[PREDECESSOR, PREDECESSOR_NAME]!r}\n"
                  f"MEDIA = PROJECT / 'incoming/hunyuan-polyhaven-train-two-media-{MEDIA}'\n"
                  f"MEDIA_SHA = {MEDIA_PLAN_SHA!r}\nMEDIA_PACKAGE = {MEDIA_PACKAGE_SHA!r}\nMEMBERS = {members!r}")
    src = replace(src, '"2026-11-26T20:30:00"', '"2026-12-01T12:30:00"')
    start, end = src.index("def exact_stage_claim("), src.index("def run_command(")
    src = src[:start] + '''\
def exact_stage_claim(payload):
    request = payload["request"]
    need(re.fullmatch(r"[0-9a-f]{32}", request) and re.fullmatch(r"[0-9a-f]{40}", payload["publication"]), "EXACT_NEW_SCOPE")
    need(re.fullmatch(r"[0-9a-f]{64}", payload["claim_SHA256"]), "EXACT_CLAIM_PIN")
    need(not MEDIA.is_symlink() and MEDIA.is_dir() and MEDIA.stat().st_uid == os.getuid(), "OWNED_CANONICAL_MEDIA_ROOT")
    receipt = json.loads(read(MEDIA / "receipt.json", 16_384))
    need(receipt["source_receipt_SHA256"] == MEDIA_SHA and receipt["package_SHA256"] == MEDIA_PACKAGE
         and receipt["media_objects"] == 2 and receipt["files"] == 20 and receipt["total"] == 4025052,
         "ACTUAL_TWO_CLIP_STAGE_RECEIPT")
    expected = {f"{asset}/{file}" for asset in ("bolt_cutters_01", "crowbar_01")
                for file in ("clip.json", *(f"frame-{i:02d}.png" for i in range(9)))}
    need(receipt["manifest"].keys() == expected, "EXACT_TRAIN_ONLY_MEDIA_SET")
    for name, item in receipt["manifest"].items():
        need(pin(read(MEDIA / name, item["bytes"], item["SHA256"])) == item, "STAGED_MEDIA_CHANGED")
    pins = {
        "binding.json": dict(bytes=7689, SHA256="26f1c4e5ef857bb04f5287b4386d4aa9a17ff8cd0bf65d0cece23a5a402633a7"),
        "vae-metadata.json": dict(bytes=962, SHA256="e0e33d5f24a6a9fa95baa3817d8d8e8f79b896db0f7586c83353d278f4c18443"),
    }
    for name, item in pins.items():
        need(pin(read(INSPECT / name, item["bytes"], item["SHA256"])) == item, "EXACT_ORIGINAL_PROVIDER_BINDING")
    sources = {name: b64decode(raw, validate=True) for name, raw in payload["sources"].items()}
    need({name: pin(raw) for name, raw in sources.items()} == MEMBERS, "EXACT_PUBLISHED_WORKER_SOURCES")
    return pins, sources


''' + src[end:]
    src = replace(src, "    pins = exact_stage_claim(payload)", "    pins, sources = exact_stage_claim(payload)")
    src = replace(src, '    staging = b64decode(payload["placement_source"], validate=True)\n'
                  '    need(len(staging) < 16_384 and pin(staging) == payload["placement_pin"], "EXACT_GPU_ENTRY_SOURCE")\n', "")
    src = replace(src, '        write(root / "src/encode_placement.py", staging)',
                  '        for name, raw in sources.items():\n            write(root / "src" / name, raw)')
    src = replace(src, "original_inspect_SHA256=WORKER_READBACK_SHA", "staged_media_SHA256=MEDIA_SHA")
    src = replace(src, 'label="training-hunyuanvideo-abo-vae-encode-v1"', "label=LABEL")
    src = replace(src, 'recipe="ABO_RGB9_NCTHW_BF16_NATIVE_POSTERIOR_MODE_FP32_SCALED_V1"', f"recipe={RECIPE!r}")
    src = replace(src, 'media_receipt_SHA256=pins["media/render.json"]["SHA256"]', "media_receipt_SHA256=MEDIA_SHA")
    src = replace(src, '(INSPECT, INSPECT, "ro"), (PREVIOUS, PREVIOUS, "ro"),',
                  '(INSPECT, INSPECT, "ro"), (MEDIA, MEDIA, "ro"), (PREVIOUS, PREVIOUS, "ro"),')
    src = replace(src, '"--request", root.name, "--media", str(INSPECT / "media"),', '"--request", root.name, "--media", str(MEDIA),')
    return src.encode()


def build(output):
    need(output.parent == LOCAL, "Expected a fresh private output directory")
    observer = LOCAL / f"hunyuan-polyhaven-n14-current-stage-{TARGET_OBSERVATION}.json"
    snapshot = json.loads(observer.read_bytes())
    current = snapshot["response"]
    need(snapshot["rc"] == 0 and snapshot["remote_outcome"] == "RESPONSE_OBSERVED"
         and current["media_match"] == 20 and current["package_SHA256"] == MEDIA_PACKAGE_SHA
         and current["target_bindings"] == {"binding.json": True, "vae-metadata.json": True}
         and current["rows"] == [dict(StepId=PREDECESSOR, Name=PREDECESSOR_NAME, State="RUNNING",
                                      TRES="cpu=8,gres/dcu=8,mem=16G,node=1")], "Expected the current original incumbent and media pins")
    worker_sources = runpy.run_path(str(HERE / "render.py"))["render"]()
    worker_sources["encode_placement.py"] = render_placement()
    pins = {name: pin(raw) for name, raw in worker_sources.items()}
    controller = render_controller(pins)
    output.mkdir()
    for name, raw in {**worker_sources, "encode_controller.py": controller}.items():
        compile(raw, name, "exec")
        with (output / name).open("xb") as stream:
            stream.write(raw)
    claim = dict(label=LABEL, recipe=RECIPE, request=uuid4().hex, owner="root",
                 source_pins=pins, controller_pin=pin(controller), media_source_receipt_SHA256=MEDIA_PLAN_SHA,
                 media_package_SHA256=MEDIA_PACKAGE_SHA, original_standby=PREDECESSOR,
                 original_standby_name=PREDECESSOR_NAME, observed_incumbent_receipt=pin(observer.read_bytes()),
                 scope=dict(parent="1103606", node="f13r3n14", CPU=8, DCU=1, mem_MiB=128000, deadline_seconds=600),
                 complete_media_clips=2, expected_native_loads=1, expected_native_encodes=2,
                 requires_original_natural_terminal=True, requires_fresh_physical_custody=True,
                 GPU_submitted=False, training_GO=False, replay_allowed=False)
    with (output / "claim.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(claim, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: claim[k] for k in ("request", "scope", "source_pins", "controller_pin", "GPU_submitted")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
